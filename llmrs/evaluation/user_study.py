"""Blinded rating packets for a user study, and analysis of the collected ratings."""
from __future__ import annotations

import csv
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

from ..utils import read_jsonl, stable_seed, write_json

CRITERIA = ("persuasiveness", "clarity", "usefulness", "trust")


def prepare(explanation_files: dict, out_dir, participants=50, per_participant=4, shared=10, seed=42):
    """explanation_files: {(dataset, model): path to explanations JSONL}."""
    pool: dict = {}
    for (dataset, model), path in explanation_files.items():
        for r in read_jsonl(path):
            pool.setdefault((dataset, r["user"]), {})[model] = r
    models = sorted({m for _, m in explanation_files})
    datasets = sorted({d for d, _ in explanation_files})
    rng = np.random.default_rng(seed)
    complete = {d: [k for k in sorted(pool) if k[0] == d and len(pool[k]) == len(models)] for d in datasets}
    for d in datasets:
        complete[d] = [complete[d][i] for i in rng.permutation(len(complete[d]))]
    total = participants * per_participant + shared
    instances = [k for group in zip(*complete.values()) for k in group][:total]  # balanced
    if len(instances) < total:
        raise ValueError(f"need {total} instances rated by all models, found {len(instances)}")

    common, rest = instances[:shared], instances[shared:]
    rest = [rest[i] for i in rng.permutation(len(rest))]
    out, key = Path(out_dir), {}
    out.mkdir(parents=True, exist_ok=True)
    for p in range(participants):
        local = np.random.default_rng(stable_seed(seed, p))
        assigned = common + rest[p * per_participant:(p + 1) * per_participant]
        with open(out / f"participant_{p + 1:03d}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["instance_id", "label", "item", "explanation", *CRITERIA, "preferred"])
            for j in local.permutation(len(assigned)):
                dataset, user = assigned[j]
                instance = f"{dataset}:{user}"
                for label, m in zip("ABCDEFGH", local.permutation(len(models))):
                    record = pool[(dataset, user)][models[m]]
                    key[f"{p + 1}|{instance}|{label}"] = models[m]
                    writer.writerow([instance, label, record.get("title", record["item"]),
                                     record["explanation"], "", "", "", "", ""])
    write_json(out / "key.json", key)


def krippendorff_alpha(units: list[list[int]]) -> float:
    """Ordinal alpha; each unit is the list of ratings it received."""
    units = [u for u in units if len(u) > 1]
    values = sorted({v for u in units for v in u})
    index = {v: k for k, v in enumerate(values)}
    observed = np.zeros((len(values), len(values)))
    for unit in units:
        for a, b in permutations(unit, 2):
            observed[index[a], index[b]] += 1 / (len(unit) - 1)
    counts = observed.sum(1)
    n = counts.sum()
    distance = np.zeros_like(observed)
    for i in range(len(values)):
        for j in range(len(values)):
            lo, hi = sorted((i, j))
            distance[i, j] = (counts[lo:hi + 1].sum() - (counts[lo] + counts[hi]) / 2) ** 2
    expected = (np.outer(counts, counts) * distance).sum()
    return float(1 - (n - 1) * (observed * distance).sum() / expected) if expected else 1.0


def analyze(packet_dir, proposed: str, baseline: str) -> dict:
    """Read completed participant_*.csv files (`preferred` = 1 on the preferred label)."""
    import json
    folder = Path(packet_dir)
    key = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    ratings: dict = {}
    wins = trials = 0
    for path in sorted(folder.glob("participant_*.csv")):
        participant = int(path.stem.split("_")[1])
        with open(path, encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                model = key[f"{participant}|{row['instance_id']}|{row['label']}"]
                for criterion in CRITERIA:
                    if row[criterion].strip():
                        ratings.setdefault((model, criterion), {}).setdefault(
                            row["instance_id"], []).append(int(row[criterion]))
                if row["preferred"].strip() == "1" and model in (proposed, baseline):
                    trials, wins = trials + 1, wins + (model == proposed)
    if not ratings:
        raise ValueError("no completed ratings found")
    out: dict = {"ratings": {}, "tests": {}, "krippendorff_alpha": {}}
    for (model, criterion), units in ratings.items():
        out["ratings"].setdefault(model, {})[criterion] = float(np.mean([v for u in units.values() for v in u]))
    for criterion in CRITERIA:
        all_units = [u for (m, c), units in ratings.items() if c == criterion for u in units.values()]
        out["krippendorff_alpha"][criterion] = krippendorff_alpha(all_units) if all_units else None
        a, b = ratings.get((proposed, criterion), {}), ratings.get((baseline, criterion), {})
        shared = sorted(set(a) & set(b))
        diff = np.array([np.mean(a[i]) - np.mean(b[i]) for i in shared])
        if len(diff) and np.any(diff):
            out["tests"][criterion] = float(wilcoxon(diff).pvalue)
    if trials:
        out["preference"] = {"share_proposed": wins / trials, "trials": trials,
                             "p_value": float(binomtest(wins, trials).pvalue)}
    return out
