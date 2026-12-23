"""Mean and standard deviation across seeds; paired Wilcoxon signed-rank test across users."""
from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon

from ..config import resolve
from ..utils import read_json


def load_runs(cfg, dataset: str, model: str) -> list[dict]:
    folder = resolve(cfg, "results", "metrics", dataset)
    runs = [read_json(p) for p in sorted(folder.glob("*_seed*.json"))
            if p.name.rsplit("_seed", 1)[0] == model]
    if not runs:
        raise FileNotFoundError(f"no results for {model} in {folder}")
    return runs


def compare(cfg, dataset: str, model_a: str, model_b: str, metric: str = "ndcg@10") -> dict:
    out, per_user = {}, []
    for model in (model_a, model_b):
        runs = load_runs(cfg, dataset, model)
        means = [r["summary"][metric] for r in runs]
        out[model] = {"mean": float(np.mean(means)), "std": float(np.std(means)), "seeds": len(runs)}
        values: dict = {}
        for run in runs:
            for row in run["users"]:
                values.setdefault(row["user"], []).append(row[metric])
        per_user.append({u: float(np.mean(v)) for u, v in values.items()})
    shared = sorted(set(per_user[0]) & set(per_user[1]))
    a = np.array([per_user[0][u] for u in shared])
    b = np.array([per_user[1][u] for u in shared])
    out["users"] = len(shared)
    out["p_value"] = float(wilcoxon(a, b).pvalue) if np.any(a != b) else 1.0
    return out
