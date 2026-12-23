"""Aggregate result files into CSV tables and figures."""
from __future__ import annotations

import csv
import re

import numpy as np

from .config import resolve
from .utils import get_logger, read_json

log = get_logger("llmrs.report")

COLUMNS = {
    "performance": ["dataset", "model", "hr@1", "ndcg@1", "hr@5", "ndcg@5", "hr@10", "ndcg@10", "mrr", "seeds"],
    "ablation": ["dataset", "model", "variant", "ndcg@10", "delta_percent"],
    "explanation": ["dataset", "model", "n", "factual_consistency", "groundedness", "dist_2"],
    "user_study": ["model", "persuasiveness", "clarity", "usefulness", "trust"],
    "efficiency": ["dataset", "model", "latency_ms_mean", "latency_ms_p50", "latency_ms_p95",
                   "local_flops_per_user", "local_parameters"],
}
BINS = [(1, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, 10**9)]


def collect(cfg):
    root = resolve(cfg, "results", "metrics")
    runs: dict = {}
    explanation, efficiency = [], []
    for path in sorted(root.glob("*/*.json")):
        data = read_json(path)
        dataset = path.parent.name
        if re.search(r"_seed\d+$", path.stem):
            runs.setdefault((dataset, data["model"]), []).append(data)
        elif path.stem.startswith("explanation_"):
            explanation.append({"dataset": dataset, "model": path.stem[len("explanation_"):], **data})
        elif path.stem.startswith("efficiency_"):
            efficiency.append({"dataset": dataset, "model": path.stem[len("efficiency_"):], **data})
    performance = []
    for (dataset, model), items in runs.items():
        metrics = {k: float(np.mean([r["summary"][k] for r in items])) for k in items[0]["summary"]}
        performance.append({"dataset": dataset, "model": model, "seeds": len(items), **metrics})
    study_path = root / "user_study.json"
    study = ([{"model": m, **v} for m, v in read_json(study_path)["ratings"].items()]
             if study_path.exists() else [])
    scores = {(r["dataset"], r["model"]): r["ndcg@10"] for r in performance}
    ablation = []
    for (dataset, model), value in scores.items():
        base, _, variant = model.partition("+")
        if variant and (dataset, base) in scores:
            ablation.append({"dataset": dataset, "model": base, "variant": variant, "ndcg@10": value,
                             "delta_percent": 100 * (value / max(scores[dataset, base], 1e-12) - 1)})
    return {"performance": performance, "ablation": ablation, "explanation": explanation,
            "user_study": study, "efficiency": efficiency}, runs


def write_table(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})


def make_figures(tables, runs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    perf = tables["performance"]
    datasets = sorted({r["dataset"] for r in perf})
    models = sorted({r["model"] for r in perf if "+" not in r["model"]})
    value = {(r["dataset"], r["model"]): r for r in perf}
    if models:
        fig, axes = plt.subplots(3, 1, figsize=(10, 11))
        width = 0.8 / len(models)
        for axis, metric in zip(axes, ("ndcg@10", "hr@10", "mrr")):
            for k, model in enumerate(models):
                heights = [value.get((d, model), {}).get(metric, np.nan) for d in datasets]
                axis.bar(np.arange(len(datasets)) + k * width, heights, width, label=model)
            axis.set_xticks(np.arange(len(datasets)) + 0.4 - width / 2, datasets)
            axis.set_ylabel(metric.upper())
        axes[0].legend(ncol=3, fontsize=8)
        save(fig, "performance")

    for dataset in datasets:
        fig, axis = plt.subplots(figsize=(8, 4))
        for model in models:
            users = [u for r in runs.get((dataset, model), []) for u in r["users"]]
            if users:
                means = [np.mean([u["ndcg@10"] for u in users if lo <= u["history_length"] <= hi] or [np.nan])
                         for lo, hi in BINS]
                axis.plot(["1-10", "11-20", "21-30", "31-40", "41-50", "51+"], means, marker="o", label=model)
        axis.set(xlabel="History length", ylabel="NDCG@10", title=dataset)
        axis.legend(fontsize=8)
        save(fig, f"history_length_{dataset}")

    latency = {(r["dataset"], r["model"]): r["latency_ms_mean"] for r in tables["efficiency"]}
    for dataset in sorted({d for d, _ in latency}):
        fig, axis = plt.subplots(figsize=(6, 4))
        for (d, model), ms in latency.items():
            if d == dataset and (d, model) in value:
                axis.scatter(ms, value[d, model]["ndcg@10"])
                axis.annotate(model, (ms, value[d, model]["ndcg@10"]), fontsize=8)
        axis.set(xscale="log", xlabel="Latency (ms)", ylabel="NDCG@10", title=dataset)
        save(fig, f"efficiency_{dataset}")

    quality = {(r["dataset"], r["model"]): r for r in tables["explanation"]}
    ratings = {r["model"]: r for r in tables["user_study"]}
    for dataset in sorted({d for d, _ in quality}):
        names = ["factual_consistency", "groundedness", "dist_2"]
        human = ["persuasiveness", "clarity", "trust"] if ratings else []
        angles = np.linspace(0, 2 * np.pi, len(names + human), endpoint=False)
        fig, axis = plt.subplots(figsize=(6, 6), subplot_kw={"polar": True})
        for (d, model), row in quality.items():
            if d != dataset:
                continue
            points = [row[n] for n in names] + [ratings.get(model, {}).get(h, 0) / 5 for h in human]
            axis.plot([*angles, angles[0]], [*points, points[0]], marker="o", label=model)
        axis.set_xticks(angles, names + human, fontsize=8)
        axis.set_ylim(0, 1)
        axis.legend(loc="lower right", bbox_to_anchor=(1.3, 0), fontsize=8)
        save(fig, f"explanation_radar_{dataset}")

        points = [(m, value[dataset, m]["ndcg@10"], (row["factual_consistency"] + row["groundedness"]) / 2,
                   latency[dataset, m]) for (d, m), row in quality.items()
                  if d == dataset and (dataset, m) in value and (dataset, m) in latency]
        if points:
            fig = plt.figure(figsize=(7, 6))
            axis = fig.add_subplot(projection="3d")
            best = max(p[1] for p in points) or 1
            slowest = max(p[3] for p in points) or 1
            for model, utility, faithfulness, ms in points:
                axis.scatter(utility / best, faithfulness, ms / slowest)
                axis.text(utility / best, faithfulness, ms / slowest, model, fontsize=8)
            axis.set(xlabel="Utility", ylabel="Faithfulness", zlabel="Expense")
            save(fig, f"tradeoff_{dataset}")


def report(cfg, figures: bool = True) -> None:
    tables, runs = collect(cfg)
    for name, rows in tables.items():
        write_table(resolve(cfg, "results", "tables", f"{name}.csv"), COLUMNS[name], rows)
    if figures and tables["performance"]:
        make_figures(tables, runs, resolve(cfg, "results", "figures"))
    log.info("tables written: %s", {k: len(v) for k, v in tables.items()})
