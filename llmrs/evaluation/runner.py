"""Evaluate any object exposing rank(user, history, candidates)."""
from __future__ import annotations

import time

import numpy as np

from ..config import resolve
from ..utils import get_logger, write_json, write_jsonl
from .metrics import aggregate, user_metrics
from .protocol import candidate_set

log = get_logger("llmrs.evaluate")


def evaluation_users(corpus, cfg) -> list[str]:
    users = corpus.users
    limit = cfg.evaluation.max_users
    if limit and limit < len(users):
        users = np.random.default_rng(cfg.seed).choice(users, limit, replace=False).tolist()
    return users


def evaluate(recommender, corpus, cfg, name: str, seed: int, split: str = "test") -> dict:
    records, predictions = [], []
    users = evaluation_users(corpus, cfg)
    for n, user in enumerate(users, 1):
        history, target = corpus.split(user, split)
        cands = candidate_set(corpus, user, split, cfg, seed)
        start = time.perf_counter()
        ranking = recommender.rank(user, history, cands)
        records.append({"user": user, "history_length": len(history),
                        "seconds": time.perf_counter() - start,
                        **user_metrics(ranking, target, cfg.evaluation.ks)})
        predictions.append({"user": user, "ranking": [corpus.items[i].raw_id for i in ranking[:20]]})
        if n % 100 == 0:
            log.info("%s: %d/%d users", name, n, len(users))
    result = {"model": name, "dataset": corpus.name, "seed": seed, "split": split,
              "protocol": cfg.evaluation.protocol, "summary": aggregate(records), "users": records}
    stats = getattr(recommender, "stats", None)
    if stats and stats["evaluations"]:
        result["parse_failure_rate"] = stats["parse_failures"] / stats["evaluations"]
        if result["parse_failure_rate"] > 0.05:
            log.warning("%.1f%% of model responses had no parseable score", 100 * result["parse_failure_rate"])
    write_json(resolve(cfg, "results", "metrics", corpus.name, f"{name}_seed{seed}.json"), result)
    write_jsonl(resolve(cfg, "results", "predictions", corpus.name, f"{name}_seed{seed}.jsonl"),
                predictions)
    log.info("%s: %s", name, {k: round(v, 4) for k, v in result["summary"].items()})
    return result
