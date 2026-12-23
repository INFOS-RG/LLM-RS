"""Latency percentiles, parameter counts, FLOPs of local models and API token usage."""
from __future__ import annotations

import time

import numpy as np

from .protocol import candidate_set


def _modules(recommender):
    if hasattr(recommender, "model"):
        return [recommender.model]
    llms = getattr(recommender, "llms", {})
    return list({id(l.model): l.model for l in llms.values() if hasattr(l, "model")}.values())


def benchmark(recommender, corpus, cfg, users: list[str]) -> dict:
    from torch.utils.flop_counter import FlopCounterMode
    seconds, flops = [], 0

    def call(user, history, cands):
        if hasattr(recommender, "recommend"):
            return recommender.recommend(history, pool=cands, explain=True)
        return recommender.rank(user, history, cands)

    for n, user in enumerate(users):
        history, _ = corpus.split(user, "test")
        cands = candidate_set(corpus, user, "test", cfg, cfg.seed)
        start = time.perf_counter()
        call(user, history, cands)
        seconds.append(time.perf_counter() - start)
        if n == 0 and _modules(recommender):
            with FlopCounterMode(display=False) as counter:
                call(user, history, cands)
            flops = counter.get_total_flops()
    usage: dict = {}
    for llm in {id(l): l for l in getattr(recommender, "llms", {}).values()}.values():
        for k, v in llm.usage.items():
            usage[k] = usage.get(k, 0) + v
    return {"users": len(users), "latency_ms_mean": 1000 * float(np.mean(seconds)),
            "latency_ms_p50": 1000 * float(np.percentile(seconds, 50)),
            "latency_ms_p95": 1000 * float(np.percentile(seconds, 95)),
            "local_flops_per_user": int(flops),
            "local_parameters": int(sum(p.numel() for m in _modules(recommender) for p in m.parameters())),
            "llm_usage": usage}
