"""HR@K, NDCG@K and MRR for a single relevant item."""
from __future__ import annotations

import math

import numpy as np


def user_metrics(ranking: list[int], target: int, ks) -> dict:
    rank = ranking.index(target) + 1 if target in ranking else None
    out = {"mrr": 1.0 / rank if rank else 0.0}
    for k in ks:
        hit = rank is not None and rank <= k
        out[f"hr@{k}"] = 1.0 if hit else 0.0
        out[f"ndcg@{k}"] = 1.0 / math.log2(rank + 1) if hit else 0.0
    return out


def aggregate(records: list[dict]) -> dict:
    keys = [k for k in records[0] if k == "mrr" or "@" in k]
    return {k: float(np.mean([r[k] for r in records])) for k in keys}
