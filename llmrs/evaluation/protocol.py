"""Candidate sets. Seeded per (seed, user, split) so all models rank identical lists."""
from __future__ import annotations

import numpy as np

from ..utils import stable_seed


def candidate_set(corpus, user: str, split: str, cfg, seed: int) -> list[int]:
    history, target = corpus.split(user, split)
    if cfg.evaluation.protocol == "full":
        seen = set(history) - {target}
        return [i for i in corpus.items if i not in seen]
    if not hasattr(corpus, "_ids"):
        corpus._ids = np.array(sorted(corpus.items))
    rng = np.random.default_rng(stable_seed(seed, user, split))
    seen = set(corpus.sequences[user])
    wanted = min(cfg.evaluation.negatives, len(corpus._ids) - len(seen))
    chosen: list[int] = []
    while len(chosen) < wanted:
        item = int(corpus._ids[rng.integers(len(corpus._ids))])
        if item not in seen:
            seen.add(item)
            chosen.append(item)
    out = [target] + chosen
    return [out[j] for j in rng.permutation(len(out))]
