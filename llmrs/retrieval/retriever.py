"""Candidate retrieval and per-item fact retrieval."""
from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import numpy as np

from ..utils import stable_seed


def query_text(corpus, history, profile=None, recent: int = 20) -> str:
    titles = "; ".join(f"{corpus.items[i].title} ({', '.join(corpus.items[i].categories)})"
                       for i in reversed(history[-recent:]))
    text = f"Profile: {json.dumps(profile, ensure_ascii=False)} " if profile else ""
    return f"{text}Recent: {titles}"


class Retriever:
    def __init__(self, corpus, encoder, cache_dir: Path | None = None, recent: int = 20):
        self.corpus, self.encoder, self.cache_dir, self.recent = corpus, encoder, cache_dir, recent

    @cached_property
    def item_matrix(self) -> np.ndarray:
        """Item embeddings indexed by item id (row 0 is padding)."""
        size = max(self.corpus.items) + 1
        path = None
        if self.cache_dir is not None:
            catalogue = stable_seed(*(self.corpus.items[i].raw_id for i in sorted(self.corpus.items)))
            path = self.cache_dir / f"items_{self.encoder.tag}_{catalogue}.npy"
            if path.exists():
                return np.load(path)
        ids = sorted(self.corpus.items)
        vectors = self.encoder.encode([self.corpus.items[i].text(max_chars=1000) for i in ids])
        matrix = np.zeros((size, vectors.shape[1]), dtype=np.float32)
        matrix[ids] = vectors
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, matrix)
        return matrix

    def similarity(self, history, profile, ids) -> np.ndarray:
        ids = list(ids)
        if not ids:
            return np.empty((0,), dtype=np.float32)
        query = self.encoder.encode([query_text(self.corpus, history, profile, self.recent)])[0]
        return self.item_matrix[ids] @ query

    def retrieve(self, history, profile, k: int, pool=None) -> list[int]:
        """Top-k items of `pool` (default: all unseen items) by similarity to the query."""
        if k <= 0:
            return []
        if pool is None:
            seen = set(history)
            pool = [i for i in self.corpus.items if i not in seen]
        pool = list(pool)
        if not pool:
            return []
        order = np.argsort(-self.similarity(history, profile, pool), kind="stable")[:k]
        return [pool[j] for j in order]


class FactStore:
    """Returns the item facts most relevant to the user profile."""

    def __init__(self, corpus, encoder):
        self.corpus, self.encoder, self._cache = corpus, encoder, {}

    def retrieve(self, item_id: int, query: str, top_k: int = 5) -> list[str]:
        if top_k <= 0:
            return []
        if item_id not in self._cache:
            facts = self.corpus.items[item_id].facts()
            self._cache[item_id] = (facts, self.encoder.encode(facts))
        facts, vectors = self._cache[item_id]
        order = np.argsort(-(vectors @ self.encoder.encode([query])[0]), kind="stable")[:top_k]
        return [facts[j] for j in sorted(order)]
