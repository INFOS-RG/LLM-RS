"""In-memory view of a processed dataset."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cached_property

from ..config import resolve
from ..utils import read_jsonl, tokenize


@dataclass
class Item:
    id: int
    raw_id: str
    title: str = ""
    description: str = ""
    categories: list = field(default_factory=list)
    attributes: dict = field(default_factory=dict)

    def text(self, max_chars: int = 160, mm: bool = False) -> str:
        parts = [f"{self.title}.", f"Categories: {', '.join(self.categories) or 'unknown'}."]
        if self.attributes:
            parts.append("; ".join(f"{k}: {v}" for k, v in self.attributes.items()) + ".")
        if self.description and max_chars:
            parts.append(self.description[:max_chars])
        if mm:
            parts.append(f"<mm:{self.id}>")  # replaced by soft tokens in local backends
        return " ".join(parts)

    def facts(self) -> list[str]:
        facts = [f"title: {self.title}"]
        facts += [f"category: {c}" for c in self.categories]
        facts += [f"{k}: {v}" for k, v in self.attributes.items()]
        facts += [s.strip() for s in self.description.split(". ") if len(s.strip()) > 20][:8]
        return facts


class Corpus:
    def __init__(self, name: str, items: dict[int, Item], sequences: dict[str, list[int]]):
        self.name = name
        self.items = items
        self.sequences = sequences

    @classmethod
    def load(cls, cfg) -> "Corpus":
        folder = resolve(cfg, "processed", cfg.dataset.name)
        items = {r["id"]: Item(**r) for r in read_jsonl(folder / "items.jsonl")}
        sequences = {r["user"]: r["items"] for r in read_jsonl(folder / "sequences.jsonl")}
        return cls(cfg.dataset.name, items, sequences)

    @property
    def users(self) -> list[str]:
        return list(self.sequences)

    def split(self, user: str, part: str) -> tuple[list[int], int]:
        """Leave-one-out split: (history, target) for part in {'val', 'test'}."""
        seq = self.sequences[user]
        cut = {"val": -2, "test": -1}[part]
        return seq[:cut], seq[cut]

    def train_sequence(self, user: str) -> list[int]:
        return self.sequences[user][:-2]

    @cached_property
    def popularity(self) -> Counter:
        return Counter(i for u in self.sequences for i in self.train_sequence(u))

    def cooccurrence(self, window: int = 5) -> dict[int, Counter]:
        if not hasattr(self, "_cooc"):
            table: dict[int, Counter] = defaultdict(Counter)
            for user in self.sequences:
                seq = self.train_sequence(user)
                for k, item in enumerate(seq):
                    for other in seq[k + 1: k + 1 + window]:
                        table[item][other] += 1
                        table[other][item] += 1
            self._cooc = table
        return self._cooc

    @cached_property
    def tfidf(self) -> dict[int, float]:
        """Informativeness of each item description, scaled to [0, 1]."""
        docs = {i: tokenize(it.text(max_chars=2000)) for i, it in self.items.items()}
        df = Counter(t for words in docs.values() for t in set(words))
        n = len(docs)
        raw = {i: sum(c * math.log((1 + n) / (1 + df[t])) for t, c in Counter(w).items()) / max(len(w), 1)
               for i, w in docs.items()}
        top = max(raw.values(), default=0) or 1.0
        return {i: v / top for i, v in raw.items()}
