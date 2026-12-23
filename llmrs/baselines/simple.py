"""Heuristic, prompting-based and externally computed baselines."""
from __future__ import annotations

import re
from pathlib import Path

from ..config import resolve
from ..utils import read_jsonl


class Popularity:
    def __init__(self, corpus):
        self.corpus = corpus

    def rank(self, user, history, candidates):
        return sorted(candidates, key=lambda i: -self.corpus.popularity[i])


class LastItem:
    """Recommend only the most recently consumed item."""

    def rank(self, user, history, candidates):
        return [history[-1]]


class PromptRanker:
    """Zero-shot list ranking with a frozen LLM."""

    def __init__(self, cfg, corpus, llm):
        self.cfg, self.corpus, self.llm = cfg, corpus, llm
        self.template = Path(resolve(cfg, "prompts", "llm_rank.txt")).read_text(encoding="utf-8")

    def rank(self, user, history, candidates):
        items = self.corpus.items
        prompt = self.template.format(
            history="\n".join(f"- {items[i].title}" for i in history[-self.cfg.history.max_length:]),
            candidates="\n".join(f"{n}. {items[i].title}" for n, i in enumerate(candidates, 1)))
        answer = self.llm.generate(prompt, 0.0, 8 * len(candidates))
        order = [int(n) for n in re.findall(r"\d+", answer)]
        ranked = [candidates[n - 1] for n in dict.fromkeys(order) if 1 <= n <= len(candidates)]
        listed = set(ranked)
        return ranked + [i for i in candidates if i not in listed]


class ExternalRankings:
    """Evaluate rankings produced by another code base (e.g. P5 or LLM2Rec).

    JSONL rows: {"user": <raw user id>, "ranking": [<raw item id>, ...]}
    """

    def __init__(self, corpus, path):
        lookup = {item.raw_id: item.id for item in corpus.items.values()}
        self.rankings = {str(r["user"]): [lookup[str(i)] for i in r["ranking"] if str(i) in lookup]
                         for r in read_jsonl(path)}

    def rank(self, user, history, candidates):
        allowed = set(candidates)
        ranked = [i for i in self.rankings.get(user, []) if i in allowed]
        listed = set(ranked)
        return ranked + [i for i in candidates if i not in listed]
