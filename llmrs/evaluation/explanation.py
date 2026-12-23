"""Factual Consistency (NLI), Groundedness Score (entity linking) and Dist-n diversity."""
from __future__ import annotations

import re

import numpy as np

from ..utils import device, tokenize


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(tokenize(s)) > 1]


def distinct_ngram_ratio(texts: list[str], n: int = 2) -> float:
    grams = [tuple(w[i:i + n]) for w in map(tokenize, texts) for i in range(len(w) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 0.0


def entities(corpus, item_ids) -> set[str]:
    found = set()
    for item in (corpus.items[i] for i in item_ids):
        for value in [item.title, *item.categories, *map(str, item.attributes.values())]:
            value = " ".join(tokenize(re.sub(r"\(\d{4}\)", "", value)))
            if len(value) > 2:
                found.add(value)
    return found


def grounded_statements(text: str, linked: set[str]) -> tuple[int, int]:
    statements = sentences(text)
    hits = sum(any(f" {e} " in f" {' '.join(tokenize(s))} " for e in linked) for s in statements)
    return hits, len(statements)


class OverlapNLI:
    """Lexical stand-in for offline runs: returns (entailment, neutral, contradiction)."""

    def predict(self, premise: str, hypothesis: str):
        words = set(tokenize(hypothesis))
        share = len(words & set(tokenize(premise))) / max(len(words), 1)
        return share, 1 - share, 0.0


class TransformerNLI:
    def __init__(self, name: str):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(device()).eval()
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.order = [labels[k] for k in ("entailment", "neutral", "contradiction")]

    def predict(self, premise, hypothesis):
        import torch
        batch = self.tokenizer(premise, hypothesis, truncation="only_first", max_length=512,
                               return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            probs = self.model(**batch).logits[0].softmax(-1)
        return tuple(float(probs[i]) for i in self.order)


def consistent(nli, premise: str, explanation: str) -> bool:
    """No sentence is contradicted and at least one is entailed."""
    labels = [int(np.argmax(nli.predict(premise, s))) for s in sentences(explanation)]
    return bool(labels) and 2 not in labels and 0 in labels


def evaluate_explanations(corpus, records: list[dict], nli) -> dict:
    fc, hits, total = [], 0, 0
    lookup = {item.raw_id: item.id for item in corpus.items.values()}
    for r in records:
        if isinstance(r["item"], str):  # externally produced file using raw ids
            r = {**r, "item": lookup[r["item"]]}
        if "history" not in r:
            r = {**r, "history": corpus.split(r["user"], "test")[0]}
        history = [corpus.items[i] for i in r["history"]]
        premise = "; ".join(r.get("facts") or corpus.items[r["item"]].facts())
        premise += ". The user's history includes: " + "; ".join(
            f"{i.title} ({', '.join(i.categories)})" for i in history[-20:]) + "."
        fc.append(consistent(nli, premise, r["explanation"]))
        h, t = grounded_statements(r.get("reasoning") or r["explanation"],
                                   entities(corpus, [r["item"], *r["history"]]))
        hits, total = hits + h, total + t
    return {"n": len(records), "factual_consistency": float(np.mean(fc)) if fc else 0.0,
            "groundedness": hits / total if total else 0.0,
            "dist_2": distinct_ngram_ratio([r["explanation"] for r in records], 2)}
