"""Stage 1: context construction and structured preference profiling."""
from __future__ import annotations

import math

from ..utils import extract_json

PROFILE_SCHEMA = {"dominant_categories": [], "preferred_attributes": {}, "quality_indicators": [],
                  "observed_negatives": [], "temporal_pattern": ""}


def salient_items(corpus, history, cfg) -> list[int]:
    """Top-m older items by w1 * co-occurrence with recent items + w2 * TF-IDF."""
    p = cfg.profiling
    recent, older = history[-p.recent_items:], history[:-p.recent_items]
    older = list(dict.fromkeys(older))
    if not older:
        return []
    table, pop = corpus.cooccurrence(p.cooccurrence_window), corpus.popularity
    cooc = {}
    for item in older:
        cooc[item] = sum((k + 1) / len(recent) * table.get(item, {}).get(other, 0)
                         / math.sqrt(max(pop[item], 1) * max(pop[other], 1))
                         for k, other in enumerate(recent))
    top = max(cooc.values()) or 1.0
    score = {i: p.w_cooccurrence * cooc[i] / top + p.w_tfidf * corpus.tfidf[i] for i in older}
    chosen = set(sorted(older, key=lambda i: -score[i])[:p.salient_items])
    return [i for i in older if i in chosen]  # keep chronological order


def format_items(corpus, ids, chars: int, mm: bool = False) -> str:
    return "\n".join(f"- {corpus.items[i].text(chars, mm)}" for i in ids) or "- none"


def profile_prompt(template: str, corpus, history, cfg, mm: bool = False) -> str:
    history = history[-cfg.history.max_length:]
    chars = cfg.profiling.item_chars
    return template.format(
        salient=format_items(corpus, salient_items(corpus, history, cfg), chars, mm),
        recent=format_items(corpus, history[-cfg.profiling.recent_items:], chars, mm))


def extract_profile(llm, template, corpus, history, cfg, mm: bool = False) -> dict:
    prompt = profile_prompt(template, corpus, history, cfg, mm)
    for attempt in range(2):
        parsed = extract_json(llm.generate(prompt, cfg.profiling.temperature,
                                           cfg.profiling.max_tokens, sample=attempt))
        if parsed is not None:
            return {key: parsed.get(key, default) for key, default in PROFILE_SCHEMA.items()}
    return {**PROFILE_SCHEMA, "parse_failed": True}


def raw_history_profile(corpus, history, cfg) -> dict:
    """Unstructured substitute used when profiling is switched off."""
    return {"interaction_history": [corpus.items[i].title for i in history[-cfg.profiling.recent_items:]]}
