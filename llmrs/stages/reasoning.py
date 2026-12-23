"""Stage 2: chain-of-thought evaluation of candidate items."""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor

from ..utils import extract_json


def parse_evaluation(text: str) -> tuple[float | None, dict, str]:
    data = extract_json(text) or {}
    score = data.get("score")
    if score is None:
        match = re.search(r"score\W{0,4}(\d+(?:\.\d+)?)", text, re.I)
        score = match[1] if match else None
    try:
        score = min(10.0, max(1.0, float(score)))
    except (TypeError, ValueError):
        score = None
    steps = data.get("steps") if isinstance(data.get("steps"), dict) else {}
    return score, steps, str(data.get("summary", ""))


def format_reasoning(steps: dict, summary: str) -> str:
    lines = [f"{name.replace('_', ' ').title()}: {value}" for name, value in steps.items() if value]
    return "\n".join(lines + ([summary] if summary else []))


def evaluate_candidate(llm, template, profile_text, item, facts, cfg, mm: bool = False) -> dict:
    """Score one candidate `reasoning.runs` times and average the valid scores."""
    prompt = template.format(profile=profile_text, item=item.text(cfg.profiling.item_chars, mm),
                             facts="\n".join(f"- {f}" for f in facts) or "- none")
    scores, chain, failures = [], "", 0
    for run in range(cfg.reasoning.runs):
        score, steps, summary = parse_evaluation(llm.generate(
            prompt, cfg.reasoning.temperature, cfg.reasoning.max_tokens, sample=run))
        if score is None:
            failures += 1
            continue
        scores.append(score)
        chain = chain or format_reasoning(steps, summary)
    return {"item": item.id, "score": sum(scores) / len(scores) if scores else 1.0,
            "scores": scores, "reasoning": chain, "facts": facts, "parse_failures": failures}


def evaluate_candidates(llm, template, profile_text, candidates, corpus, facts_of, cfg, mm=False):
    """Evaluate (item_id) candidates, in parallel when the backend allows it."""
    facts = {i: facts_of(i) for i in candidates}

    def one(i):
        return evaluate_candidate(llm, template, profile_text, corpus.items[i], facts[i], cfg, mm)

    if cfg.reasoning.concurrency <= 1:
        return [one(i) for i in candidates]
    with ThreadPoolExecutor(cfg.reasoning.concurrency) as pool:
        return list(pool.map(one, candidates))
