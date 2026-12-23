"""Deterministic offline backend for tests and dry runs."""
from __future__ import annotations

import json
import re
from collections import Counter

from ..utils import stable_seed
from .base import LLM


def _categories(text: str) -> list[str]:
    return [c.strip() for block in re.findall(r"Categories: ([^.\n]+)\.", text) for c in block.split(",")]


class MockLLM(LLM):
    def __init__(self, cache_dir=None):
        super().__init__("mock", cache_dir)

    def _complete(self, prompt, temperature, max_tokens):
        if prompt.startswith("TASK: PROFILE"):
            top = [c for c, _ in Counter(_categories(prompt)).most_common(3)]
            return json.dumps({"dominant_categories": top, "preferred_attributes": {},
                               "quality_indicators": [], "observed_negatives": [],
                               "temporal_pattern": "stable"})
        if prompt.startswith(("TASK: EVALUATE", "TASK: SCORE")):
            profile, _, rest = prompt.partition("Candidate item:")
            wanted = set(_categories(rest.split("Retrieved facts:")[0]))
            score = min(10, 2 + 4 * sum(c in profile for c in wanted) + stable_seed(rest) % 2)
            return json.dumps({"steps": {"category_alignment": f"Shares {', '.join(sorted(wanted))}."},
                               "score": score, "summary": "Matches the categories in the profile."})
        if prompt.startswith("TASK: RANK"):
            return ", ".join(re.findall(r"^(\d+)\.", prompt.split("Candidates:")[1], re.M))
        if prompt.startswith("TASK: NEXT"):
            return "The user is likely to continue with similar items."
        title = re.search(r"Item: ([^.\n]+)", prompt)
        return f"We suggest {title[1] if title else 'this item'} because it matches your recent interests."
