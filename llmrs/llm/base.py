"""Common LLM interface with on-disk response caching and usage accounting."""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import Counter
from pathlib import Path

MM_MARKER = re.compile(r"\s*<mm:(\d+)>")


class LLM:
    supports_mm = False

    def __init__(self, name: str, cache_dir: Path | None = None):
        self.name = name
        self.cache_dir = cache_dir
        self.usage: Counter = Counter()
        self._lock = threading.Lock()

    def _complete(self, prompt: str, temperature: float, max_tokens: int) -> str:
        raise NotImplementedError

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 512,
                 sample: int = 0) -> str:
        """Complete a prompt. `sample` keeps repeated draws distinct in the cache."""
        if not self.supports_mm:
            prompt = MM_MARKER.sub("", prompt)
        path = None
        if self.cache_dir is not None:
            key = hashlib.sha256(json.dumps(
                [self.name, prompt, temperature, max_tokens, sample]).encode()).hexdigest()
            path = self.cache_dir / key[:2] / f"{key}.txt"
            if path.exists():
                return path.read_text(encoding="utf-8")
        start = time.perf_counter()
        text = self._complete(prompt, temperature, max_tokens)
        with self._lock:
            self.usage.update(calls=1, seconds=time.perf_counter() - start)
        if path is not None and text:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return text
