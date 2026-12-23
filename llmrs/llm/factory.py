"""Build backends from `llm.<stage>` configuration entries."""
from __future__ import annotations

from ..config import resolve


def build_llm(cfg, stage: str, mm=None, shared: dict | None = None):
    spec = cfg.llm[stage]
    cache = resolve(cfg, "results", "logs", "llm_cache") if cfg.llm.cache else None
    adapter = spec.get("adapter")
    if adapter:
        adapter = resolve(cfg, "checkpoints", adapter.format(dataset=cfg.dataset.name))
    key = (spec.backend, spec.get("model"), str(adapter))
    if shared is not None and key in shared:
        return shared[key]
    if spec.backend == "openai":
        from .openai_backend import OpenAILLM
        llm = OpenAILLM(spec.model, cache)
    elif spec.backend == "hf":
        from .hf_backend import HFLLM
        llm = HFLLM(spec.model, adapter, cache, mm=mm, max_input=cfg.finetune.max_length)
    elif spec.backend == "mock":
        from .mock import MockLLM
        llm = MockLLM(cache)
    else:
        raise ValueError(f"unknown LLM backend: {spec.backend}")
    if shared is not None:
        shared[key] = llm
    return llm
