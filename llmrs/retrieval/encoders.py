"""Text encoders used by the retriever, fact store and content-based baselines."""
from __future__ import annotations

import numpy as np

from ..config import resolve
from ..utils import device, stable_seed, tokenize


class HashingEncoder:
    """Dependency-free bag-of-words encoder for tests and dry runs."""
    tag = "hashing"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in tokenize(text):
                out[row, stable_seed(word) % self.dim] += 1.0
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-8)


class TransformerEncoder:
    """Mean-pooled bi-encoder sharing weights between the query and document towers."""

    def __init__(self, model_name: str, max_length: int = 256, tag: str | None = None):
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device()).eval()
        self.max_length = max_length
        self.tag = tag or str(stable_seed(model_name))

    def forward(self, texts: list[str]):
        import torch.nn.functional as F
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_length,
                               return_tensors="pt").to(self.model.device)
        hidden = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        return F.normalize((hidden * mask).sum(1) / mask.sum(1).clamp(min=1), dim=-1)

    def encode(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        if not texts:
            return np.empty((0, int(self.model.config.hidden_size)), dtype=np.float32)
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        import torch
        self.model.eval()
        with torch.no_grad():
            parts = [self.forward(texts[k:k + batch_size]).cpu().numpy()
                     for k in range(0, len(texts), batch_size)]
        return np.concatenate(parts).astype(np.float32)


def build_encoder(cfg):
    """Fine-tuned retriever checkpoint if present, otherwise the configured base model."""
    if cfg.retriever.backend == "hashing":
        return HashingEncoder()
    trained = resolve(cfg, "checkpoints", "retriever", cfg.dataset.name)
    if (trained / "config.json").exists():
        stamp = (trained / "config.json").stat().st_mtime_ns
        return TransformerEncoder(str(trained), cfg.retriever.max_length, str(stable_seed(trained, stamp)))
    return TransformerEncoder(cfg.retriever.model, cfg.retriever.max_length)
