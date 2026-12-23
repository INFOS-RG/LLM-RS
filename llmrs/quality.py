"""Explanation-quality scorers returning values in [0, 1]."""
from __future__ import annotations

from .config import resolve
from .utils import device, tokenize

DIMENSIONS = ("clarity", "coherence", "grounding")


class OverlapQuality:
    """Share of content words in the reasoning that also occur in the item facts."""

    def score(self, texts: list[str], facts: list[list[str]]) -> list[float]:
        out = []
        for text, support in zip(texts, facts):
            words = {w for w in tokenize(text) if len(w) > 3}
            out.append(len(words & set(tokenize(" ".join(support)))) / len(words) if words else 0.0)
        return out


class BertQuality:
    """Fine-tuned regressor predicting clarity, coherence and grounding on a 1-5 scale."""

    def __init__(self, checkpoint: str, max_length: int = 384):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(device()).eval()
        self.max_length = max_length

    def score(self, texts, facts, batch_size: int = 32) -> list[float]:
        import torch
        out: list[float] = []
        for k in range(0, len(texts), batch_size):
            batch = self.tokenizer(texts[k:k + batch_size],
                                   [" ; ".join(f) for f in facts[k:k + batch_size]],
                                   truncation=True, padding=True, max_length=self.max_length,
                                   return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                logits = self.model(**batch).logits
            out += ((logits.mean(-1).clamp(1, 5) - 1) / 4).tolist()
        return out


def build_quality(cfg):
    if cfg.ranking.quality_model == "overlap":
        return OverlapQuality()
    checkpoint = resolve(cfg, "checkpoints", "evaluator")
    if not (checkpoint / "config.json").exists():
        raise FileNotFoundError(f"No evaluator in {checkpoint}: run `llmrs train evaluator` "
                                "or set ranking.quality_model=overlap")
    return BertQuality(str(checkpoint), cfg.evaluator.max_length)
