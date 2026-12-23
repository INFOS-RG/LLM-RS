"""Train the explanation-quality evaluator from three-rater annotations.

data/annotations/evaluator/annotations.jsonl, one object per line:
{"explanation": str, "facts": [str], "ratings": {"clarity": [a,b,c], "coherence": [...], "grounding": [...]}}
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from ..config import resolve
from ..quality import DIMENSIONS
from ..utils import device, read_jsonl, set_seed, tokenize, write_json


def majority(values) -> float:
    value, count = Counter(values).most_common(1)[0]
    return float(value if count > 1 else np.median(values))


def fleiss_kappa(ratings: list[list[int]]) -> float:
    """Agreement among a fixed number of raters (rows are rated objects)."""
    categories = sorted({v for row in ratings for v in row})
    table = np.array([[row.count(c) for c in categories] for row in ratings], dtype=float)
    n = table.sum(1)[0]
    observed = ((table ** 2).sum(1) - n) / (n * (n - 1))
    expected = ((table.sum(0) / table.sum()) ** 2).sum()
    return float((observed.mean() - expected) / (1 - expected)) if expected < 1 else 1.0


def surface_features(text: str) -> list[float]:
    words = tokenize(text)
    sentences = max(1, sum(text.count(c) for c in ".!?"))
    return [len(words), len(set(words)) / max(len(words), 1), len(words) / sentences]


def _correlation(a, b):
    a, b = a - a.mean(), b - b.mean()
    return (a * b).sum() / (a.norm() * b.norm() + 1e-8)


def train_evaluator(cfg, rows=None) -> dict:
    import torch
    from scipy.stats import pearsonr, spearmanr
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    set_seed(cfg.seed)
    e = cfg.evaluator
    rows = rows or read_jsonl(resolve(cfg, "annotations", "evaluator", "annotations.jsonl"))
    rng = np.random.default_rng(cfg.seed)
    rows = [rows[i] for i in rng.permutation(len(rows))]
    n_test = min(e.test_size, max(2, len(rows) // 5))
    n_calibration = min(e.calibration_size, max(2, len(rows) // 5))
    test, calibration = rows[:n_test], rows[n_test:n_test + n_calibration]
    train = rows[n_test + n_calibration:]
    labels = lambda r: [majority(r["ratings"][d]) for d in DIMENSIONS]

    tokenizer = AutoTokenizer.from_pretrained(e.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        e.model, num_labels=len(DIMENSIONS), problem_type="regression").to(device())
    optimiser = torch.optim.AdamW(model.parameters(), lr=e.lr)

    def forward(batch):
        encoded = tokenizer([r["explanation"] for r in batch], [" ; ".join(r["facts"]) for r in batch],
                            truncation=True, padding=True, max_length=e.max_length, return_tensors="pt")
        return model(**encoded.to(model.device)).logits

    for _ in range(e.epochs):
        model.train()
        order = rng.permutation(len(train))
        for k in range(0, len(train), e.batch_size):
            batch = [train[i] for i in order[k:k + e.batch_size]]
            output = forward(batch)
            target = torch.tensor([labels(r) for r in batch], dtype=output.dtype, device=output.device)
            loss = torch.nn.functional.mse_loss(output, target)
            if len(batch) > 2:  # decorrelate predictions from writing-style features
                features = torch.tensor([surface_features(r["explanation"]) for r in batch],
                                        dtype=output.dtype, device=output.device)
                residual = output.mean(1) - target.mean(1)
                loss = loss + e.decorrelation_weight * sum(
                    _correlation(residual, features[:, j]) ** 2 for j in range(features.shape[1]))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

    model.eval()
    predict = lambda data: np.concatenate(
        [forward(data[k:k + e.batch_size]).detach().cpu().numpy()
         for k in range(0, len(data), e.batch_size)]).mean(1)
    with torch.no_grad():
        test_pred, calibration_pred = predict(test), predict(calibration)
    features = np.array([surface_features(r["explanation"]) for r in calibration])
    report = {
        "fleiss_kappa": {d: fleiss_kappa([r["ratings"][d] for r in rows]) for d in DIMENSIONS},
        "test_spearman": float(spearmanr(test_pred, [np.mean(labels(r)) for r in test]).statistic),
        "calibration_surface_correlation": {
            name: float(pearsonr(calibration_pred, features[:, j])[0])
            for j, name in enumerate(("length", "lexical_diversity", "sentence_length"))},
        "sizes": {"train": len(train), "calibration": len(calibration), "test": len(test)}}
    out = resolve(cfg, "checkpoints", "evaluator")
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    write_json(resolve(cfg, "results", "logs", "evaluator.json"), report)
    return report
