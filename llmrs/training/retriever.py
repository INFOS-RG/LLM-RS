"""Contrastive (InfoNCE) fine-tuning of the bi-encoder retriever."""
from __future__ import annotations

import numpy as np

from ..config import resolve
from ..retrieval.encoders import TransformerEncoder
from ..retrieval.retriever import Retriever, query_text
from ..utils import get_logger, read_jsonl, set_seed, write_json

log = get_logger("llmrs.retriever")


def training_pairs(cfg, corpus) -> list[tuple]:
    rng = np.random.default_rng(cfg.seed)
    pairs = []
    for user in corpus.users:
        seq = corpus.train_sequence(user)
        positions = np.arange(1, len(seq))
        if len(positions) > cfg.retriever.max_pairs_per_user:
            positions = rng.choice(positions, cfg.retriever.max_pairs_per_user, replace=False)
        pairs += [(user, seq[:int(t)], seq[int(t)]) for t in positions]
    return pairs


def recall_at_k(cfg, corpus, retriever, users, k: int = 100) -> float:
    hits = []
    for user in users:
        history, target = corpus.split(user, "val")
        hits.append(target in retriever.retrieve(history[-cfg.history.max_length:], None, k))
    return float(np.mean(hits))


def train_retriever(cfg, corpus) -> dict:
    import torch
    import torch.nn.functional as F
    set_seed(cfg.seed)
    r = cfg.retriever
    encoder = TransformerEncoder(r.model, r.max_length)
    cached = resolve(cfg, "processed", corpus.name, "profiles.jsonl")
    profiles = {p["user"]: p["profile"] for p in read_jsonl(cached)} if cached.exists() else {}
    pairs = training_pairs(cfg, corpus)
    optimiser = torch.optim.AdamW(encoder.model.parameters(), lr=r.lr)
    rng = np.random.default_rng(cfg.seed)
    for epoch in range(r.epochs):
        encoder.model.train()
        order, total, batches = rng.permutation(len(pairs)), 0.0, 0
        for start in range(0, len(pairs), r.batch_size):
            batch = [pairs[i] for i in order[start:start + r.batch_size]]
            if len(batch) < 2:
                continue
            queries = [query_text(corpus, hist[-cfg.history.max_length:], profiles.get(u),
                                  cfg.profiling.recent_items) for u, hist, _ in batch]
            targets = torch.tensor([t for _, _, t in batch])
            q = encoder.forward(queries)
            d = encoder.forward([corpus.items[int(t)].text(max_chars=1000) for t in targets])
            logits = q @ d.T / r.temperature
            duplicate = (targets[:, None] == targets[None, :]) & ~torch.eye(len(batch), dtype=bool)
            logits = logits.masked_fill(duplicate.to(logits.device), float("-inf"))
            loss = F.cross_entropy(logits, torch.arange(len(batch), device=logits.device))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total, batches = total + loss.item(), batches + 1
        log.info("epoch %d loss %.4f", epoch + 1, total / max(batches, 1))

    out = resolve(cfg, "checkpoints", "retriever", corpus.name)
    encoder.model.save_pretrained(out)
    encoder.tokenizer.save_pretrained(out)
    encoder.model.eval()
    users = corpus.users[:cfg.evaluation.max_users or 1000]
    report = {"pairs": len(pairs),
              "val_recall@100": recall_at_k(cfg, corpus, Retriever(corpus, encoder), users)}
    write_json(resolve(cfg, "results", "logs", f"retriever_{corpus.name}.json"), report)
    return report
