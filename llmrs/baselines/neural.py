"""GRU4Rec, SASRec, BERT4Rec, an LSTM news recommender and a multimodal MMoE."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..config import resolve
from ..evaluation.metrics import user_metrics
from ..evaluation.protocol import candidate_set
from ..utils import device, get_logger, set_seed

log = get_logger("llmrs.baselines")


class SequenceModel(nn.Module):
    """Base class. Subclasses map (batch, length) ids to (batch, length, hidden) states."""
    bidirectional = False

    def __init__(self, n_items: int, b):
        super().__init__()
        self.n_items, self.hidden = n_items, b.hidden
        self.embedding = nn.Embedding(n_items + 2, b.hidden, padding_idx=0)  # +1 pad, +1 mask
        nn.init.normal_(self.embedding.weight, std=0.02)
        with torch.no_grad():
            self.embedding.weight[0].zero_()

    def item_matrix(self):
        return self.embedding.weight[:self.n_items + 1]


class GRU4Rec(SequenceModel):
    def __init__(self, n_items, b, max_length):
        super().__init__(n_items, b)
        self.gru = nn.GRU(b.hidden, b.hidden, b.layers, batch_first=True,
                          dropout=b.dropout if b.layers > 1 else 0.0)

    def forward(self, ids):
        return self.gru(self.embedding(ids))[0]


class SASRec(SequenceModel):
    def __init__(self, n_items, b, max_length):
        super().__init__(n_items, b)
        self.positions = nn.Embedding(max_length + 1, b.hidden)
        layer = nn.TransformerEncoderLayer(b.hidden, b.heads, 4 * b.hidden, b.dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, b.layers, enable_nested_tensor=False)
        self.norm, self.dropout = nn.LayerNorm(b.hidden), nn.Dropout(b.dropout)

    def forward(self, ids):
        length = ids.shape[1]
        x = self.dropout(self.embedding(ids) + self.positions(torch.arange(length, device=ids.device)))
        # Block padding keys (and future keys if causal); the diagonal stays open.
        blocked = (ids == 0)[:, None, :].repeat(1, length, 1)
        if not self.bidirectional:
            blocked |= torch.ones(length, length, dtype=bool, device=ids.device).triu(1)
        blocked &= ~torch.eye(length, dtype=bool, device=ids.device)
        heads = self.encoder.layers[0].self_attn.num_heads
        return self.norm(self.encoder(x, mask=blocked.repeat_interleave(heads, 0)))


class BERT4Rec(SASRec):
    bidirectional = True


class NewsLSTM(SequenceModel):
    """LSTM over fixed content embeddings."""

    def __init__(self, n_items, b, max_length, content: np.ndarray):
        super().__init__(n_items, b)
        self.register_buffer("content", torch.from_numpy(content))
        self.project = nn.Linear(content.shape[1], b.hidden)
        self.lstm = nn.LSTM(b.hidden, b.hidden, batch_first=True)

    def item_matrix(self):
        return self.project(self.content)

    def forward(self, ids):
        return self.lstm(self.project(self.content[ids]))[0]


class MMoE(SequenceModel):
    """Experts over pooled multimodal history; gated towers for next item and next category."""

    def __init__(self, n_items, b, max_length, content: np.ndarray, n_categories: int):
        super().__init__(n_items, b)
        self.register_buffer("content", torch.from_numpy(content))
        width = content.shape[1]
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(width, b.hidden), nn.ReLU(),
                                                   nn.Dropout(b.dropout)) for _ in range(b.experts))
        self.gates = nn.ModuleList(nn.Linear(width, b.experts) for _ in range(2))
        self.towers = nn.ModuleList(nn.Linear(b.hidden, b.hidden) for _ in range(2))
        self.item_tower = nn.Linear(width, b.hidden)
        self.category = nn.Linear(b.hidden, n_categories)

    def item_matrix(self):
        return self.item_tower(self.content) + self.embedding.weight[:self.n_items + 1]

    def forward(self, ids, task: int = 0):
        x = self.content[ids] * (ids > 0)[..., None]
        pooled = x.cumsum(1) / (ids > 0).cumsum(1).clamp(min=1)[..., None]  # causal mean
        experts = torch.stack([e(pooled) for e in self.experts], dim=-2)
        weights = self.gates[task](pooled).softmax(-1)[..., None]
        return self.towers[task]((experts * weights).sum(-2))


def pad(sequences, length: int) -> torch.Tensor:
    """Left-pad (and left-truncate) id lists."""
    return torch.tensor([[0] * (length - len(s[-length:])) + list(s[-length:]) for s in sequences])


def content_matrix(cfg, corpus, encoder) -> np.ndarray:
    """Text embeddings, concatenated with mean visual/audio features when available."""
    from ..retrieval.retriever import Retriever
    matrix = Retriever(corpus, encoder).item_matrix
    path = resolve(cfg, "embeddings", corpus.name, "features.npz")
    if cfg.multimodal.enabled and path.exists():
        from ..multimodal import FeatureStore
        store = FeatureStore(path)
        for modality, dim in sorted(store.dims().items()):
            extra = np.zeros((len(matrix), dim), dtype=np.float32)
            for item, features in store.items.items():
                if modality in features:
                    extra[item] = features[modality].mean(0)
            matrix = np.concatenate([matrix, extra], axis=1)
    return matrix


def build_model(name: str, cfg, corpus, encoder=None):
    b, length, n = cfg.baselines, cfg.history.max_length, max(corpus.items)
    if name in ("gru4rec", "sasrec", "bert4rec"):
        return {"gru4rec": GRU4Rec, "sasrec": SASRec, "bert4rec": BERT4Rec}[name](n, b, length)
    if encoder is None:
        from ..retrieval.encoders import build_encoder
        encoder = build_encoder(cfg)
    content = content_matrix(cfg, corpus, encoder)
    if name == "news_lstm":
        return NewsLSTM(n, b, length, content)
    if name == "mmoe":
        categories = {c for i in corpus.items.values() for c in i.categories[:1]}
        return MMoE(n, b, length, content, len(categories) + 1)
    raise ValueError(f"unknown baseline: {name}")


def _loss(model, inputs, targets, extra=None):
    """Cross-entropy at positions with a target; sampled softmax for large catalogues."""
    valid = targets > 0
    states = model(inputs)[valid]
    wanted = targets[valid]
    matrix = model.item_matrix()
    if len(matrix) > 20000:
        ids = torch.cat([wanted, torch.randint(1, len(matrix), (2000,), device=wanted.device)])
        ids, inverse = ids.unique(return_inverse=True)
        loss = F.cross_entropy(states @ matrix[ids].T, inverse[:len(wanted)])
    else:
        logits = states @ matrix.T
        logits[:, 0] = float("-inf")
        loss = F.cross_entropy(logits, wanted)
    if extra is not None:
        loss = loss + 0.2 * F.cross_entropy(model.category(model(inputs, task=1)[valid]), extra[wanted])
    return loss


class NeuralRecommender:
    def __init__(self, model, max_length: int):
        self.model, self.max_length = model.eval(), max_length

    @torch.no_grad()
    def rank(self, user, history, candidates):
        where = next(self.model.parameters()).device
        model = self.model.eval()
        if isinstance(model, BERT4Rec):
            history = list(history) + [model.n_items + 1]  # predict the appended mask
        state = model(pad([history], self.max_length).to(where))[0, -1]
        scores = (model.item_matrix()[list(candidates)] @ state).cpu().numpy()
        return [candidates[j] for j in np.argsort(-scores, kind="stable")]


def validation_ndcg(recommender, corpus, cfg, users) -> float:
    values = []
    for user in users:
        history, target = corpus.split(user, "val")
        cands = candidate_set(corpus, user, "val", cfg, cfg.seed)
        values.append(user_metrics(recommender.rank(user, history, cands), target, [10])["ndcg@10"])
    return float(np.mean(values))


def train_model(name: str, cfg, corpus, seed: int, encoder=None):
    set_seed(seed)
    b, length = cfg.baselines, cfg.history.max_length
    where = device()
    model = build_model(name, cfg, corpus, encoder).to(where)
    categories = None
    if isinstance(model, MMoE):
        names = {c: k + 1 for k, c in enumerate(sorted({c for i in corpus.items.values()
                                                         for c in i.categories[:1]}))}
        categories = torch.zeros(max(corpus.items) + 1, dtype=torch.long, device=where)
        for item in corpus.items.values():
            categories[item.id] = names[item.categories[0]] if item.categories else 0
    sequences = [s for s in (corpus.train_sequence(u) for u in corpus.users) if len(s) >= 2]
    optimiser = torch.optim.AdamW(model.parameters(), lr=b.lr)
    rng = np.random.default_rng(seed)
    users = corpus.users[:1000]
    recommender = NeuralRecommender(model, length)
    best, best_state, stale = -1.0, None, 0
    for epoch in range(b.epochs):
        model.train()
        order = rng.permutation(len(sequences))
        for start in range(0, len(order), b.batch_size):
            batch = [sequences[i] for i in order[start:start + b.batch_size]]
            if isinstance(model, BERT4Rec):  # cloze objective
                targets = pad(batch, length)
                mask = (torch.from_numpy(rng.random(targets.shape)) < b.mask_prob) & (targets > 0)
                mask[:, -1] = True
                inputs = targets.masked_fill(mask, model.n_items + 1)
                targets = targets.masked_fill(~mask, 0)
            else:
                window = [s[-(length + 1):] for s in batch]
                inputs = pad([s[:-1] for s in window], length)
                targets = pad([s[1:] for s in window], length)
            loss = _loss(model, inputs.to(where), targets.to(where), categories)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        score = validation_ndcg(recommender, corpus, cfg, users)
        log.info("%s seed %d epoch %d val NDCG@10 %.4f", name, seed, epoch + 1, score)
        if score > best:
            best, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= b.patience:
                break
    model.load_state_dict(best_state)
    path = resolve(cfg, "checkpoints", "baselines", corpus.name, f"{name}_seed{seed}.pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, path)
    return NeuralRecommender(model, length)
