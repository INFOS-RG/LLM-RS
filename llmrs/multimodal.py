"""Visual/audio features, the perceiver adapter and soft-token interleaving.

Optional media layout: data/raw/<dataset>/media/frames/<raw_item_id>/*.jpg
                       data/raw/<dataset>/media/audio/<raw_item_id>.wav
Extracted features:    data/embeddings/<dataset>/features.npz
"""
from __future__ import annotations

import sys

import numpy as np
import torch
from torch import nn

from .config import resolve
from .llm.base import MM_MARKER
from .utils import get_logger

log = get_logger("llmrs.multimodal")


class PerceiverAdapter(nn.Module):
    """Learned queries cross-attend to modality features and emit soft tokens."""

    def __init__(self, dims: dict, out_dim: int, hidden=256, heads=8, layers=2, tokens=4):
        super().__init__()
        self.config = {"dims": dims, "out_dim": out_dim, "hidden": hidden, "heads": heads,
                       "layers": layers, "tokens": tokens}
        self.project = nn.ModuleDict({m: nn.Linear(d, hidden) for m, d in dims.items()})
        self.modality = nn.ParameterDict({m: nn.Parameter(torch.zeros(hidden)) for m in dims})
        self.queries = nn.Parameter(torch.randn(tokens, hidden) * 0.02)
        self.attention = nn.ModuleList(nn.MultiheadAttention(hidden, heads, batch_first=True)
                                       for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.ffn = nn.ModuleList(nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 4 * hidden),
                                               nn.GELU(), nn.Linear(4 * hidden, hidden))
                                 for _ in range(layers))
        self.output = nn.Linear(hidden, out_dim)

    def forward(self, features: dict) -> torch.Tensor:
        context = torch.cat([self.project[m](x) + self.modality[m] for m, x in features.items()])[None]
        query = self.queries[None]
        for attention, norm, ffn in zip(self.attention, self.norms, self.ffn):
            query = query + attention(norm(query), context, context, need_weights=False)[0]
            query = query + ffn(query)
        return self.output(query[0])


class FeatureStore:
    def __init__(self, path):
        data = np.load(path)
        self.items: dict[int, dict] = {}
        for key in data.files:
            modality, item = key.split(":")
            self.items.setdefault(int(item), {})[modality] = np.atleast_2d(data[key]).astype(np.float32)

    def dims(self) -> dict:
        return {m: x.shape[1] for feats in self.items.values() for m, x in feats.items()}


class MMEmbedder:
    """Turn a prompt containing <mm:ID> markers into interleaved input embeddings."""

    def __init__(self, store, modalities, settings, checkpoint):
        self.store, self.modalities = store, set(modalities)
        self.settings, self.checkpoint, self.adapter = settings, checkpoint, None

    def ensure(self, out_dim, where) -> PerceiverAdapter:
        """Create (or load) the adapter once the LLM hidden size is known."""
        if self.adapter is not None:
            return self.adapter
        if self.checkpoint.exists():
            saved = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
            self.adapter = PerceiverAdapter(**saved["config"])
            self.adapter.load_state_dict(saved["state"])
        else:
            s = self.settings
            dims = {m: d for m, d in self.store.dims().items() if m in self.modalities}
            self.adapter = PerceiverAdapter(dims, out_dim, s["hidden"], s["heads"], s["layers"],
                                            s["soft_tokens"])
        return self.adapter.to(where)

    def embed(self, prompt: str, tokenizer, embed_layer) -> torch.Tensor:
        weight = embed_layer.weight
        self.ensure(weight.shape[1], weight.device)
        pieces = MM_MARKER.split(prompt)  # [text, id, text, id, ..., text]
        out = []
        for k, piece in enumerate(pieces):
            if k % 2 == 0:
                ids = tokenizer(piece, add_special_tokens=k == 0).input_ids
                if ids:
                    out.append(embed_layer(torch.tensor(ids, device=weight.device)))
                continue
            features = {m: torch.from_numpy(x).to(weight.device)
                        for m, x in self.store.items.get(int(piece), {}).items() if m in self.modalities}
            if features:
                out.append(self.adapter(features).to(weight.dtype))
        return torch.cat(out)

    def save(self) -> None:
        if self.adapter is not None:
            self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": self.adapter.config, "state": self.adapter.state_dict()}, self.checkpoint)


def load_embedder(cfg):
    """Return None when no feature file exists (text-only operation)."""
    path = resolve(cfg, "embeddings", cfg.dataset.name, "features.npz")
    if not path.exists():
        log.warning("no multimodal features at %s; running text-only", path)
        return None
    return MMEmbedder(FeatureStore(path), cfg.multimodal.modalities, dict(cfg.multimodal),
                      resolve(cfg, "checkpoints", "multimodal", cfg.dataset.name, "adapter.pt"))


def extract_features(cfg, corpus) -> int:
    """Encode frames with a frozen CLIP ViT and audio with a frozen BEATs model."""
    from PIL import Image
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    m, media = cfg.multimodal, resolve(cfg, "raw", corpus.name, "media")
    where = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = CLIPImageProcessor.from_pretrained(m.clip_model)
    clip = CLIPVisionModelWithProjection.from_pretrained(m.clip_model).to(where).eval()
    beats = None
    if "audio" in m.modalities and m.beats_checkpoint:
        sys.path.insert(0, str(m.beats_repo))
        from BEATs import BEATs, BEATsConfig
        saved = torch.load(m.beats_checkpoint, map_location="cpu")
        beats = BEATs(BEATsConfig(saved["cfg"]))
        beats.load_state_dict(saved["model"])
        beats.to(where).eval()

    features = {}
    for item in corpus.items.values():
        frames = sorted((media / "frames" / item.raw_id).glob("*.jpg"))
        if "visual" in m.modalities and frames:
            step = max(1, len(frames) // m.frames_per_item)
            images = [Image.open(f).convert("RGB") for f in frames[::step][:m.frames_per_item]]
            with torch.no_grad():
                pixels = processor(images=images, return_tensors="pt").pixel_values.to(where)
                features[f"visual:{item.id}"] = clip(pixels).image_embeds.cpu().numpy()
        audio = media / "audio" / f"{item.raw_id}.wav"
        if beats is not None and audio.exists():
            import soundfile
            from scipy.signal import resample_poly
            wave, rate = soundfile.read(audio, dtype="float32", always_2d=True)
            wave = resample_poly(wave.mean(1), 16000, rate).astype(np.float32)
            with torch.no_grad():
                signal = torch.from_numpy(wave)[None].to(where)
                padding = torch.zeros_like(signal, dtype=torch.bool)
                output = beats.extract_features(signal, padding_mask=padding)[0]
                features[f"audio:{item.id}"] = output.mean(1).cpu().numpy()

    out = resolve(cfg, "embeddings", corpus.name, "features.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **features)
    return len(features)
