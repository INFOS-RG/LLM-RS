"""Filtering, chronological ordering and id remapping."""
from __future__ import annotations

import numpy as np

from ..config import resolve
from ..utils import get_logger, write_json, write_jsonl
from .loaders import LOADERS

log = get_logger("llmrs.preprocess")


def k_core(rows, min_user: int, min_item: int, iterative: bool = True):
    """Drop users and items below the interaction thresholds."""
    while True:
        before = len(rows)
        rows = rows[rows.groupby("item").item.transform("size") >= min_item]
        rows = rows[rows.groupby("user").user.transform("size") >= min_user]
        if not iterative or len(rows) == before:
            return rows


def preprocess(cfg) -> dict:
    """Write items.jsonl, sequences.jsonl and stats.json for the configured dataset."""
    ds = cfg.dataset
    rows, metadata = LOADERS[ds.loader](resolve(cfg, "raw", ds.name), ds)
    if ds.sample_users and rows.user.nunique() > ds.sample_users:
        users = np.random.default_rng(cfg.seed).choice(np.sort(rows.user.unique()),
                                                       ds.sample_users, replace=False)
        rows = rows[rows.user.isin(users)]
    rows = k_core(rows, max(ds.min_user, 3), ds.min_item, ds.iterative_core)
    if rows.empty:
        raise ValueError("no interactions left after filtering")
    rows = rows.sort_values(["user", "ts"], kind="stable")

    raw_items = sorted(rows.item.unique().tolist())
    item_ids = {raw: k + 1 for k, raw in enumerate(raw_items)}
    info = metadata(set(raw_items))
    items = []
    for raw, idx in item_ids.items():
        record = info.get(raw, {"title": "", "description": "", "categories": [], "attributes": {}})
        record["title"] = record["title"] or f"Item {raw}"
        items.append({"id": idx, "raw_id": str(raw), **record})
    sequences = [{"user": str(user), "items": [item_ids[i] for i in group.item],
                  "timestamps": group.ts.tolist()}
                 for user, group in rows.groupby("user", sort=True)]

    out = resolve(cfg, "processed", ds.name)
    write_jsonl(out / "items.jsonl", items)
    write_jsonl(out / "sequences.jsonl", sequences)
    stats = {"users": len(sequences), "items": len(items), "interactions": int(len(rows)),
             "avg_sequence_length": round(len(rows) / len(sequences), 2)}
    write_json(out / "stats.json", stats)
    log.info("%s: %s", ds.name, stats)
    return stats
