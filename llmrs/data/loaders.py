"""Raw dataset readers.

Every loader takes (raw_dir, dataset_cfg) and returns
  interactions: DataFrame[user, item, ts]
  metadata:     function(set_of_raw_item_ids) -> {raw_id: {title, description, categories, attributes}}
"""
from __future__ import annotations

import ast
import csv
import gzip
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def _find(raw: Path, *patterns: str, exclude: str | None = None) -> list[Path]:
    for pattern in patterns:
        hits = sorted(p for p in raw.rglob(pattern) if not (exclude and p.name.startswith(exclude)))
        if hits:
            return hits
    raise FileNotFoundError(f"none of {patterns} found under {raw}")


def _record(title="", description="", categories=(), attributes=None) -> dict:
    if title is None:
        title = ""
    if description is None:
        description = ""
    if isinstance(categories, str):
        categories = [categories]
    return {"title": str(title).strip(), "description": str(description).strip(),
            "categories": [str(c).strip() for c in categories if c and str(c).strip()],
            "attributes": attributes or {}}


def _first_value(record: dict, *keys: str):
    """Return the first present field without treating numeric zero as missing."""
    for key in keys:
        value = record.get(key)
        if value is not None and value != "":
            return value
    return None


def load_ml1m(raw: Path, cfg):
    rows = pd.read_csv(_find(raw, "ratings.dat")[0], sep="::", engine="python",
                       names=["user", "item", "rating", "ts"])
    rows = rows[rows.rating >= cfg.get("min_rating", 4)]

    def metadata(wanted):
        keywords = {}
        extra = list(raw.rglob("keywords.csv"))
        if extra:
            with open(extra[0], encoding="utf-8") as handle:
                keywords = {str(r["movie_id"]): r["keywords"] for r in csv.DictReader(handle)}
        out = {}
        with open(_find(raw, "movies.dat")[0], encoding="latin-1") as handle:
            for line in handle:
                movie, title, genres = line.rstrip("\n").split("::")
                if int(movie) not in wanted:
                    continue
                year = re.search(r"\((\d{4})\)\s*$", title)
                out[int(movie)] = _record(title, keywords.get(str(movie), ""), genres.split("|"),
                                          {"year": year[1]} if year else {})
        return out

    return rows[["user", "item", "ts"]], metadata


def _json_lines(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield ast.literal_eval(line)  # 2014 metadata uses Python literals


def load_amazon_books(raw: Path, cfg):
    review_files = _find(raw, "reviews_Books*.json*", "Books*.json*", exclude="meta_")
    rows = pd.DataFrame(
        ((_first_value(r, "reviewerID", "user_id"),
          _first_value(r, "parent_asin", "asin"),
          _first_value(r, "unixReviewTime", "timestamp"))
         for path in review_files for r in _json_lines(path)),
        columns=["user", "item", "ts"])

    def metadata(wanted):
        out = {}
        for path in _find(raw, "meta_Books*.json*"):
            for meta in _json_lines(path):
                key = _first_value(meta, "parent_asin", "asin")
                if key not in wanted:
                    continue
                desc = meta.get("description", "")
                desc = " ".join(desc) if isinstance(desc, list) else desc
                cats = meta.get("categories") or meta.get("category") or []
                if cats and isinstance(cats[0], list):
                    cats = cats[0]
                attrs = {k: str(meta[k]) for k in ("brand", "store") if meta.get(k)}
                out[key] = _record(meta.get("title", ""), desc, cats, attrs)
        return out

    return rows.dropna(), metadata


def load_mind(raw: Path, cfg):
    histories, clicks = {}, []
    for path in _find(raw, "behaviors.tsv"):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                _, user, when, history, impressions = line.rstrip("\n").split("\t")
                ts = datetime.strptime(when, "%m/%d/%Y %I:%M:%S %p").replace(
                    tzinfo=timezone.utc).timestamp()
                if history and (user not in histories or ts < histories[user][0]):
                    histories[user] = (ts, history.split())
                for entry in impressions.split():
                    news, _, label = entry.rpartition("-")
                    if label == "1":
                        clicks.append((user, news, ts))
    first = [(user, news, ts - len(items) + k) for user, (ts, items) in histories.items()
             for k, news in enumerate(items)]
    rows = pd.DataFrame(first + clicks, columns=["user", "item", "ts"]).drop_duplicates()

    def metadata(wanted):
        out = {}
        for path in _find(raw, "news.tsv"):
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    news, cat, sub, title, abstract = line.rstrip("\n").split("\t")[:5]
                    if news in wanted:
                        out[news] = _record(title, abstract, [cat, sub])
        return out

    return rows, metadata


def load_kuaisar(raw: Path, cfg):
    rows = pd.read_csv(_find(raw, "rec_inter.csv")[0],
                       usecols=["user_id", "item_id", "timestamp", "click"])
    rows = rows[rows.click == 1].rename(columns={"user_id": "user", "item_id": "item", "timestamp": "ts"})

    def metadata(wanted):
        frame = pd.read_csv(_find(raw, "item_features.csv")[0])
        frame = frame[frame.item_id.isin(wanted)]
        out = {}
        for row in frame.to_dict("records"):
            cats = [str(row.get(f"{level}_level_category_name_en", ""))
                    for level in ("first", "second", "third", "fourth")]
            cats = [c for c in cats if c and c.lower() not in ("empty", "nan", "unknown")]
            attrs = {k: str(row[k]) for k in ("item_type", "upload_type") if pd.notna(row.get(k))}
            title = f"{cats[-1] if cats else 'Video'} video {row['item_id']}"
            out[row["item_id"]] = _record(title, "", cats, attrs)
        return out

    return rows[["user", "item", "ts"]], metadata


LOADERS = {"ml1m": load_ml1m, "amazon_books": load_amazon_books, "mind": load_mind,
           "kuaisar": load_kuaisar}
