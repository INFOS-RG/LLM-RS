# Data layout

Dataset files are not part of this repository. Each directory below is an empty placeholder
(`.gitkeep`); put the files there and run `llmrs preprocess -d <dataset>`.

All benchmark datasets used in this work are publicly available and could be downloaded alongside the released code for reproducibility.
[MIND: https://msnews.github.io, KuaiSAR: https://kuaisar.github.io or https://zenodo.org/record/8181109, Amazon Reviews: https://www.kaggle.com/datasets/dongrelaxman/amazon-reviews-dataset, MovieLens: https://movielens.org or https://grouplens.org/datasets/movielens/]

```
data/
├── raw/<name>/          original dataset files (input of `preprocess`)
├── processed/<name>/    items.jsonl · sequences.jsonl · stats.json · sft_*.jsonl · profiles.jsonl
├── embeddings/<name>/   cached item embeddings · features.npz (visual/audio features)
└── annotations/
    ├── evaluator/       annotations.jsonl   (input of `train evaluator`)
    └── user_study/      participant_XXX.csv · key.json   (written by `user-study prepare`)
```

## Raw files

Directories are searched recursively, so the extracted archive can be copied as is.

### `raw/ml-1m/` — MovieLens-1M (https://grouplens.org/datasets/movielens/1m/)

| File | Format |
|---|---|
| `ratings.dat` | `UserID::MovieID::Rating::Timestamp`; ratings ≥ `dataset.min_rating` (default 4) become interactions |
| `movies.dat` | `MovieID::Title (Year)::Genre1\|Genre2` (Latin-1) |
| `keywords.csv` *(optional)* | columns `movie_id,keywords`; appended to the item description |

### `raw/amazon-books/` — Amazon Reviews, Books (https://jmcauley.ucsd.edu/data/amazon/)

| File | Format |
|---|---|
| `reviews_Books*.json[.gz]`, `Books*.json[l][.gz]` | one JSON object per line; `reviewerID`/`user_id`, `asin`/`parent_asin`, `unixReviewTime`/`timestamp` |
| `meta_Books*.json[l][.gz]` | `asin`/`parent_asin`, `title`, `description`, `categories`/`category`, `brand`/`store` (JSON or Python-literal lines) |

### `raw/mind/` — MIND (https://msnews.github.io/)

| File | Format |
|---|---|
| `behaviors.tsv` | `ImpressionID  UserID  Time  History  Impressions`; the history of a user's earliest impression followed by clicked impressions (`-1`) in time order forms the sequence |
| `news.tsv` | `NewsID  Category  SubCategory  Title  Abstract  …` |

`train/` and `dev/` sub-folders are both read.

### `raw/kuaisar/` — KuaiSAR (https://kuaisar.github.io/)

| File | Format |
|---|---|
| `rec_inter.csv` | columns `user_id,item_id,timestamp,click`; rows with `click == 1` become interactions |
| `item_features.csv` | `item_id`, `first_level_category_name_en` … `fourth_level_category_name_en`, `item_type`, `upload_type` |
| `media/frames/<item_id>/*.jpg` *(optional)* | frames per item for `extract-features` |
| `media/audio/<item_id>.wav` *(optional)* | audio per item for `extract-features` |

`dataset.sample_users` (default 5929 for KuaiSAR) draws that many users before filtering.

## Processed files

`items.jsonl`

```json
{"id": 1, "raw_id": "1193", "title": "One Flew Over the Cuckoo's Nest (1975)", "description": "", "categories": ["Drama"], "attributes": {"year": "1975"}}
```

`sequences.jsonl` (chronological item ids)

```json
{"user": "1", "items": [42, 21, 2, 16], "timestamps": [978300760, 978300760, 978301968, 978302109]}
```

`sft_reasoner.jsonl`, `sft_profiler.jsonl`

```json
{"stage": "sft", "prompt": "TASK: EVALUATE …", "completion": "{\"steps\": {…}, \"score\": 8, \"summary\": \"…\"}"}
{"stage": "task", "prompt": "TASK: NEXT …", "completion": "<reasoning>", "item": "\nNext item: [17] Title"}
```

## Embeddings

`embeddings/<name>/items_<encoder>_<catalogue>.npy` caches item vectors (rebuilt automatically when
the encoder or catalogue changes). `features.npz` holds arrays named `visual:<item_id>` and
`audio:<item_id>`.
