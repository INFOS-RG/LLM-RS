# LLM-RS

Sequential recommendation with explicit reasoning chains. A user's interaction history is
turned into a structured preference profile, candidate items are evaluated against that profile
with step-by-step reasoning, and the highest-ranked items are returned together with
natural-language explanations.

```mermaid
flowchart TD
    H[User history] --> S1["Stage 1 · Profiling<br/>recent + salient items → JSON profile"]
    S1 --> R["Retriever<br/>bi-encoder → top-N candidates"]
    R --> S2["Stage 2 · Reasoning<br/>5-step evaluation of every candidate<br/>(retrieved facts, repeated runs → mean score)"]
    F[(Item facts)] --> S2
    S2 --> S3["Stage 3 · Ranking<br/>score + explanation quality − diversity penalty"]
    S3 --> E["Synthesis<br/>concise explanation for the top-K"]
    E --> O["Ranked items + explanations"]
```

| Stage | Module | What it does |
|---|---|---|
| 1 | `llmrs/stages/profiling.py` | Keeps the last `L` interactions, adds the `m` most salient older items (co-occurrence with recent items + TF-IDF), and asks an LLM for a JSON profile (`dominant_categories`, `preferred_attributes`, `quality_indicators`, `observed_negatives`, `temporal_pattern`). |
| retrieval | `llmrs/retrieval/` | Bi-encoder shortlist of `N` candidates from the history and profile; per-item fact retrieval (top-`k` facts most similar to the profile). |
| 2 | `llmrs/stages/reasoning.py` | Prompts the LLM to evaluate each candidate in five steps (category alignment, attribute match, quality consistency, negative avoidance, novelty/serendipity) and return a 1–10 score. The evaluation is repeated `reasoning.runs` times; scores are averaged. |
| 3 | `llmrs/stages/ranking.py`, `llmrs/quality.py` | `final = α·minmax(score) + β·quality − γ·max Jaccard(categories of already selected items)`, selected greedily. `quality` comes from a fine-tuned BERT explanation evaluator (or a lexical scorer). |
| synthesis | `llmrs/pipeline.py` | Rewrites the reasoning of each top-K item as a short user-facing explanation. |

## Model variants

| Variant | `-v` | Stage 1 | Stages 2–3 and synthesis |
|---|---|---|---|
| RAG | `rag` | API model | API model |
| Hybrid | `hybrid` | LoRA-tuned Phi-2 | API model |
| Fine-tuned | `ft` | LoRA-tuned LLaMA-2-7B | same LoRA-tuned LLaMA-2-7B |

Backends (`llm.<stage>.backend`): `openai` (chat-completions client), `hf` (local Hugging Face
causal LM with an optional LoRA adapter), `mock` (deterministic offline backend for dry runs).

Ablations (`-a`): `no_profile`, `no_cot`, `no_rerank`, `no_facts`, `profile_only`.

## Repository layout

```
configs/            default.yaml · datasets/ · variants/ · ablations/
prompts/            prompt templates (profile, reasoning, direct_score, synthesis, next_item, llm_rank)
llmrs/
  cli.py            `llmrs` command
  pipeline.py       LLMRS: profile → retrieve → reason → rank → explain
  stages/           profiling · reasoning · ranking
  retrieval/        encoders · retriever · fact store
  llm/              OpenAI, Hugging Face and mock backends, response cache
  data/             loaders · preprocessing · corpus
  training/         retriever (InfoNCE) · supervision · LoRA · explanation evaluator
  baselines/        popularity, last item, GRU4Rec, SASRec, BERT4Rec, news LSTM, MMoE,
                    prompt ranker, external-ranking adapter
  evaluation/       protocol · metrics · runner · explanation metrics · significance ·
                    user study · efficiency
  multimodal.py     CLIP/BEATs feature extraction, perceiver adapter, soft-token interleaving
  quality.py        explanation-quality scorers
  reporting.py      tables and figures
scripts/            run_experiments.sh
tests/              synthetic-data and tiny-model tests
data/               raw/ processed/ embeddings/ annotations/   (empty placeholders, see data/README.md)
checkpoints/        retriever/ reasoner/ profiler/ evaluator/ baselines/ multimodal/   (empty placeholders)
results/            metrics/ predictions/ explanations/ profiles/ tables/ figures/ logs/   (empty placeholders)
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install .
# To install the test tools as well:
pip install ".[test]"
cp .env.example .env            # fill in the values, then:
set -a; source .env; set +a
```

For a source checkout, `pip install -r requirements.txt` followed by `pip install -e .` is also
supported. The wheel includes the default YAML configurations and prompt templates. When the
package is installed, input data, checkpoints and results are stored relative to the current
working directory. Set `LLMRS_HOME` to another project directory to change that location.

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | credentials for API-backed stages |
| `OPENAI_MODEL` | chat model used by every `openai` stage (`llm.<stage>.model` defaults to it) |
| `OPENAI_BASE_URL` | optional, for OpenAI-compatible endpoints |
| `HF_TOKEN` | optional, for gated Hugging Face models |
| `LLMRS_HOME` | optional project directory for raw/processed data, embeddings, checkpoints and results; defaults to the repository root for a source checkout or the current directory for an installed package |

## Data

Dataset contents are intentionally not included; the corresponding directories are committed as empty placeholders.
The package expects the dataset files described in [`data/README.md`](data/README.md) to be supplied
by the user. Dataset files are not bundled with the package.

Place the raw files of each dataset in `data/raw/<name>/` (file names and formats are listed in
[`data/README.md`](data/README.md)). Config names and directory names:

| `-d` | directory | |
|---|---|---|
| `ml1m` | `ml-1m` | MovieLens-1M |
| `amazon_books` | `amazon-books` | Amazon Reviews, Books |
| `mind` | `mind` | MIND news |
| `kuaisar` | `kuaisar` | KuaiSAR short video |

## Quick start

```bash
llmrs preprocess -d ml1m                      # raw files → data/processed/ml-1m/
llmrs train supervision -d ml1m               # teacher LLM writes fine-tuning records
llmrs train retriever   -d ml1m               # contrastive bi-encoder
llmrs train evaluator   -d ml1m               # explanation-quality BERT (needs annotations)
llmrs evaluate -d ml1m -v rag                 # rank held-out items with the RAG variant
llmrs explain  -d ml1m -v rag -n 20           # generate explanations for 20 users
llmrs report   -d ml1m                        # tables and figures from results/metrics/
```

The complete sequence for one dataset (preprocessing, training, baselines, all variants,
ablations, explanation evaluation, benchmarks, report) is in `scripts/run_experiments.sh`:

```bash
scripts/run_experiments.sh ml1m
```

## Commands

All commands accept `-d <dataset>`, `-v <rag|hybrid|ft>`, `-a <ablation>`, `-c <extra.yaml>` and any
number of `--set key=value` overrides (for example `--set evaluation.max_users=200`).

| Command | Description |
|---|---|
| `preprocess` | Reads raw files, applies filtering, orders interactions chronologically, remaps ids, writes `items.jsonl`, `sequences.jsonl`, `stats.json`. |
| `extract-features` | Encodes item frames (CLIP ViT) and audio (BEATs) into `data/embeddings/<name>/features.npz`. |
| `train retriever` | Fine-tunes the bi-encoder with in-batch InfoNCE; logs validation Recall@100. |
| `train supervision` | Uses `llm.teacher` to write `sft_reasoner.jsonl`, `sft_profiler.jsonl`, `profiles.jsonl` from training interactions only. |
| `train profiler` | LoRA fine-tuning of the Stage-1 model (Phi-2) on profile records. |
| `train reasoner` | Two-stage LoRA fine-tuning (candidate-evaluation SFT, then next-item task) with early stopping on validation NDCG@10; also trains the perceiver adapter when multimodal features exist. |
| `train evaluator` | Trains the explanation-quality BERT from `data/annotations/evaluator/annotations.jsonl`. |
| `evaluate` | Ranks the held-out item of every user; writes per-user metrics. `--all-seeds` repeats for every seed in `seeds`; `--split val` evaluates the validation item. |
| `baseline -m <name>` | `popularity`, `last_item`, `gru4rec`, `sasrec`, `bert4rec`, `news_lstm`, `mmoe`, `prompt`, `external`. |
| `export-candidates` | Writes the exact candidate lists used by `evaluate` so other code bases can rank the same sets. |
| `explain` | Produces top-1 explanations for sampled users. |
| `explain-eval` | Factual consistency (NLI), groundedness (entity linking) and Dist-2 for an explanations file. |
| `user-study prepare` / `analyze` | Builds blinded rating sheets; computes mean ratings, Krippendorff's α, paired Wilcoxon tests and A/B preference statistics. |
| `compare A B` | Mean ± std over seeds and a paired Wilcoxon signed-rank test over users. |
| `benchmark` | Latency (mean, P50, P95), local FLOPs, parameters and API token usage. |
| `report` | Aggregates `results/metrics/` into `results/tables/*.csv` and `results/figures/*.png`. |

Examples:

```bash
llmrs evaluate -d amazon_books -v hybrid -a no_cot --all-seeds
llmrs baseline -d ml1m -m sasrec --all-seeds
llmrs baseline -d ml1m -m external --name p5 --rankings my_p5_rankings.jsonl
llmrs compare  -d ml1m llm-rs-hybrid sasrec --metric ndcg@10
llmrs explain-eval -d ml1m -f results/explanations/ml-1m/llm-rs-hybrid.jsonl --name llm-rs-hybrid
llmrs user-study prepare --files ml-1m:llm-rs-hybrid:path1.jsonl ml-1m:p5:path2.jsonl
llmrs user-study analyze --proposed llm-rs-hybrid --baseline p5
```

### Evaluation protocol

`evaluation.protocol: sampled` ranks the held-out item against `evaluation.negatives` random unseen
items; `full` ranks it against the whole catalogue (the retriever then shortlists `N` items).
Candidate sets are derived from `(seed, user, split)`, so every model ranks identical lists.
Reported metrics: HR@K, NDCG@K for K in `evaluation.ks`, and MRR. Splits are leave-one-out:
last item → test, second-to-last → validation, the rest → training.

### Multimodal input

With `multimodal.enabled: true` and a `features.npz` file, every item prompt carries an `<mm:ID>`
marker. Local Hugging Face models of the `ft` variant replace each marker with soft tokens
produced by a perceiver adapter (2 cross-attention layers, 256 hidden units, 8 heads by default)
trained jointly with LoRA; API backends receive the textual item description. `--set
multimodal.modalities=[visual]` selects modalities.

## Configuration

`configs/default.yaml` documents every key; dataset, variant and ablation files are merged on top.

| Section | Keys |
|---|---|
| `dataset` | `name`, `loader`, `min_user`, `min_item`, `iterative_core`, `sample_users`, `min_rating` (ML-1M) |
| `history` | `max_length` |
| `profiling` | `recent_items` (L), `salient_items` (m), `w_cooccurrence`, `w_tfidf`, `cooccurrence_window`, `item_chars`, `temperature`, `max_tokens` |
| `retriever` | `backend` (`transformer`/`hashing`), `model`, `candidates` (N), `facts_top_k`, `epochs`, `lr`, `batch_size`, `temperature`, `max_pairs_per_user` |
| `reasoning` | `runs`, `temperature`, `max_tokens`, `concurrency` |
| `ranking` | `alpha`, `beta`, `gamma`, `top_k`, `quality_model` (`bert`/`overlap`) |
| `synthesis` | `temperature`, `max_tokens` |
| `llm` | `cache`; per stage (`profile`, `reasoning`, `synthesis`, `teacher`): `backend`, `model`, `adapter` |
| `ablation` | `use_profile`, `use_cot`, `use_rerank`, `use_facts`, `profile_only` |
| `evaluation` | `protocol`, `negatives`, `ks`, `max_users` |
| `finetune` | `lora_r`, `lora_alpha`, `target_modules`, `lr`, `micro_batch`, `accumulation`, `epochs`, `patience`, `warmup_ratio`, `max_length`, `item_loss_weight`, `supervision_users`, `val_users`, `val_negatives` |
| `baselines` | `hidden`, `layers`, `heads`, `dropout`, `lr`, `batch_size`, `epochs`, `patience`, `mask_prob`, `experts` |
| `evaluator` | `model`, `epochs`, `lr`, `batch_size`, `max_length`, `calibration_size`, `test_size`, `decorrelation_weight` |
| `multimodal` | `enabled`, `modalities`, `clip_model`, `beats_repo`, `beats_checkpoint`, `frames_per_item`, `hidden`, `heads`, `layers`, `soft_tokens` |
| `explanation_eval` | `nli_model` (`overlap` selects the lexical scorer) |
| `paths` | `raw`, `processed`, `embeddings`, `annotations`, `checkpoints`, `results`, `prompts` |

LLM responses are cached on disk (`results/logs/llm_cache/`, keyed by model, prompt, temperature,
token limit and repetition index), so interrupted runs resume without repeating calls. Set
`llm.cache=false` to disable. Unparseable responses are counted; the share is stored as
`parse_failure_rate` in each metrics file.

## Output formats

| Path | Content |
|---|---|
| `data/processed/<name>/items.jsonl` | `{"id", "raw_id", "title", "description", "categories", "attributes"}` |
| `data/processed/<name>/sequences.jsonl` | `{"user", "items": [ids…], "timestamps": […]}` |
| `results/metrics/<name>/<model>_seed<S>.json` | `model`, `dataset`, `seed`, `split`, `protocol`, `summary` (mean metrics), `users` (per-user metrics, history length, seconds), `parse_failure_rate` |
| `results/metrics/<name>/explanation_<model>.json` | `n`, `factual_consistency`, `groundedness`, `dist_2` |
| `results/metrics/<name>/efficiency_<model>.json` | latency percentiles, FLOPs, parameters, token usage |
| `results/metrics/user_study.json` | mean ratings, Krippendorff's α, Wilcoxon p-values, A/B preference |
| `results/predictions/<name>/` | top-20 ranked raw item ids per user; `candidates_seed<S>.jsonl` |
| `results/explanations/<name>/<model>.jsonl` | one record per explained user (format below) |
| `results/profiles/<name>/` | cached Stage-1 profiles |
| `results/tables/*.csv` | `performance`, `ablation`, `explanation`, `user_study`, `efficiency` |
| `results/figures/*.png` | performance bars, history-length curves, efficiency scatter, explanation radar, trade-off plot |

Explanation record (also the input format of `explain-eval`; `item` may be a raw id and `history`
may be omitted for externally produced files):

```json
{"user": "30", "history": [18, 38, 5], "item": 32, "title": "Movie 38 (1999)",
 "explanation": "We suggest Movie 38 (1999) because it matches your recent interests.",
 "reasoning": "Category Alignment: Shares Drama.\nMatches the categories in the profile.",
 "facts": ["title: Movie 38 (1999)", "category: Drama", "year: 1999"]}
```

Stage-1 profile:

```json
{"dominant_categories": ["Action", "Drama"], "preferred_attributes": {}, "quality_indicators": [],
 "observed_negatives": [], "temporal_pattern": "stable"}
```

Annotation record for `train evaluator` (three raters, 1–5 scale; majority vote per dimension):

```json
{"explanation": "…", "facts": ["title: …"], "ratings": {"clarity": [4, 5, 4], "coherence": [4, 4, 3], "grounding": [5, 5, 4]}}
```

External rankings for `baseline -m external` (raw ids, best first):

```json
{"user": "42", "ranking": ["318", "296", "593"]}
```

## Python API

```python
from llmrs.config import load_config
from llmrs.data.corpus import Corpus
from llmrs.pipeline import LLMRS

cfg = load_config("ml1m", "hybrid")
corpus = Corpus.load(cfg)
model = LLMRS(cfg, corpus)

user = corpus.users[0]
history, target = corpus.split(user, "test")
result = model.recommend(history, k=5)

result["profile"]            # Stage-1 JSON profile
result["ranking"]            # item ids, best first
for rec in result["recommendations"]:
    print(rec["title"], rec["final_score"], rec["explanation"])
```

`recommend(history, pool=None, k=None, explain=True)` accepts a candidate pool (default: all unseen
items) and returns `profile`, `ranking`, `recommendations`, `evaluations` (per-candidate scores,
reasoning, facts) and `timing`. Anything exposing `rank(user, history, candidates) -> list[int]`
can be passed to `llmrs.evaluation.runner.evaluate`.

### Extending

- **New dataset:** add a loader to `llmrs/data/loaders.py` returning `(DataFrame[user, item, ts], metadata_fn)`, register it in `LOADERS`, and add `configs/datasets/<name>.yaml`.
- **New LLM backend:** subclass `llmrs.llm.base.LLM`, implement `_complete(prompt, temperature, max_tokens)`, and register it in `llmrs/llm/factory.py`.
- **New baseline:** implement `rank(user, history, candidates)` and call `evaluate(...)`.
- **Prompts:** edit the files in `prompts/`; they are read at start-up.

## Tests

```bash
pytest -q
```

The suite builds small synthetic datasets in each raw format and runs the loaders, the full
pipeline (mock LLM, hashing encoder), all ablations, the neural baselines, retriever and evaluator
training, supervision-data generation, LoRA fine-tuning and the perceiver adapter (tiny randomly
initialised models), the user-study workflow and reporting. No network access or dataset files
are required.
