#!/usr/bin/env bash
# Full experiment sequence for one dataset:  scripts/run_experiments.sh ml1m
set -euo pipefail
D="${1:?usage: run_experiments.sh <ml1m|amazon_books|mind|kuaisar>}"

llmrs preprocess -d "$D"
if [[ "$D" == "kuaisar" ]]; then llmrs extract-features -d "$D"; fi
llmrs train supervision -d "$D"
llmrs train retriever -d "$D"
llmrs train evaluator -d "$D"
llmrs train profiler -d "$D"
llmrs train reasoner -d "$D"

for m in popularity last_item gru4rec sasrec bert4rec prompt; do
  llmrs baseline -d "$D" -m "$m" --all-seeds
done
if [[ "$D" == "mind" ]]; then llmrs baseline -d "$D" -m news_lstm --all-seeds; fi
if [[ "$D" == "kuaisar" ]]; then llmrs baseline -d "$D" -m mmoe --all-seeds; fi

for v in rag hybrid ft; do
  llmrs evaluate -d "$D" -v "$v" --all-seeds
  llmrs explain -d "$D" -v "$v" -n 53
  llmrs explain-eval -d "$D" -f "results/explanations/$(python -c "from llmrs.config import load_config; print(load_config('$D').dataset.name)")/llm-rs-$v.jsonl" --name "llm-rs-$v"
  llmrs benchmark -d "$D" -v "$v"
done
for a in no_profile no_cot no_rerank no_facts profile_only; do
  llmrs evaluate -d "$D" -v hybrid -a "$a" --all-seeds
done
for m in sasrec bert4rec; do llmrs benchmark -d "$D" -m "$m"; done
llmrs report
