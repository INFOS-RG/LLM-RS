"""End-to-end checks on synthetic data with the mock LLM and hashing encoder."""
import csv

import numpy as np
import pytest

from llmrs.data.corpus import Corpus
from llmrs.data.preprocess import preprocess
from llmrs.evaluation.metrics import user_metrics
from llmrs.evaluation.protocol import candidate_set
from llmrs.evaluation.runner import evaluate
from llmrs.evaluation.user_study import krippendorff_alpha
from llmrs.pipeline import LLMRS
from llmrs.reporting import report
from llmrs.stages.ranking import rank_candidates
from tests.toy import toy_config


@pytest.mark.parametrize("dataset", ["ml1m", "amazon_books", "mind", "kuaisar"])
def test_loaders(tmp_path, dataset):
    cfg = toy_config(tmp_path, dataset)
    stats = preprocess(cfg)
    corpus = Corpus.load(cfg)
    assert stats["users"] > 0 and len(corpus.items) == stats["items"]
    assert all(corpus.items[i].title for i in corpus.items)


def test_metrics_and_ranking():
    assert user_metrics([3, 1, 2], 1, [1, 5]) == {
        "mrr": 0.5, "hr@1": 0.0, "ndcg@1": 0.0, "hr@5": 1.0, "ndcg@5": pytest.approx(1 / np.log2(3))}
    ranked = rank_candidates([1, 2, 3], [10, 9, 8], [0, 0, 0], {1: ["a"], 2: ["a"], 3: ["b"]}, 0.6, 0.3, 1.0)
    assert [r["item"] for r in ranked] == [1, 3, 2]  # the duplicate category is demoted
    assert krippendorff_alpha([[1, 1], [5, 5], [3, 3]]) == 1.0


def test_pipeline_and_evaluation(tmp_path):
    cfg = toy_config(tmp_path)
    preprocess(cfg)
    corpus = Corpus.load(cfg)
    user = corpus.users[0]
    history, target = corpus.split(user, "test")
    cands = candidate_set(corpus, user, "test", cfg, 42)
    assert cands == candidate_set(corpus, user, "test", cfg, 42)
    assert len(cands) == 20 and target in cands and not set(cands) & set(history)
    model = LLMRS(cfg, corpus)
    result = model.recommend(history, cands, k=3)
    assert sorted(result["ranking"]) == sorted(cands)
    assert len(result["recommendations"]) == 3 and result["recommendations"][0]["explanation"]
    assert evaluate(model, corpus, cfg, "llm-rs-rag", 42)["summary"]["hr@10"] >= 0
    report(cfg)
    with open(tmp_path / "results" / "tables" / "performance.csv") as handle:
        assert next(csv.DictReader(handle))["model"] == "llm-rs-rag"


@pytest.mark.parametrize("ablation", ["no_profile", "no_cot", "no_rerank", "no_facts", "profile_only"])
def test_ablations(tmp_path, ablation):
    cfg = toy_config(tmp_path, "ml1m", ablation)
    preprocess(cfg)
    corpus = Corpus.load(cfg)
    user = corpus.users[0]
    cands = candidate_set(corpus, user, "test", cfg, 42)
    ranking = LLMRS(cfg, corpus).rank(user, corpus.split(user, "test")[0], cands)
    assert sorted(ranking) == sorted(cands)


def test_user_study_round_trip(tmp_path):
    import csv
    import json

    from llmrs.evaluation import user_study
    files = {}
    for dataset in ("a", "b"):
        for model in ("ours", "base"):
            path = tmp_path / f"{dataset}_{model}.jsonl"
            path.write_text("".join(json.dumps({"user": f"u{k}", "item": k, "title": f"T{k}",
                                                "explanation": f"{model} text {k}"}) + "\n"
                                    for k in range(8)))
            files[(dataset, model)] = path
    out = tmp_path / "packets"
    user_study.prepare(files, out, participants=3, per_participant=2, shared=2, seed=1)
    for packet in out.glob("participant_*.csv"):
        rows = list(csv.DictReader(open(packet, encoding="utf-8")))
        assert len(rows) == (2 + 2) * 2  # (shared + assigned) instances x models
        for k, row in enumerate(rows):
            row.update({c: str(1 + (k + len(c)) % 5) for c in user_study.CRITERIA})
            row["preferred"] = "1" if k % 2 == 0 else ""
        with open(packet, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    result = user_study.analyze(out, "ours", "base")
    assert set(result["ratings"]) == {"ours", "base"} and "krippendorff_alpha" in result


def test_bundled_resources_fallback(monkeypatch, tmp_path):
    import llmrs.config as config_module

    monkeypatch.setattr(config_module, "ROOT", tmp_path)
    cfg = config_module.load_config()
    assert cfg.dataset.loader == "ml1m"
    assert config_module.resolve(cfg, "prompts", "profile.txt").is_file()


def test_ml1m_keywords_are_loaded(tmp_path):
    from llmrs.utils import read_jsonl

    cfg = toy_config(tmp_path, "ml1m")
    keywords = tmp_path / "raw" / cfg.dataset.name / "keywords.csv"
    keywords.write_text("movie_id,keywords\n1,tag one\n", encoding="utf-8")
    preprocess(cfg)
    items = read_jsonl(tmp_path / "processed" / cfg.dataset.name / "items.jsonl")
    item = next(row for row in items if row["raw_id"] == "1")
    assert item["description"] == "tag one"


def test_bundled_resources_match_repository_files():
    import hashlib
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    pairs = [(root / "configs" / "default.yaml",
              root / "llmrs" / "_resources" / "configs" / "default.yaml")]
    for folder in ("datasets", "variants", "ablations"):
        source = root / "configs" / folder
        bundled = root / "llmrs" / "_resources" / "configs" / folder
        pairs.extend((path, bundled / path.name) for path in source.glob("*.yaml"))
    source, bundled = root / "prompts", root / "llmrs" / "_resources" / "prompts"
    pairs.extend((path, bundled / path.name) for path in source.glob("*.txt"))
    for original, packaged in pairs:
        assert packaged.is_file()
        assert hashlib.sha256(original.read_bytes()).digest() == hashlib.sha256(packaged.read_bytes()).digest()
