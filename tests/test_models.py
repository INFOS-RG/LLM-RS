"""Training and local-model code paths, using tiny randomly initialised models."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("tokenizers")
pytest.importorskip("peft")

from llmrs.data.corpus import Corpus
from llmrs.data.preprocess import preprocess
from tests.toy import save_tiny_bert, tiny_llama, tiny_tokenizer, toy_config


def prepare(tmp_path, *extra):
    cfg = toy_config(tmp_path, "ml1m", None, *extra)
    preprocess(cfg)
    corpus = Corpus.load(cfg)
    words = [i.text() for i in corpus.items.values()] + ["clear reason . score Profile Recent"]
    return cfg, corpus, tiny_tokenizer(words)


@pytest.mark.parametrize("name", ["gru4rec", "sasrec", "bert4rec", "news_lstm", "mmoe"])
def test_neural_baselines(tmp_path, name):
    from llmrs.baselines.neural import train_model
    from llmrs.evaluation.runner import evaluate
    cfg, corpus, _ = prepare(tmp_path)
    result = evaluate(train_model(name, cfg, corpus, 42), corpus, cfg, name, 42)
    assert 0 <= result["summary"]["ndcg@10"] <= 1


def test_retriever_and_evaluator(tmp_path):
    from llmrs.quality import BertQuality
    from llmrs.training.evaluator import train_evaluator
    from llmrs.training.retriever import train_retriever
    cfg, corpus, tokenizer = prepare(tmp_path, "retriever.epochs=1", "evaluator.epochs=1",
                                     "retriever.backend=transformer")
    base = tmp_path / "tiny-bert"
    save_tiny_bert(base, tokenizer)
    cfg.retriever["model"] = str(base)
    cfg.evaluator["model"] = str(base)
    assert 0 <= train_retriever(cfg, corpus)["val_recall@100"] <= 1
    rng = np.random.default_rng(0)
    rows = [{"explanation": f"clear reason . Movie {k}", "facts": ["title: Movie"],
             "ratings": {d: rng.integers(1, 6, 3).tolist() for d in ("clarity", "coherence", "grounding")}}
            for k in range(30)]
    assert "test_spearman" in train_evaluator(cfg, rows)
    scores = BertQuality(str(tmp_path / "checkpoints" / "evaluator")).score(["clear"], [["x"]])
    assert 0 <= scores[0] <= 1


def test_supervision_lora_and_adapter(tmp_path):
    from llmrs.llm.hf_backend import HFLLM
    from llmrs.multimodal import FeatureStore, MMEmbedder
    from llmrs.training.lora import train_lora
    from llmrs.training.supervision import build_supervision
    from llmrs.utils import read_jsonl
    cfg, corpus, tokenizer = prepare(tmp_path, "finetune.epochs=1", "finetune.supervision_users=4",
                                     "finetune.max_length=256")
    build_supervision(cfg, corpus)
    records = read_jsonl(tmp_path / "processed" / "ml-1m" / "sft_reasoner.jsonl")
    assert {r["stage"] for r in records} == {"sft", "task"}

    np.savez(tmp_path / "features.npz", **{f"visual:{i}": np.random.rand(2, 8).astype("float32")
                                           for i in corpus.items})
    mm = MMEmbedder(FeatureStore(tmp_path / "features.npz"), ["visual"],
                    {"hidden": 16, "heads": 2, "layers": 2, "soft_tokens": 2}, tmp_path / "adapter.pt")
    for record in records:
        record["prompt"] += " <mm:1>"
    out = tmp_path / "adapter"
    history = train_lora(cfg, records, "unused", out, model=tiny_llama(), tokenizer=tokenizer, mm=mm)
    assert history and (out / "adapter_config.json").exists() and (tmp_path / "adapter.pt").exists()

    llm = HFLLM("tiny", model=tiny_llama(), tokenizer=tokenizer, mm=mm)
    assert isinstance(llm.generate("Movie 1 <mm:1> Categories", max_tokens=3), str)
    assert isinstance(llm.generate("Movie 1 Categories", max_tokens=3), str)
