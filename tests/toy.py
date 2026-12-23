"""Synthetic raw files in each dataset's on-disk format, and tiny offline models."""
from __future__ import annotations

import gzip
import json
import random

from llmrs.config import load_config

GENRES = ["Action", "Comedy", "Drama", "Horror"]


def sequences(users=30, items=60, length=12, seed=0):
    rng = random.Random(seed)
    for user in range(1, users + 1):
        favourite = rng.randrange(4)
        pool = [i for i in range(1, items + 1) if i % 4 == favourite]
        yield user, rng.sample(pool, length - 3) + rng.sample(range(1, items + 1), 3)


def write_ml1m(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "movies.dat").write_text("".join(
        f"{i}::Movie {i} (1999)::{GENRES[i % 4]}\n" for i in range(1, 61)), encoding="latin-1")
    (folder / "ratings.dat").write_text("".join(
        f"{u}::{i}::5::{t}\n" for u, seq in sequences() for t, i in enumerate(seq)))


def write_amazon(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with gzip.open(folder / "reviews_Books_5.json.gz", "wt") as handle:
        for u, seq in sequences():
            for t, i in enumerate(seq):
                handle.write(json.dumps({"reviewerID": f"u{u}", "asin": f"b{i}", "unixReviewTime": t}) + "\n")
    with gzip.open(folder / "meta_Books.json.gz", "wt") as handle:
        for i in range(1, 61):  # Python-literal lines, as in the 2014 release
            handle.write(repr({"asin": f"b{i}", "title": f"Book {i}", "categories": [["Books", GENRES[i % 4]]]}) + "\n")


def write_mind(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "news.tsv").write_text("".join(
        f"N{i}\t{GENRES[i % 4]}\tsub\tHeadline {i}\tAbstract {i}\turl\t[]\t[]\n" for i in range(1, 61)))
    (folder / "behaviors.tsv").write_text("".join(
        f"{u}\tU{u}\t11/15/2019 8:00:00 AM\t{' '.join(f'N{i}' for i in seq[:-2])}\t"
        f"N{seq[-2]}-1 N{seq[-1]}-1\n" for u, seq in sequences()))


def write_kuaisar(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "rec_inter.csv").write_text("user_id,item_id,timestamp,click\n" + "".join(
        f"{u},{i},{t},1\n" for u, seq in sequences() for t, i in enumerate(seq)))
    header = ["item_id", "item_type", "upload_type"] + [
        f"{n}_level_category_name_en" for n in ("first", "second", "third", "fourth")]
    (folder / "item_features.csv").write_text(",".join(header) + "\n" + "".join(
        f"{i},NORMAL,LongImport,{GENRES[i % 4]},empty,empty,empty\n" for i in range(1, 61)))


WRITERS = {"ml1m": write_ml1m, "amazon_books": write_amazon, "mind": write_mind, "kuaisar": write_kuaisar}


def toy_config(root, dataset="ml1m", ablation=None, *extra):
    """Configuration pointing every output into `root`, with offline backends."""
    overrides = [f"paths.{k}={root / k}" for k in
                 ("raw", "processed", "embeddings", "annotations", "checkpoints", "results")]
    overrides += [f"llm.{s}.backend=mock" for s in ("profile", "reasoning", "synthesis", "teacher")]
    overrides += ["retriever.backend=hashing", "ranking.quality_model=overlap", "retriever.candidates=20",
                  "evaluation.negatives=19", "dataset.sample_users=null", "multimodal.enabled=false",
                  "baselines.epochs=2", "baselines.batch_size=8", "explanation_eval.nli_model=overlap"]
    cfg = load_config(dataset, "rag", ablation, overrides=[*overrides, *extra])
    raw = root / "raw" / cfg.dataset.name
    if not raw.exists():
        WRITERS[dataset](raw)
    return cfg


def tiny_tokenizer(texts):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[EOS]", "[MASK]"]
    core = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    core.train_from_iterator(texts, trainers.WordLevelTrainer(special_tokens=specials, vocab_size=1000))
    return PreTrainedTokenizerFast(tokenizer_object=core, pad_token="[PAD]", unk_token="[UNK]",
                                   eos_token="[EOS]", cls_token="[CLS]", sep_token="[SEP]")


def save_tiny_bert(folder, tokenizer):
    from transformers import BertConfig, BertModel
    BertModel(BertConfig(vocab_size=1000, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=64)).save_pretrained(folder)
    tokenizer.save_pretrained(folder)


def tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    return LlamaForCausalLM(LlamaConfig(vocab_size=1000, hidden_size=32, intermediate_size=64,
                                        num_hidden_layers=1, num_attention_heads=2,
                                        num_key_value_heads=2, max_position_embeddings=4096,
                                        eos_token_id=4, pad_token_id=0))
