"""Command-line entry point: `llmrs <command> [options]`."""
from __future__ import annotations

import argparse
import copy

import numpy as np

from .config import load_config, resolve, run_name
from .utils import get_logger, set_seed, write_json, write_jsonl

log = get_logger("llmrs")
NEURAL = ("gru4rec", "sasrec", "bert4rec", "news_lstm", "mmoe")
BASELINES = NEURAL + ("popularity", "last_item", "prompt", "external")


def parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-d", "--dataset", default="ml1m", help="file name in configs/datasets")
    common.add_argument("-v", "--variant", default="rag", choices=["rag", "hybrid", "ft"])
    common.add_argument("-a", "--ablation", help="file name in configs/ablations")
    common.add_argument("-c", "--config", action="append", default=[], help="extra YAML file")
    common.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")

    root = argparse.ArgumentParser(prog="llmrs")
    sub = root.add_subparsers(dest="command", required=True)
    add = lambda name, text: sub.add_parser(name, help=text, parents=[common])
    add("preprocess", "raw files -> processed dataset")
    add("extract-features", "frames/audio -> features.npz")
    add("train", "train a component").add_argument(
        "component", choices=["retriever", "supervision", "reasoner", "profiler", "evaluator"])
    p = add("evaluate", "rank held-out items with LLM-RS")
    p.add_argument("--all-seeds", action="store_true")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p = add("baseline", "train and/or evaluate a baseline")
    p.add_argument("-m", "--model", required=True, choices=BASELINES)
    p.add_argument("--rankings", help="JSONL for --model external")
    p.add_argument("--name", help="result name for --model external")
    p.add_argument("--all-seeds", action="store_true")
    add("export-candidates", "write candidate lists for external models")
    add("explain", "generate explanations").add_argument("-n", type=int, default=53)
    p = add("explain-eval", "score an explanations JSONL")
    p.add_argument("-f", "--file", required=True)
    p.add_argument("--name", required=True)
    p = add("user-study", "prepare or analyze rating packets")
    p.add_argument("action", choices=["prepare", "analyze"])
    p.add_argument("--files", nargs="*", default=[], help="dataset:model:path")
    p.add_argument("--dir")
    p.add_argument("--participants", type=int, default=50)
    p.add_argument("--per-participant", type=int, default=4)
    p.add_argument("--shared", type=int, default=10)
    p.add_argument("--proposed", default="llm-rs-hybrid")
    p.add_argument("--baseline", default="p5")
    p = add("compare", "mean/std and paired Wilcoxon test")
    p.add_argument("model_a")
    p.add_argument("model_b")
    p.add_argument("--metric", default="ndcg@10")
    p = add("benchmark", "latency, FLOPs, parameters, token usage")
    p.add_argument("-m", "--model", choices=NEURAL, help="baseline (default: LLM-RS)")
    p.add_argument("-n", type=int, default=50)
    add("report", "build tables and figures")
    return root


def _pipeline(cfg, corpus):
    from .pipeline import LLMRS
    return LLMRS(cfg, corpus)


def _train(args, cfg, corpus):
    if args.component == "retriever":
        from .training.retriever import train_retriever
        return train_retriever(cfg, corpus)
    if args.component == "evaluator":
        from .training.evaluator import train_evaluator
        return train_evaluator(cfg)
    from .multimodal import load_embedder
    mm = load_embedder(cfg) if cfg.multimodal.enabled else None
    if args.component == "supervision":
        from .training.supervision import build_supervision
        return build_supervision(cfg, corpus, mm=mm is not None)

    from .training.lora import train_lora
    from .utils import read_jsonl
    processed = resolve(cfg, "processed", corpus.name)
    name = args.component
    records = read_jsonl(processed / f"sft_{name}.jsonl")
    if name == "reasoner":  # the same model also performs profiling in the FT variant
        records += [{**r, "stage": "sft"} for r in read_jsonl(processed / "sft_profiler.jsonl")]
    base = load_config(args.dataset, "ft" if name == "reasoner" else "hybrid", files=args.config,
                       overrides=args.set).llm.profile.model
    out = resolve(cfg, "checkpoints", name, corpus.name)
    validate = None
    if name == "reasoner":
        validate = _ndcg_validator(cfg, corpus, mm)
    history = train_lora(cfg, records, base, out, validate=validate, mm=mm if name == "reasoner" else None)
    write_json(resolve(cfg, "results", "logs", f"{name}_{corpus.name}.json"), history)
    return {"adapter": str(out), "epochs": len(history)}


def _ndcg_validator(cfg, corpus, mm):
    """NDCG@10 of the full pipeline on a fixed subset of validation users."""
    from .evaluation.metrics import user_metrics
    from .evaluation.protocol import candidate_set
    from .llm.hf_backend import HFLLM
    from .pipeline import LLMRS
    cfg = copy.deepcopy(cfg)
    cfg.llm["cache"] = False
    cfg.reasoning["concurrency"] = 1
    cfg.reasoning["runs"] = 1                      # lightweight validation pass
    cfg.evaluation["protocol"] = "sampled"
    cfg.evaluation["negatives"] = cfg.finetune.val_negatives
    cfg.retriever["candidates"] = cfg.finetune.val_negatives + 1
    users = np.random.default_rng(cfg.seed).permutation(corpus.users)[:cfg.finetune.val_users].tolist()

    def validate(model, tokenizer):
        llm = HFLLM("in-training", model=model, tokenizer=tokenizer, mm=mm,
                    max_input=cfg.finetune.max_length)
        recommender = LLMRS(cfg, corpus, llms=dict.fromkeys(("profile", "reasoning", "synthesis"), llm), mm=mm)
        values = []
        for user in users:
            history, target = corpus.split(user, "val")
            ranking = recommender.rank(user, history, candidate_set(corpus, user, "val", cfg, cfg.seed))
            values.append(user_metrics(ranking, target, [10])["ndcg@10"])
        return float(np.mean(values))

    return validate


def _baseline(args, cfg, corpus):
    from .evaluation.runner import evaluate
    seeds = cfg.seeds if args.all_seeds else [cfg.seed]
    for seed in seeds:
        name = args.model
        if name in NEURAL:
            from .baselines.neural import train_model
            model = train_model(name, cfg, corpus, seed)
        else:
            from .baselines import simple
            if name == "popularity":
                model = simple.Popularity(corpus)
            elif name == "last_item":
                model = simple.LastItem()
            elif name == "prompt":
                from .llm.factory import build_llm
                model = simple.PromptRanker(cfg, corpus, build_llm(cfg, "reasoning"))
            else:
                if not (args.rankings and args.name):
                    raise SystemExit("--model external needs --rankings and --name")
                model, name = simple.ExternalRankings(corpus, args.rankings), args.name
        evaluate(model, corpus, cfg, name, seed)


def _explain(args, cfg, corpus):
    from .evaluation.protocol import candidate_set
    recommender = _pipeline(cfg, corpus)
    users = np.random.default_rng(cfg.seed).permutation(corpus.users)[:args.n].tolist()
    records = []
    for user in users:
        history, _ = corpus.split(user, "test")
        result = recommender.recommend(history, candidate_set(corpus, user, "test", cfg, cfg.seed), k=1)
        for top in result["recommendations"]:
            records.append({"user": user, "history": history[-cfg.history.max_length:],
                            **{k: top[k] for k in ("item", "title", "explanation", "reasoning", "facts")}})
    out = resolve(cfg, "results", "explanations", corpus.name, f"{run_name(cfg)}.jsonl")
    write_jsonl(out, records)
    return {"file": str(out), "records": len(records)}


def main(argv=None):
    args = parser().parse_args(argv)
    cfg = load_config(args.dataset, args.variant, args.ablation, args.config, args.set)
    set_seed(cfg.seed)

    if args.command == "preprocess":
        from .data.preprocess import preprocess
        return preprocess(cfg)
    if args.command == "report":
        from .reporting import report
        return report(cfg)
    if args.command == "compare":
        from .evaluation.significance import compare
        result = compare(cfg, cfg.dataset.name, args.model_a, args.model_b, args.metric)
        print(result)
        return result
    if args.command == "user-study":
        from .evaluation import user_study
        if args.action == "prepare":
            files = {tuple(f.split(":", 2)[:2]): f.split(":", 2)[2] for f in args.files}
            out = args.dir or resolve(cfg, "annotations", "user_study")
            return user_study.prepare(files, out, args.participants, args.per_participant, args.shared, cfg.seed)
        result = user_study.analyze(args.dir or resolve(cfg, "annotations", "user_study"),
                                    args.proposed, args.baseline)
        write_json(resolve(cfg, "results", "metrics", "user_study.json"), result)
        return result

    from .data.corpus import Corpus
    corpus = Corpus.load(cfg)
    if args.command == "extract-features":
        from .multimodal import extract_features
        log.info("features stored: %d", extract_features(cfg, corpus))
    elif args.command == "train":
        log.info("%s", _train(args, cfg, corpus))
    elif args.command == "evaluate":
        from .evaluation.runner import evaluate
        recommender = _pipeline(cfg, corpus)
        for seed in (cfg.seeds if args.all_seeds else [cfg.seed]):
            evaluate(recommender, corpus, cfg, run_name(cfg), seed, args.split)
    elif args.command == "baseline":
        _baseline(args, cfg, corpus)
    elif args.command == "export-candidates":
        from .evaluation.protocol import candidate_set
        from .evaluation.runner import evaluation_users
        raw = lambda ids: [corpus.items[i].raw_id for i in ids]
        for seed in cfg.seeds:
            rows = [{"user": u, "history": raw(corpus.split(u, "test")[0]),
                     "candidates": raw(candidate_set(corpus, u, "test", cfg, seed))}
                    for u in evaluation_users(corpus, cfg)]
            write_jsonl(resolve(cfg, "results", "predictions", corpus.name,
                                f"candidates_seed{seed}.jsonl"), rows)
    elif args.command == "explain":
        log.info("%s", _explain(args, cfg, corpus))
    elif args.command == "explain-eval":
        from .evaluation.explanation import OverlapNLI, TransformerNLI, evaluate_explanations
        from .utils import read_jsonl
        name = cfg.explanation_eval.nli_model
        nli = OverlapNLI() if name == "overlap" else TransformerNLI(name)
        result = evaluate_explanations(corpus, read_jsonl(args.file), nli)
        write_json(resolve(cfg, "results", "metrics", corpus.name, f"explanation_{args.name}.json"), result)
        log.info("%s", result)
    elif args.command == "benchmark":
        from .evaluation.efficiency import benchmark
        cfg.llm["cache"] = False
        if args.model:
            from .baselines.neural import NeuralRecommender, build_model
            from .utils import device
            import torch
            model = build_model(args.model, cfg, corpus).to(device())
            saved = resolve(cfg, "checkpoints", "baselines", corpus.name, f"{args.model}_seed{cfg.seed}.pt")
            model.load_state_dict(torch.load(saved, map_location=device(), weights_only=True))
            recommender, name = NeuralRecommender(model, cfg.history.max_length), args.model
        else:
            cfg.reasoning["concurrency"] = 1
            recommender, name = _pipeline(cfg, corpus), run_name(cfg)
        result = benchmark(recommender, corpus, cfg, corpus.users[:args.n])
        write_json(resolve(cfg, "results", "metrics", corpus.name, f"efficiency_{name}.json"), result)
        log.info("%s", result)


if __name__ == "__main__":
    main()
