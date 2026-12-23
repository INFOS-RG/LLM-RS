"""The three-stage recommender: profile -> reason -> rank and explain."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .config import resolve
from .llm.factory import build_llm
from .quality import build_quality
from .retrieval.encoders import build_encoder
from .retrieval.retriever import FactStore, Retriever, query_text
from .stages import profiling, ranking, reasoning
from .utils import get_logger, read_json, stable_seed, write_json

log = get_logger("llmrs.pipeline")


class LLMRS:
    def __init__(self, cfg, corpus, llms: dict | None = None, encoder=None, quality=None, mm=None):
        self.cfg, self.corpus = cfg, corpus
        if mm is None and cfg.multimodal.enabled and cfg.variant == "ft":
            from .multimodal import load_embedder
            mm = load_embedder(cfg)
        self.mm = mm is not None
        if llms is None:
            shared: dict = {}
            llms = {s: build_llm(cfg, s, mm, shared) for s in ("profile", "reasoning", "synthesis")}
        self.llms = llms
        encoder = encoder or build_encoder(cfg)
        self.retriever = Retriever(corpus, encoder, resolve(cfg, "embeddings", corpus.name),
                                   cfg.profiling.recent_items)
        self.facts = FactStore(corpus, encoder)
        needs_quality = cfg.ablation.use_rerank and not cfg.ablation.profile_only
        self.quality = quality or (build_quality(cfg) if needs_quality else None)
        folder = resolve(cfg, "prompts")
        self.templates = {p.stem: p.read_text(encoding="utf-8") for p in Path(folder).glob("*.txt")}
        self.classifier = None
        self.stats = {"evaluations": 0, "parse_failures": 0}

    # Stage 1 -------------------------------------------------------------
    def profile(self, history: list[int]) -> dict:
        if not self.cfg.ablation.use_profile:
            return profiling.raw_history_profile(self.corpus, history, self.cfg)
        llm = self.llms["profile"]
        path = None
        if self.cfg.llm.cache:
            key = stable_seed(llm.name, [self.corpus.items[i].raw_id for i in history[-self.cfg.history.max_length:]],
                              self.cfg.profiling.recent_items, self.cfg.profiling.salient_items,
                              self.templates["profile"])
            path = resolve(self.cfg, "results", "profiles", self.corpus.name, f"{key}.json")
            if path.exists():
                return read_json(path)
        result = profiling.extract_profile(llm, self.templates["profile"], self.corpus, history,
                                           self.cfg, self.mm)
        if path is not None:
            write_json(path, result)
        return result

    # Profile-only ablation ------------------------------------------------
    def _features(self, history, profile, ids) -> np.ndarray:
        sim = self.retriever.similarity(history, profile, ids)
        cats = set(map(str, profile.get("dominant_categories", [])))
        attrs = profile.get("preferred_attributes") or {}
        wanted = set(map(str, attrs.values() if isinstance(attrs, dict) else attrs))
        negatives = set(map(str, profile.get("observed_negatives", [])))
        rows = []
        for s, i in zip(sim, ids):
            item = self.corpus.items[i]
            rows.append([s, ranking.jaccard(item.categories, cats),
                         ranking.jaccard(map(str, item.attributes.values()), wanted),
                         len(set(item.categories) & negatives),
                         np.log1p(self.corpus.popularity[i])])
        return np.asarray(rows)

    def fit_classifier(self, users: list[str], negatives: int = 20) -> None:
        """Logistic regression on validation targets versus sampled negatives."""
        from sklearn.linear_model import LogisticRegression
        features, labels = [], []
        all_ids = sorted(self.corpus.items)
        for user in users:
            history, target = self.corpus.split(user, "val")
            rng = np.random.default_rng(stable_seed(self.cfg.seed, user, "clf"))
            sampled = [int(i) for i in rng.choice(all_ids, min(negatives, len(all_ids)), replace=False)
                       if i != target and i not in history]
            ids = [target] + sampled
            features.append(self._features(history, self.profile(history), ids))
            labels += [1] + [0] * len(sampled)
        self.classifier = LogisticRegression(max_iter=1000).fit(np.concatenate(features), labels)

    # Full pipeline ----------------------------------------------------------
    def recommend(self, history: list[int], pool=None, k: int | None = None,
                  explain: bool = True) -> dict:
        cfg, timing = self.cfg, {}
        k = cfg.ranking.top_k if k is None else max(0, int(k))
        history = history[-cfg.history.max_length:]

        start = time.perf_counter()
        profile = self.profile(history)
        timing["profiling"] = time.perf_counter() - start

        start = time.perf_counter()
        candidates = self.retriever.retrieve(history, profile, cfg.retriever.candidates, pool)
        timing["retrieval"] = time.perf_counter() - start

        if cfg.ablation.profile_only:
            if self.classifier is None:
                self.fit_classifier(self.corpus.users[:200])
            probs = self.classifier.predict_proba(self._features(history, profile, candidates))[:, 1]
            order = [candidates[j] for j in np.argsort(-probs, kind="stable")]
            return {"profile": profile, "ranking": order, "recommendations": [], "timing": timing}

        start = time.perf_counter()
        query = query_text(self.corpus, history, profile, cfg.profiling.recent_items)

        def facts_of(i):
            if not cfg.ablation.use_facts:
                return []
            return self.facts.retrieve(i, query, cfg.retriever.facts_top_k)

        template = self.templates["reasoning" if cfg.ablation.use_cot else "direct_score"]
        evaluations = reasoning.evaluate_candidates(
            self.llms["reasoning"], template, json.dumps(profile, ensure_ascii=False),
            candidates, self.corpus, facts_of, cfg, self.mm)
        timing["reasoning"] = time.perf_counter() - start
        self.stats["evaluations"] += len(evaluations) * cfg.reasoning.runs
        self.stats["parse_failures"] += sum(e["parse_failures"] for e in evaluations)
        if evaluations and not any(e["scores"] for e in evaluations):
            log.warning("no parseable score for any candidate: check the model and reasoning.max_tokens")

        start = time.perf_counter()
        by_item = {e["item"]: e for e in evaluations}
        scores = [e["score"] for e in evaluations]
        if cfg.ablation.use_rerank:
            qualities = self.quality.score(
                [e["reasoning"] for e in evaluations],
                [e["facts"] or self.corpus.items[e["item"]].facts() for e in evaluations])
            ranked = ranking.rank_candidates(
                candidates, scores, qualities, {i: self.corpus.items[i].categories for i in candidates},
                cfg.ranking.alpha, cfg.ranking.beta, cfg.ranking.gamma)
        else:
            ranked = sorted(({"item": i, "final_score": n} for i, n in
                             zip(candidates, ranking.minmax(scores))), key=lambda r: -r["final_score"])
        timing["ranking"] = time.perf_counter() - start

        recommendations = []
        start = time.perf_counter()
        if explain:
            for row in ranked[:k]:
                evaluation = by_item[row["item"]]
                item = self.corpus.items[row["item"]]
                prompt = self.templates["synthesis"].format(
                    item=item.title, facts="\n".join(f"- {f}" for f in evaluation["facts"]) or "- none",
                    reasoning=evaluation["reasoning"] or "- none")
                text = self.llms["synthesis"].generate(prompt, cfg.synthesis.temperature,
                                                       cfg.synthesis.max_tokens)
                recommendations.append({**row, "title": item.title, "explanation": text,
                                        "reasoning": evaluation["reasoning"],
                                        "facts": evaluation["facts"]})
        timing["synthesis"] = time.perf_counter() - start
        return {"profile": profile, "ranking": [r["item"] for r in ranked],
                "recommendations": recommendations, "evaluations": evaluations, "timing": timing}

    def rank(self, user: str, history: list[int], candidates: list[int]) -> list[int]:
        """Recommender interface used by the evaluation runner."""
        return self.recommend(history, pool=candidates, explain=False)["ranking"]
