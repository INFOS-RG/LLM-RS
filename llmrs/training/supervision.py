"""Generate supervised fine-tuning records with a teacher model (training interactions only)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import resolve
from ..llm.factory import build_llm
from ..retrieval.encoders import build_encoder
from ..retrieval.retriever import FactStore, query_text
from ..stages import profiling, reasoning
from ..utils import get_logger, stable_seed, write_jsonl

log = get_logger("llmrs.supervision")


def build_supervision(cfg, corpus, teacher=None, mm: bool = False) -> dict:
    teacher = teacher or build_llm(cfg, "teacher")
    facts = FactStore(corpus, build_encoder(cfg))
    folder = resolve(cfg, "prompts")
    templates = {p.stem: p.read_text(encoding="utf-8") for p in Path(folder).glob("*.txt")}
    eligible = [u for u in corpus.users if len(corpus.train_sequence(u)) >= 3]
    rng = np.random.default_rng(cfg.seed)
    users = rng.permutation(eligible)[:cfg.finetune.supervision_users].tolist()
    item_ids = sorted(corpus.items)
    reasoner, profiler, profiles = [], [], []

    for user in users:
        sequence = corpus.train_sequence(user)[-cfg.history.max_length - 1:]
        history, target = sequence[:-1], sequence[-1]
        profile_prompt = profiling.profile_prompt(templates["profile"], corpus, history, cfg, mm)
        profile = profiling.extract_profile(teacher, templates["profile"], corpus, history, cfg, mm)
        if profile.pop("parse_failed", False):
            continue
        profile_text = json.dumps(profile, ensure_ascii=False)
        profiles.append({"user": user, "profile": profile})
        profiler.append({"stage": "profile", "prompt": profile_prompt, "completion": profile_text})

        local = np.random.default_rng(stable_seed(cfg.seed, user, "neg"))
        unseen = [i for i in (int(x) for x in local.choice(item_ids, min(10, len(item_ids)), replace=False))
                  if i not in corpus.sequences[user]]
        query = query_text(corpus, history, profile, cfg.profiling.recent_items)
        for item_id in [target] + unseen[:1]:
            item = corpus.items[item_id]
            found = facts.retrieve(item_id, query, cfg.retriever.facts_top_k)
            prompt = templates["reasoning"].format(
                profile=profile_text, item=item.text(cfg.profiling.item_chars, mm),
                facts="\n".join(f"- {f}" for f in found))
            score, steps, summary = reasoning.parse_evaluation(
                teacher.generate(prompt, cfg.reasoning.temperature, cfg.reasoning.max_tokens))
            if score is None:
                continue
            completion = json.dumps({"steps": steps, "score": round(score), "summary": summary},
                                    ensure_ascii=False)
            reasoner.append({"stage": "sft", "prompt": prompt, "completion": completion})
            if item_id == target:
                recent = profiling.format_items(corpus, history[-cfg.profiling.recent_items:],
                                                cfg.profiling.item_chars, mm)
                reasoner.append({
                    "stage": "task",
                    "prompt": templates["next_item"].format(profile=profile_text, recent=recent),
                    "completion": reasoning.format_reasoning(steps, summary),
                    "item": f"\nNext item: [{item.id}] {item.title}"})

    out = resolve(cfg, "processed", corpus.name)
    write_jsonl(out / "sft_reasoner.jsonl", reasoner)
    write_jsonl(out / "sft_profiler.jsonl", profiler)
    write_jsonl(out / "profiles.jsonl", profiles)
    counts = {"users": len(profiles), "reasoner": len(reasoner), "profiler": len(profiler)}
    log.info("supervision records: %s", counts)
    return counts
