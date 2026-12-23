"""LoRA fine-tuning with gradient accumulation, warmup-cosine schedule and early stopping.

Records: {"stage", "prompt", "completion", "item" (optional)}. The loss is the supervised
reasoning loss over `completion` plus item_loss_weight times the next-item loss over `item`.
"""
from __future__ import annotations

import math

import numpy as np

from ..llm.base import MM_MARKER
from ..utils import device, get_logger, set_seed

log = get_logger("llmrs.lora")


def encode_record(tokenizer, record, max_length: int, item_weight: float):
    completion = tokenizer(record["completion"], add_special_tokens=False).input_ids
    weights = [1.0] * len(completion)
    if record.get("item"):
        item = tokenizer(record["item"], add_special_tokens=False).input_ids
        completion, weights = completion + item, weights + [item_weight] * len(item)
    completion, weights = completion + [tokenizer.eos_token_id], weights + [1.0]
    completion, weights = completion[-max_length // 2:], weights[-max_length // 2:]
    prompt = tokenizer(record["prompt"]).input_ids
    return prompt[-(max_length - len(completion)):], completion, weights


def _batch_loss(model, tokenizer, records, cfg, mm):
    import torch
    import torch.nn.functional as F
    where = next(model.parameters()).device
    inputs, labels, weights = [], [], []
    for record in records:
        if mm is None:
            record = {**record, "prompt": MM_MARKER.sub("", record["prompt"])}
        prompt, completion, weight = encode_record(tokenizer, record, cfg.finetune.max_length,
                                                   cfg.finetune.item_loss_weight)
        if mm is not None:
            layer = model.get_input_embeddings()
            left = mm.embed(record["prompt"], tokenizer, layer)[-(cfg.finetune.max_length - len(completion)):]
            inputs.append(torch.cat([left, layer(torch.tensor(completion, device=where))]))
            prompt_length = len(left)
        else:
            inputs.append(torch.tensor(prompt + completion, device=where))
            prompt_length = len(prompt)
        labels.append([-100] * prompt_length + completion)
        weights.append([0.0] * prompt_length + weight)

    length = max(len(x) for x in labels)
    ids = torch.tensor([row + [-100] * (length - len(row)) for row in labels], device=where)
    w = torch.tensor([row + [0.0] * (length - len(row)) for row in weights], device=where)
    mask = torch.tensor([[1] * len(row) + [0] * (length - len(row)) for row in labels], device=where)
    padded = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True,
                                             padding_value=0 if mm is not None else tokenizer.pad_token_id)
    key = "inputs_embeds" if mm is not None else "input_ids"
    logits = model(**{key: padded, "attention_mask": mask}).logits[:, :-1].float()
    target, w = ids[:, 1:], w[:, 1:]
    loss = F.cross_entropy(logits.transpose(1, 2), target, ignore_index=-100, reduction="none")
    return (loss * w).sum() / w.sum().clamp(min=1)


def train_lora(cfg, records, base_model: str, out_dir, validate=None, model=None,
               tokenizer=None, mm=None) -> list[dict]:
    """Train the stages present in `records` in order (sft, task, or profile).

    `validate(model, tokenizer)` returns a score to maximise; without it, early stopping
    uses the loss on a 5% hold-out.
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    set_seed(cfg.seed)
    f = cfg.finetune
    tokenizer = tokenizer or AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = model or AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32).to(device())
    model = get_peft_model(model, LoraConfig(r=f.lora_r, lora_alpha=f.lora_alpha,
                                             target_modules=list(f.target_modules),
                                             task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    parameters = [p for p in model.parameters() if p.requires_grad]
    if mm is not None:
        weight = model.get_input_embeddings().weight
        mm.ensure(weight.shape[1], weight.device).train()
        parameters += list(mm.adapter.parameters())
    use_amp = torch.cuda.is_available()
    rng = np.random.default_rng(cfg.seed)
    history, best = [], -math.inf

    for stage in ("profile", "sft", "task"):
        data = [r for r in records if r["stage"] == stage]
        if not data:
            continue
        data = [data[i] for i in rng.permutation(len(data))]
        hold = 0 if validate else max(1, len(data) // 20)
        held, data = data[:hold], data[hold:] or data
        steps = math.ceil(math.ceil(len(data) / f.micro_batch) / f.accumulation) * f.epochs
        optimiser = torch.optim.AdamW(parameters, lr=f.lr)
        schedule = get_cosine_schedule_with_warmup(optimiser, int(f.warmup_ratio * steps), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        best, stale = -math.inf, 0
        for epoch in range(f.epochs):
            model.train()
            model.config.use_cache = False
            batches = [data[k:k + f.micro_batch] for k in range(0, len(data), f.micro_batch)]
            total = 0.0
            for step, batch in enumerate(batches, 1):
                group = min(f.accumulation, len(batches) - (step - 1) // f.accumulation * f.accumulation)
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    loss = _batch_loss(model, tokenizer, batch, cfg, mm)
                scaler.scale(loss / group).backward()
                total += loss.item()
                if step % f.accumulation == 0 or step == len(batches):
                    scaler.step(optimiser)
                    scaler.update()
                    schedule.step()
                    optimiser.zero_grad()
            model.eval()
            model.config.use_cache = True
            with torch.no_grad():
                score = (validate(model, tokenizer) if validate
                         else -float(np.mean([_batch_loss(model, tokenizer, [r], cfg, mm).item()
                                              for r in held])))
            history.append({"stage": stage, "epoch": epoch + 1, "loss": total / len(batches),
                            "validation": score})
            log.info("%s", history[-1])
            if score > best:
                best, stale = score, 0
                model.save_pretrained(out_dir)
                tokenizer.save_pretrained(out_dir)
                if mm is not None:
                    mm.save()
            else:
                stale += 1
                if stale >= f.patience:
                    break
        _restore(model, out_dir, mm)
    return history


def _restore(model, out_dir, mm=None) -> None:
    """Reload the best adapter weights before the next stage."""
    from peft import set_peft_model_state_dict
    from peft.utils import load_peft_weights
    set_peft_model_state_dict(model, load_peft_weights(str(out_dir), device="cpu"))
    if mm is not None and mm.checkpoint.exists():
        import torch
        saved = torch.load(mm.checkpoint, map_location="cpu", weights_only=True)
        mm.adapter.load_state_dict(saved["state"])
