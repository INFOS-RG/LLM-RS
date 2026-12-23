"""Local Hugging Face causal language model, optionally with a LoRA adapter."""
from __future__ import annotations

import threading
from pathlib import Path

from ..utils import device as default_device
from .base import LLM, MM_MARKER


class HFLLM(LLM):
    def __init__(self, model_name: str, adapter=None, cache_dir=None, model=None,
                 tokenizer=None, mm=None, max_input: int = 2048):
        super().__init__(f"{model_name}|{adapter or ''}", cache_dir)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if model is None:
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(default_device())
            if adapter:
                if not Path(adapter).exists():
                    raise FileNotFoundError(f"LoRA adapter not found: {adapter} (train it first)")
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, str(adapter))
        self.model = model.eval()
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.truncation_side = "left"
        self.mm = mm
        self.supports_mm = mm is not None
        self.max_input = max_input
        self._gpu = threading.RLock()  # one generation at a time on the device

    def _complete(self, prompt, temperature, max_tokens):
        import torch
        where = next(self.model.parameters()).device
        options = {"max_new_tokens": max_tokens, "do_sample": temperature > 0,
                   "pad_token_id": self.tokenizer.pad_token_id}
        if temperature > 0:
            options["temperature"] = temperature
        with self._gpu, torch.no_grad():
            if self.mm is not None and MM_MARKER.search(prompt):
                embeds = self.mm.embed(prompt, self.tokenizer, self.model.get_input_embeddings())
                embeds = embeds[None, -self.max_input:]
                mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=where)
                new = self.model.generate(inputs_embeds=embeds, attention_mask=mask, **options)[0]
            else:
                batch = self.tokenizer(prompt, return_tensors="pt", truncation=True, return_token_type_ids=False,
                                       max_length=self.max_input).to(where)
                output = self.model.generate(**batch, **options)[0]
                new = output[batch["input_ids"].shape[1]:]
        return self.tokenizer.decode(new, skip_special_tokens=True).strip()
