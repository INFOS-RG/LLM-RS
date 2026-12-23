"""Chat-completions backend. Reads OPENAI_API_KEY and, optionally, OPENAI_BASE_URL."""
from __future__ import annotations

from ..utils import get_logger
from .base import LLM

log = get_logger("llmrs.openai")


class OpenAILLM(LLM):
    def __init__(self, model: str, cache_dir=None, max_retries: int = 6):
        if not model:
            raise ValueError("No API model configured: set OPENAI_MODEL or llm.<stage>.model")
        super().__init__(model, cache_dir)
        from openai import OpenAI
        self.client = OpenAI(max_retries=max_retries)
        self.send_temperature = True

    def _complete(self, prompt, temperature, max_tokens):
        import openai
        request = {"model": self.name, "messages": [{"role": "user", "content": prompt}],
                   "max_completion_tokens": max_tokens}
        if self.send_temperature:
            request["temperature"] = temperature
        try:
            response = self.client.chat.completions.create(**request)
        except openai.BadRequestError as err:
            if "temperature" not in str(err) or not self.send_temperature:
                raise
            log.warning("%s rejects `temperature`; continuing with the model default", self.name)
            self.send_temperature = False
            return self._complete(prompt, temperature, max_tokens)
        if response.usage:
            with self._lock:
                self.usage.update(prompt_tokens=response.usage.prompt_tokens,
                                  completion_tokens=response.usage.completion_tokens)
        return response.choices[0].message.content or ""
