"""Client for OpenAI-compatible chat servers: the frozen task model, the teacher, and evaluation.

The policy being trained is sampled through Slime's SGLang router instead (rl/rollout.py).
"""

from __future__ import annotations

import os

import requests


class Chat:
    """Chat completions. Used for the frozen task model, the SFT teacher and stream evaluation."""

    def __init__(self, base_url: str, model: str, *, temperature: float = 0.0,
                 max_tokens: int = 4096, thinking: bool | None = False, timeout: float = 1800):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.thinking, self.timeout = thinking, timeout
        key = os.environ.get("OPENAI_API_KEY", "EMPTY")
        self.headers = {"Authorization": f"Bearer {key}"}

    def __call__(self, messages: list[dict]) -> dict:
        body = {"model": self.model, "messages": messages,
                "temperature": self.temperature, "max_tokens": self.max_tokens}
        if self.thinking is not None:  # vLLM / Qwen switch; pass thinking=None for other APIs
            body["chat_template_kwargs"] = {"enable_thinking": self.thinking}
        r = requests.post(self.url, json=body, headers=self.headers, timeout=self.timeout)
        r.raise_for_status()
        choice = r.json()["choices"][0]
        msg = choice["message"]
        return {
            "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "finish_reason": choice.get("finish_reason"),
        }
