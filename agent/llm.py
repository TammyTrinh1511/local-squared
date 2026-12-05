"""Minimal client for an OpenAI-compatible chat endpoint.

Ollama, llama.cpp's server and vLLM all expose /v1/chat/completions, so the
model is a command-line choice. The client refuses non-local hosts unless
told otherwise: "local-first" is checked, not assumed.
"""
from __future__ import annotations

import json
import urllib.request
from urllib.parse import urlparse

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


class ChatClient:
    def __init__(self, base_url: str, model: str, temperature: float = 0.8,
                 max_tokens: int = 2500, timeout: float = 900.0,
                 allow_remote: bool = False):
        host = urlparse(base_url).hostname
        if host not in LOCAL_HOSTS and not allow_remote:
            raise ValueError(f"{host!r} is not a local endpoint; pass --allow-remote "
                             "if you really want to send prompts off this machine")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def complete(self, messages: list[dict]) -> dict:
        body = json.dumps({"model": self.model, "messages": messages,
                           "temperature": self.temperature,
                           "max_tokens": self.max_tokens}).encode()
        req = urllib.request.Request(self.url, data=body, headers={
            "Content-Type": "application/json", "Authorization": "Bearer local"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.load(resp)
        usage = data.get("usage") or {}
        return {"text": data["choices"][0]["message"].get("content") or "",
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens")}
