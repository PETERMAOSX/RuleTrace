"""Minimal multimodal chat client for two backends: Ollama (/api/chat) and any OpenAI-compatible server
(/v1/chat/completions: vLLM, LMDeploy, SGLang, DashScope compatible mode, ...).

Configure with environment variables or explicit arguments:
    RULETRACE_LLM_BACKEND = ollama | openai          (default: ollama)
    RULETRACE_LLM_URL     = http://127.0.0.1:11434   (Ollama) or https://host/v1 (OpenAI-compatible base URL)
    RULETRACE_LLM_MODEL   = qwen3.8 | Qwen/Qwen3-VL-... (any vision-language model)
    RULETRACE_LLM_KEY     = API key for OpenAI-compatible servers (never hard-code it)
"""
from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import dataclass, field

import requests


@dataclass
class LLMConfig:
    backend: str = field(default_factory=lambda: os.environ.get("RULETRACE_LLM_BACKEND", "ollama"))
    url: str = field(default_factory=lambda: os.environ.get("RULETRACE_LLM_URL", "http://127.0.0.1:11434"))
    model: str = field(default_factory=lambda: os.environ.get("RULETRACE_LLM_MODEL", "qwen3.8"))
    key: str | None = field(default_factory=lambda: os.environ.get("RULETRACE_LLM_KEY"))
    temperature: float = 0.0
    seed: int = 0
    num_ctx: int = 32768
    timeout: int = 1800

    @property
    def enabled(self) -> bool:
        return bool(self.url and self.model)


def parse_json(text: str):
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise ValueError(f"model did not return JSON: {text[:200]!r}")
        return json.loads(m.group(0))


def chat_json(prompt: str, images: list[bytes] = (), cfg: LLMConfig | None = None) -> dict:
    """One user turn with optional JPEG/PNG images; the reply is parsed as JSON."""
    cfg = cfg or LLMConfig()
    if cfg.backend == "ollama":
        msg = {"role": "user", "content": prompt, "images": [base64.b64encode(b).decode() for b in images]}
        r = requests.post(f"{cfg.url.rstrip('/')}/api/chat", timeout=cfg.timeout, json=dict(
            model=cfg.model, messages=[msg], stream=False, think=False, format="json",
            options=dict(temperature=cfg.temperature, seed=cfg.seed, num_ctx=cfg.num_ctx)))
        r.raise_for_status()
        return parse_json(r.json()["message"]["content"])
    if cfg.backend == "openai":
        content = [{"type": "text", "text": prompt}] + [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}} for b in images]
        headers = {"Authorization": f"Bearer {cfg.key}"} if cfg.key else {}
        body = dict(model=cfg.model, messages=[{"role": "user", "content": content}], temperature=cfg.temperature, seed=cfg.seed,
                    response_format={"type": "json_object"})
        r = requests.post(f"{cfg.url.rstrip('/')}/chat/completions", timeout=cfg.timeout, headers=headers, json=body)
        if r.status_code == 400:      # some servers reject response_format / seed: retry with the plain request
            body.pop("response_format"); body.pop("seed")
            r = requests.post(f"{cfg.url.rstrip('/')}/chat/completions", timeout=cfg.timeout, headers=headers, json=body)
        r.raise_for_status()
        return parse_json(r.json()["choices"][0]["message"]["content"])
    raise ValueError(f"unknown backend {cfg.backend!r}")
