"""LLMBackend protocol (§2.1). Switching backends is a config change."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, runtime_checkable


@dataclass
class GenOut:
    text: str                                  # completion, <think> stripped
    token_ids: Optional[list[int]] = None      # completion token ids (HF backend only)
    logprobs: Optional[list[float]] = None     # per-token logprobs if available
    raw_text: str = ""                         # completion before stripping
    meta: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class LLMBackend(Protocol):
    trainable: bool

    def chat(self, messages: list[dict], max_tokens: int, temperature: float,
             seed: Optional[int] = None) -> GenOut: ...

    def score(self, messages: list[dict], continuation: str) -> list[float]: ...

    def choice_logprobs(self, messages: list[dict], options: list[str]) -> dict[str, float]:
        """Log-probabilities over `options`, renormalized so that sum(exp) == 1."""
        ...

    def info(self) -> dict: ...


def normalize_logprobs(raw: dict[str, float]) -> dict[str, float]:
    m = max(raw.values())
    z = m + math.log(sum(math.exp(v - m) for v in raw.values()))
    return {k: v - z for k, v in raw.items()}


def make_backend(cfg: dict) -> LLMBackend:
    name = cfg["llm"]["backend"]
    if name == "openai_server":
        from oattt.llm.openai_server import OpenAIServerBackend
        return OpenAIServerBackend(cfg)
    if name == "hf_peft":
        from oattt.llm.hf_peft import HFPeftBackend
        return HFPeftBackend(cfg)
    raise ValueError(f"unknown backend {name}")
