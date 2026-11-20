"""OpenAIServerBackend -> http://localhost:1234/v1 (frozen runs: Phase 0/1, B0, B1).

Uses plain `requests` against the OpenAI-compatible REST API so that server quirks
(LM Studio / llama.cpp / Ollama / vLLM) are easy to handle in one place.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from typing import Optional

import requests

from oattt.llm.backend import GenOut, normalize_logprobs
from oattt.llm.qwen3 import add_no_think, strip_think


class ServerError(RuntimeError):
    pass


class OpenAIServerBackend:
    trainable = False

    def __init__(self, cfg: dict):
        s = cfg["llm"]["openai_server"]
        self.base_url = s["base_url"].rstrip("/")
        self.headers = {"Authorization": f"Bearer {s.get('api_key', 'local')}"}
        self.timeout = s.get("timeout_s", 120)
        self.retries = int(s.get("retries", 4))
        self.retry_wait = float(s.get("retry_wait_s", 5))
        self.thinking_off = s.get("thinking_off_method", "chat_template_kwargs")
        self.enable_thinking = cfg["llm"].get("enable_thinking", False)
        self.supports_logprobs = s.get("supports_logprobs", "unknown")
        self.choice_method = s.get("choice_method", "auto")
        self.choice_k = int(s.get("choice_samples", 5))
        self.choice_temp = float(s.get("choice_sample_temperature", 0.7))
        self.model = s.get("model") or self.list_models()[0]

    # ---------------------------------------------------------------- raw API
    def list_models(self) -> list[str]:
        r = requests.get(f"{self.base_url}/models", headers=self.headers, timeout=self.timeout)
        r.raise_for_status()
        return [m["id"] for m in r.json().get("data", [])]

    def _payload(self, messages, max_tokens, temperature, seed, logprobs=False, top_logprobs=0):
        msgs = messages
        body: dict = {"model": self.model, "max_tokens": max_tokens, "temperature": temperature}
        if not self.enable_thinking:
            if self.thinking_off in ("chat_template_kwargs", "both"):
                body["chat_template_kwargs"] = {"enable_thinking": False}
            if self.thinking_off in ("no_think_suffix", "both"):
                msgs = add_no_think(messages)
        body["messages"] = msgs
        if seed is not None:
            body["seed"] = int(seed)
        if logprobs:
            body["logprobs"] = True
            if top_logprobs:
                body["top_logprobs"] = int(top_logprobs)
        return body

    def raw_chat(self, messages, max_tokens=256, temperature=0.0, seed=None,
                 logprobs=False, top_logprobs=0) -> dict:
        body = self._payload(messages, max_tokens, temperature, seed, logprobs, top_logprobs)
        last = ""
        for attempt in range(self.retries + 1):
            try:
                r = requests.post(f"{self.base_url}/chat/completions", json=body,
                                  headers=self.headers, timeout=self.timeout)
                if r.status_code == 200:
                    return r.json()
                last = f"{r.status_code}: {r.text[:500]}"
            except (requests.ConnectionError, requests.Timeout) as e:
                last = f"{type(e).__name__}: {e}"
            if attempt < self.retries:      # LM Studio sometimes drops a request ("fetch failed")
                time.sleep(self.retry_wait * (attempt + 1))
        raise ServerError(f"{last} (after {self.retries + 1} attempts)")

    # ---------------------------------------------------------------- protocol
    def chat(self, messages, max_tokens=256, temperature=0.7, seed: Optional[int] = None) -> GenOut:
        js = self.raw_chat(messages, max_tokens, temperature, seed)
        choice = js["choices"][0]
        raw = choice["message"].get("content") or ""
        # some servers put thinking in a separate field; we ignore it
        return GenOut(text=strip_think(raw), raw_text=raw,
                      meta={"finish_reason": choice.get("finish_reason"), "usage": js.get("usage")})

    def score(self, messages, continuation):
        raise NotImplementedError(
            "The chat server cannot score a given continuation. Use HFPeftBackend for "
            "scoring (plan §2.1, option a), or sample-based choice_logprobs (option b).")

    def choice_logprobs(self, messages, options: list[str]) -> dict[str, float]:
        method = self.choice_method
        if method == "auto":
            method = ("first_token_logprobs"
                      if self.supports_logprobs is True and _first_token_safe(options) else "sample")
        if method == "first_token_logprobs":
            try:
                return self._first_token_choice(messages, options)
            except (ServerError, KeyError, TypeError, ValueError):
                pass   # fall through to sampling
        return self._sample_choice(messages, options)

    def info(self) -> dict:
        return {"backend": "openai_server", "base_url": self.base_url, "model": self.model,
                "thinking_off": self.thinking_off}

    # ---------------------------------------------------------------- choices
    def _first_token_choice(self, messages, options):
        js = self.raw_chat(messages, max_tokens=1, temperature=0.0, seed=0,
                           logprobs=True, top_logprobs=20)
        content = js["choices"][0]["logprobs"]["content"]
        if not content:
            raise ValueError("no logprobs returned")
        tops = content[0].get("top_logprobs") or []
        raw: dict[str, float] = {}
        for opt in options:
            o = opt.strip().lower()
            lp = [t["logprob"] for t in tops if t["token"].strip().lower() == o]
            if not lp:  # partial-token match (e.g. 'Yes' vs 'yes,')
                lp = [t["logprob"] for t in tops if t["token"].strip() and o.startswith(t["token"].strip().lower())]
            raw[opt] = math.log(sum(math.exp(x) for x in lp)) if lp else -30.0
        return normalize_logprobs(raw)

    def _sample_choice(self, messages, options, alpha: float = 0.1):
        counts: Counter = Counter()
        for i in range(self.choice_k):
            out = self.chat(messages, max_tokens=16, temperature=self.choice_temp, seed=1000 + i)
            pick = match_option(out.text, options)
            if pick is not None:
                counts[pick] += 1
        n = sum(counts.values())
        raw = {o: math.log((counts[o] + alpha) / (n + alpha * len(options))) for o in options}
        return normalize_logprobs(raw)


def _first_token_safe(options: list[str]) -> bool:
    """First-token logprobs only identify options that cannot share a first token."""
    if len(options) > 8:
        return False
    low = [o.strip().lower() for o in options]
    if any(o.isdigit() and len(o) > 1 for o in low):   # Qwen splits digits
        return False
    return all(not b.startswith(a) for a in low for b in low if a != b)


def match_option(text: str, options: list[str]) -> Optional[str]:
    t = text.strip().lower()
    for o in options:
        if t == o.strip().lower():
            return o
    for o in sorted(options, key=len, reverse=True):   # longest first: '12' before '1'
        if re.search(rf"(?<![\w]){re.escape(o.strip().lower())}(?![\w])", t):
            return o
    return None
