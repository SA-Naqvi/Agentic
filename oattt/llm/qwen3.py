"""Qwen3 specifics: thinking-off rendering, <think> stripping, soft switch."""
from __future__ import annotations

import copy
import re

THINK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)
OPEN_THINK_RE = re.compile(r"^\s*<think>.*", flags=re.DOTALL)   # unterminated (truncated) think block
NO_THINK = "/no_think"
IM_END = "<|im_end|>"


def strip_think(text: str) -> str:
    out = THINK_RE.sub("", text)
    if OPEN_THINK_RE.match(out):          # thinking leaked and got cut by max_tokens
        return ""
    return out.strip()


def add_no_think(messages: list[dict]) -> list[dict]:
    """Append Qwen3's soft switch to the last user message (fallback when the server
    ignores chat_template_kwargs)."""
    msgs = copy.deepcopy(messages)
    for m in reversed(msgs):
        if m["role"] == "user":
            if NO_THINK not in m["content"]:
                m["content"] = m["content"].rstrip() + " " + NO_THINK
            break
    return msgs


def render_prompt(tokenizer, messages: list[dict], enable_thinking: bool = False) -> str:
    """Generation prompt string. With enable_thinking=False Qwen3's template appends an
    empty '<think>\\n\\n</think>\\n\\n' block, so the completion starts with the answer."""
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )


def template_fingerprint(tokenizer) -> str:
    import hashlib
    tpl = getattr(tokenizer, "chat_template", "") or ""
    return hashlib.sha256(tpl.encode()).hexdigest()[:12]
