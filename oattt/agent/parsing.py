"""Action parsing and validity check."""
from __future__ import annotations

import re

ACTION_RE = re.compile(r"^\s*action\s*:\s*(.+?)\s*$", re.I | re.M)


def _norm(s: str) -> str:
    s = s.strip().strip("`'\"").strip()
    s = re.sub(r"\s+", " ", s)
    return s.rstrip(".").strip().lower()


def parse_action(text: str) -> str:
    """Last 'Action: ...' line; if absent, the last non-empty line."""
    ms = ACTION_RE.findall(text or "")
    if ms:
        return _norm(ms[-1])
    lines = [l for l in (text or "").splitlines() if l.strip()]
    return _norm(lines[-1]) if lines else ""


def match_admissible(action: str, admissible: list[str]) -> tuple[str, bool]:
    """Return (action_to_send, valid). Valid iff it equals an admissible action after
    whitespace/case/punctuation normalization. No fuzzy matching: invalid stays invalid."""
    a = _norm(action)
    for adm in admissible:
        if _norm(adm) == a:
            return adm, True
    return a, False
