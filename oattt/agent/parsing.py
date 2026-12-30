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


INDEX_RE = re.compile(r"^\[?\s*(\d+)\s*\]?$")


def match_admissible(action: str, admissible: list[str],
                     allow_index: bool = False) -> tuple[str, bool]:
    """Return (action_to_send, valid). Valid iff it equals an admissible action after
    whitespace/case/punctuation normalization (or `[idx]` when `allow_index=True`).
    No fuzzy matching: invalid stays invalid."""
    a = _norm(action)
    if allow_index:
        m = INDEX_RE.match(a)
        if m:
            idx = int(m.group(1))
            if 0 <= idx < len(admissible):
                return admissible[idx], True
    # Strip optional leading `[idx] ` prefix if model copied `[3] open drawer 1`
    a_stripped = re.sub(r"^\[\d+\]\s*", "", a) if allow_index else a
    for adm in admissible:
        na = _norm(adm)
        if na == a or (allow_index and na == a_stripped):
            return adm, True
    return a, False
