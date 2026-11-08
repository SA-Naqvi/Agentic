"""Credit vs oracle: the five pilot measurements (Phase 1) and credit quality (Phase 4)."""
from __future__ import annotations

from typing import Optional


def tstar_accuracy(pairs: list[tuple[int, int]]) -> dict:
    """pairs: (t_hat, t_star) for failed episodes where the oracle found a t*."""
    n = len(pairs)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "exact": sum(a == b for a, b in pairs) / n,
        "within_1": sum(abs(a - b) <= 1 for a, b in pairs) / n,
        "safe_le": sum(a <= b for a, b in pairs) / n,   # t_hat <= t*: safe direction
    }


def valid_prefix_yield(failed: list[tuple[Optional[int], int]]) -> dict:
    """failed: (t_star, T). Fraction of turns before t* in failed episodes (pooled and mean)."""
    rows = [(ts, T) for ts, T in failed if ts is not None and T > 0]
    if not rows:
        return {"n": 0}
    return {"n": len(rows), "n_failed_total": len(failed),
            "pooled": sum(ts for ts, _ in rows) / sum(T for _, T in rows),
            "mean": sum(ts / T for ts, T in rows) / len(rows)}


def redundant_fraction(flags_per_episode: list[list[bool]]) -> dict:
    tot = sum(len(f) for f in flags_per_episode)
    red = sum(sum(f) for f in flags_per_episode)
    return {"n_episodes": len(flags_per_episode), "n_turns": tot,
            "fraction": red / tot if tot else 0.0}


def redundancy_judge_quality(p_yes: list[float], oracle_redundant: list[bool],
                             threshold: float = 0.5) -> dict:
    """Positive class = redundant. Judge says redundant iff P(yes: used later) < threshold."""
    pred = [p < threshold for p in p_yes]
    tp = sum(p and o for p, o in zip(pred, oracle_redundant))
    fp = sum(p and not o for p, o in zip(pred, oracle_redundant))
    fn = sum((not p) and o for p, o in zip(pred, oracle_redundant))
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = (2 * prec * rec / (prec + rec)) if prec and rec else None
    return {"n": len(pred), "precision": prec, "recall": rec, "f1": f1,
            "base_rate": sum(oracle_redundant) / len(oracle_redundant) if oracle_redundant else None}


def decision_gate(m: dict, anchor_min: float = 0.20, safe_min: float = 0.6,
                  motivation_min: float = 0.15) -> list[str]:
    """Pre-registered decision rules (plan §5, Phase 1). Thresholds fixed before results."""
    out = []
    hr = m.get("anchor_hit_rate")
    if hr is not None and hr < anchor_min:
        out.append(f"anchor hit rate {hr:.2f} < {anchor_min}: RQ1 weak -> keep as analysis, lead with RQ2")
    safe = m.get("tstar_accuracy", {}).get("safe_le")
    if safe is not None and safe < safe_min:
        out.append(f"t_hat<=t* rate {safe:.2f} < {safe_min}: prefix rescue only, no correction")
    vp = m.get("valid_prefix_yield", {}).get("pooled")
    rf = m.get("redundant_fraction", {}).get("fraction")
    if vp is not None and rf is not None and vp < motivation_min and rf < motivation_min:
        out.append("valid-prefix yield and redundant fraction both small: motivation weak, rethink")
    return out or ["all gates passed"]
