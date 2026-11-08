"""Stream metrics: success curve, AUC, final-window success, steps per success."""
from __future__ import annotations


def running_mean(xs: list[float], window: int = 50) -> list[float]:
    out, s = [], 0.0
    for i, x in enumerate(xs):
        s += x
        if i >= window:
            s -= xs[i - window]
        out.append(s / min(i + 1, window))
    return out


def stream_summary(records: list[dict], final_window: int = 50) -> dict:
    succ = [r["success"] for r in records]
    steps = [r["steps"] for r in records]
    n = len(succ)
    n_succ = sum(succ)
    return {
        "n_tasks": n,
        "success_auc": n_succ / n if n else 0.0,          # mean of the online success curve
        "final_window_success": sum(succ[-final_window:]) / min(n, final_window) if n else 0.0,
        "steps_per_success": (sum(s for s, v in zip(steps, succ) if v) / n_succ) if n_succ else None,
        "invalid_rate": (sum(r.get("n_invalid", 0) for r in records) / max(1, sum(steps))),
    }


def forgetting(probes: list[dict]) -> dict:
    """Drop from the best probe-set success to the last one."""
    if not probes:
        return {}
    means = [p["mean"] for p in probes]
    return {"probe_first": means[0], "probe_last": means[-1], "probe_best": max(means),
            "forgetting": max(means) - means[-1]}
