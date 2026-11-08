import pytest

from oattt.metrics.credit_quality import (decision_gate, redundancy_judge_quality, tstar_accuracy,
                                          valid_prefix_yield)
from oattt.metrics.stream_metrics import running_mean, stream_summary


def test_tstar_accuracy():
    r = tstar_accuracy([(2, 2), (1, 3), (5, 4)])
    assert r["exact"] == pytest.approx(1 / 3) and r["within_1"] == pytest.approx(2 / 3)
    assert r["safe_le"] == pytest.approx(2 / 3)


def test_prefix_yield():
    r = valid_prefix_yield([(2, 10), (None, 5), (5, 10)])
    assert r["pooled"] == pytest.approx(7 / 20) and r["n"] == 2


def test_judge():
    r = redundancy_judge_quality([0.9, 0.2, 0.1, 0.8], [False, True, False, True])
    assert r["precision"] == 0.5 and r["recall"] == 0.5


def test_stream_summary():
    recs = [{"success": s, "steps": n, "n_invalid": 0} for s, n in [(1, 10), (0, 50), (1, 20)]]
    s = stream_summary(recs, 2)
    assert s["success_auc"] == pytest.approx(2 / 3) and s["steps_per_success"] == 15
    assert s["final_window_success"] == 0.5
    assert running_mean([1, 0, 1, 1], 2) == [1, 0.5, 0.5, 1]


def test_gate():
    m = {"anchor_hit_rate": 0.1, "tstar_accuracy": {"safe_le": 0.9},
         "valid_prefix_yield": {"pooled": 0.4}, "redundant_fraction": {"fraction": 0.3}}
    out = decision_gate(m)
    assert len(out) == 1 and "RQ1" in out[0]
