import pytest
from conftest import make_traj

from oattt.credit.base import CreditContext
from oattt.credit.stream_anchor import StreamAnchor, anchor_hit_rate, discounted_returns


def test_returns():
    assert discounted_returns(3, 1.0, 0.5) == [0.25, 0.5, 1.0]
    assert discounted_returns(2, 0.0, 0.9) == [0.0, 0.0]


def test_fallback_then_hits():
    mod = StreamAnchor({}, {"m": 3, "tau": 1.0, "gamma": 1.0, "require_cross_task": True})
    ctx = CreditContext(cfg={})
    t1 = make_traj(["a"], success=1, keys=["K"], task_id="A")
    w1 = mod.assign(t1, ctx)
    assert w1.weights[0] == 1.0 and w1.info["hit_rate"] == 0     # fallback = v
    mod.assign(make_traj(["a"], success=0, keys=["K"], task_id="B"), ctx)
    w3 = mod.assign(make_traj(["a"], success=0, keys=["K"], task_id="C"), ctx)
    # group K: returns [1,0,0]; mean 1/3; C's R=0 -> negative advantage -> w < 0.5
    assert w3.info["hit_rate"] == 1.0
    assert 0 < w3.weights[0] < 0.5
    w4 = mod.assign(make_traj(["a"], success=1, keys=["K"], task_id="D"), ctx)
    assert w4.weights[0] > 0.5


def test_cross_task_required():
    mod = StreamAnchor({}, {"m": 2, "require_cross_task": True})
    ctx = CreditContext(cfg={})
    w = mod.assign(make_traj(["a", "b", "c"], success=1, keys=["K", "K", "K"], task_id="A"), ctx)
    assert w.info["hits"] == 0                       # recurrences within one task don't count


def test_hit_rate_metric():
    assert anchor_hit_rate([["a", "b"], ["a", "c"], ["a"]], m=3) == pytest.approx(3 / 5)
    assert anchor_hit_rate([], 3) == 0.0
