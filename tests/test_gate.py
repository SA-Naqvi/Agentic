import pytest

from oattt.credit.gate import confidence, consistent_margin, conservative_cut, prefix_weights


def test_conservative_cut_is_not_argmax():
    p = [0.1, 0.25, 0.05, 0.6]           # argmax 3, cumsum hits 0.3 at t=1
    assert conservative_cut(p, 0.3) == 1
    assert conservative_cut(p, 0.05) == 0
    assert conservative_cut(p, 1.0) == 3


def test_cut_normalizes():
    assert conservative_cut([2, 2, 4], 0.5) == 1


def test_prefix_weights():
    assert prefix_weights(4, 2) == {0: 1.0, 1: 1.0, 2: 0.0, 3: 0.0}
    assert prefix_weights(3, 0) == {0: 0.0, 1: 0.0, 2: 0.0}


def test_confidence():
    assert confidence([1, 3]) == pytest.approx(0.75)


def test_consistent_margin():
    lp = {"open fridge 1": -0.1, "go to sink 1": -2.0}
    assert consistent_margin([lp, lp, lp], "go to sink 1", 0.5) == "open fridge 1"
    assert consistent_margin([lp, lp], "go to sink 1", 5.0) is None          # margin too small
    lp2 = {"look": -0.1, "open fridge 1": -1.0, "go to sink 1": -3.0}
    assert consistent_margin([lp, lp2], "go to sink 1", 0.5) is None         # inconsistent picks
    assert consistent_margin([lp], "open fridge 1", 0.1) is None             # taken is best
