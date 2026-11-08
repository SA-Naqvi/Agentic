import pytest
from conftest import make_traj

from oattt.data.trajectory import TurnWeights
from oattt.train.losses import normalizer
from oattt.train.trainer import build_examples

CFG = {"agent": {"react": True}, "train": {"correction_weight": 0.5}}


def test_normalizer():
    assert normalizer([1, 0, 1], [10, 20, 30], "tokens") == 60
    assert normalizer([1, 0, 0.5], [10, 20, 30], "weighted_tokens") == 25
    assert normalizer([0, 0], [10, 10], "weighted_tokens") == 1.0
    with pytest.raises(ValueError):
        normalizer([1], [1], "bad")


def test_examples_and_correction():
    tr = make_traj(list("abc"), success=0)
    tw = TurnWeights({0: 1.0, 1: 0.0, 2: 0.0},
                     correction={"t": 1, "hint": "open it", "target_action": "open fridge 1"})
    ex = build_examples(tr, tw, CFG)
    assert [e.weight for e in ex] == [1.0, 0.0, 0.0, 0.5]
    assert ex[-1].kind == "correction"
    assert ex[-1].completion == "Thought: open it\nAction: open fridge 1"
    assert ex[0].student_msgs == tr.turns[0].messages
    assert "Hindsight" in ex[0].teacher_msgs[-1]["content"]          # teacher sees hindsight
    assert "Hindsight" not in ex[0].student_msgs[-1]["content"]      # student does not
    assert "open it" in ex[-1].teacher_msgs[-1]["content"]
