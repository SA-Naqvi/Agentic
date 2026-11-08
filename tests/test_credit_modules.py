from conftest import FakeTeacher, make_traj

from oattt.credit.base import Chain, CreditContext
from oattt.credit.episode_gate import EpisodeGate
from oattt.credit.invalid_filter import InvalidFilter
from oattt.credit.naive_dropin import NaiveDropIn
from oattt.credit.prefix_rescue import PrefixRescue
from oattt.credit.redundancy import Redundancy

CFG = {"agent": {"react": True}, "train": {}}


def test_chain_episode_gate_invalid():
    ch = Chain(CFG, [EpisodeGate(CFG), InvalidFilter(CFG)])
    tr = make_traj(["a", "b", "c"], valid=[True, False, True], success=1)
    assert ch.assign(tr, CreditContext(CFG)).as_list(3) == [1.0, 0.0, 1.0]
    tr.success = 0
    assert ch.assign(tr, CreditContext(CFG)).total() == 0


def test_prefix_rescue_failed():
    t = FakeTeacher(pivot=[0.1, 0.1, 0.5, 0.3])
    tr = make_traj(list("abcd"), success=0)
    tw = PrefixRescue(CFG, {"q": 0.3}).assign(tr, CreditContext(CFG, teacher=t))
    assert tw.as_list(4) == [1.0, 1.0, 0.0, 0.0] and tw.correction is None


def test_prefix_rescue_confidence_gate():
    t = FakeTeacher(pivot=[0.25, 0.25, 0.25, 0.25])
    tr = make_traj(list("abcd"), success=0)
    tw = PrefixRescue(CFG, {"q": 0.3, "min_confidence": 0.5}).assign(tr, CreditContext(CFG, teacher=t))
    assert tw.total() == 0 and tw.info["gated"]


def test_prefix_rescue_gated_correction():
    tr = make_traj(list("abcd"), success=0)
    lp = {"look": -0.1, "c": -3.0}
    t = FakeTeacher(pivot=[0.0, 0.1, 0.8, 0.1], action_lp=lp)
    tw = PrefixRescue(CFG, {"q": 0.3, "correction": True, "gamma": 0.5}).assign(tr, CreditContext(CFG, teacher=t))
    assert tw.correction == {"t": 2, "hint": "try the fridge", "target_action": "look"}


def test_prefix_rescue_success_passthrough():
    tr = make_traj(list("ab"), success=1)
    tw = PrefixRescue(CFG).assign(tr, CreditContext(CFG, teacher=FakeTeacher()))
    assert tw.as_list(2) == [1.0, 1.0]


def test_redundancy():
    tr = make_traj(list("abc"), success=1)
    tw = Redundancy(CFG).assign(tr, CreditContext(CFG, teacher=FakeTeacher(p_yes=[0.9, 0.1, 0.8])))
    assert tw.as_list(3) == [0.9, 0.1, 0.8]
    tr.success = 0
    assert Redundancy(CFG).assign(tr, CreditContext(CFG)).as_list(3) == [1, 1, 1]


def test_naive_dropin_always_corrects():
    tr = make_traj(list("abcd"), success=0)
    t = FakeTeacher(pivot=[0.1, 0.1, 0.5, 0.3], action_lp={"look": -1.0, "c": -1.1})
    tw = NaiveDropIn(CFG).assign(tr, CreditContext(CFG, teacher=t))
    assert tw.as_list(4) == [1.0, 1.0, 0.0, 0.0]
    assert tw.correction["target_action"] == "look"
