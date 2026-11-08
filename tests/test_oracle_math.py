import math

from oattt.oracle.alfworld_oracle import INF, deltas, redundant_turns, summarize_costs, true_tstar


def test_expert_trajectory_all_progress():
    C = [5, 4, 3, 2, 1, 0]
    assert deltas(C) == [-1] * 5
    assert redundant_turns(C) == [False] * 5
    assert true_tstar(C, 2, budget=50) is None


def test_detour_and_tstar():
    C = [4, 3, 3, 5, 4, 3]           # t=1 detour (dC=0); t=2 jump (+2)
    assert redundant_turns(C) == [False, True, True, False, False]
    assert true_tstar(C, jump=2, budget=50) == 2


def test_unreachable():
    C = [3, 2, INF, INF]
    assert true_tstar(C, 2, budget=50) == 1
    d = deltas(C)
    assert d[1] == INF and math.isnan(d[2])


def test_budget_unreachable():
    C = [3, 3, 3, 3, 3]              # budget 5: after t=2, 3 steps left vs C=3 ok; after t=3, 1 left < 3
    assert true_tstar(C, 2, budget=5) == 2


def test_summary_json_safe():
    s = summarize_costs([2, INF], 2, 50, success=0)
    assert s["C"] == [2, None] and s["dC"] == [None] and s["tstar"] == 0
