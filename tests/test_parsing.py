from oattt.agent.parsing import match_admissible, parse_action
from oattt.agent.prompts import build_messages


def test_parse_react():
    assert parse_action("Thought: need apple.\nAction: go to countertop 1") == "go to countertop 1"
    assert parse_action("Action: `Take apple 1 from countertop 1.`") == "take apple 1 from countertop 1"
    assert parse_action("go to fridge 1") == "go to fridge 1"


def test_match_admissible_no_fuzzy():
    adm = ["go to fridge 1", "open fridge 1"]
    assert match_admissible("Go to  fridge 1.", adm) == ("go to fridge 1", True)
    a, v = match_admissible("go to fridge", adm)
    assert not v


def test_history_truncation():
    hist = [(f"a{i}", f"o{i}") for i in range(12)]
    m = build_messages("TASK", hist, "now", ["look"], history_k=8)
    u = m[1]["content"]
    assert "TASK" in u and "(4 earlier steps omitted)" in u
    assert "[Step 5] > a4" in u and "a3\n" not in u and "[Step 12] > a11" in u
