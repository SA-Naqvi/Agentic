"""End-to-end episode loop with a fake env and a fake LLM (no ALFWorld / GPU needed)."""
from oattt.agent.policy import run_episode
from oattt.envs.base import StepOut, Task
from oattt.llm.backend import GenOut


class FakeEnv:
    def __init__(self):
        self.n = 0
        self.won = False

    def reset(self, task):
        self.n, self.won = 0, False
        return StepOut("You are in a room.\n\nYour task is to: open fridge.", False, False,
                       ["go to fridge 1", "open fridge 1"])

    def step(self, a):
        self.n += 1
        if a == "open fridge 1":
            self.won = True
        return StepOut("ok" if a in ("go to fridge 1", "open fridge 1") else "Nothing happens.",
                       self.won, self.won, ["go to fridge 1", "open fridge 1"])

    def success(self):
        return self.won

    def goal(self):
        return "open fridge."

    def state_key(self):
        return f"s{self.n}"


class FakeLLM:
    trainable = False

    def __init__(self, outs):
        self.outs = list(outs)

    def chat(self, messages, max_tokens, temperature, seed=None):
        return GenOut(text=self.outs.pop(0))


CFG = {"agent": {"max_steps": 5, "history_k": 8, "react": True, "show_admissible": True},
       "llm": {"max_new_tokens": 32, "temperature": 0.7}}


def test_episode():
    llm = FakeLLM(["Thought: hm\nAction: dance", "Thought: go\nAction: go to fridge 1",
                   "Thought: open\nAction: Open fridge 1."])
    tr = run_episode(FakeEnv(), llm, Task("t", "x", "p"), CFG, seed=0)
    assert tr.success == 1 and len(tr) == 3 and tr.n_invalid == 1
    assert [t.state_key for t in tr.turns] == ["s0", "s1", "s2"]
    assert tr.turns[2].action == "open fridge 1"
    assert "[Step 1] > dance" in tr.turns[2].messages[1]["content"]
    d = tr.to_dict()
    assert "messages" not in d["turns"][0] and d["n_invalid"] == 1


def test_budget():
    llm = FakeLLM(["Action: go to fridge 1"] * 5)
    tr = run_episode(FakeEnv(), llm, Task("t", "x", "p"), CFG, seed=0)
    assert tr.success == 0 and len(tr) == 5
