import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from oattt.data.trajectory import Trajectory, Turn  # noqa: E402


def make_traj(actions, valid=None, success=1, keys=None, task_id="task0", task_type="pick_and_place_simple"):
    valid = valid or [True] * len(actions)
    keys = keys or [f"k{i}" for i in range(len(actions))]
    turns = [Turn(t=i, obs=f"obs{i}", messages=[{"role": "user", "content": f"m{i}"}],
                  completion=f"Thought: x\nAction: {a}", action=a, valid=v,
                  admissible=["look", a], next_obs=f"obs{i+1}", state_key=k)
             for i, (a, v, k) in enumerate(zip(actions, valid, keys))]
    return Trajectory(task_id=task_id, task_type=task_type, goal="g", turns=turns, success=success)


class FakeTeacher:
    def __init__(self, pivot=None, p_yes=None, hints=None, action_lp=None):
        self.pivot, self.p_yes = pivot, p_yes
        self._hints = hints or ["try the fridge"]
        self.action_lp = action_lp

    def pivot_distribution(self, traj):
        return self.pivot

    def redundancy_probs(self, traj):
        return self.p_yes

    def hints(self, traj, t, n=3):
        return (self._hints * n)[:n]

    def action_logprobs_with_hint(self, turn, hint):
        return self.action_lp
