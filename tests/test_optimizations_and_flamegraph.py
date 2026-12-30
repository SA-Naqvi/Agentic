"""Unit tests for Milestone 0.5 optimizations:
- ExecRedundancy & ExecPivot (0-token execution-grounded credit)
- RoutedCredit (combining stream_anchor + exec_pivot without v=0 erasure on failures)
- Compact indexed admissible actions & history compression
- Flame graph profiler (`scripts/profile_flamegraph.py`)
"""
from __future__ import annotations

import json
import os

from conftest import make_traj

from oattt.agent.parsing import match_admissible
from oattt.agent.prompts import build_messages
from oattt.credit.base import CreditContext, make_credit
from oattt.credit.episode_reinforce import EpisodeReinforce
from oattt.credit.exec_credit import ExecPivot, ExecRedundancy
from oattt.oracle.alfworld_oracle import INF, bellman_envelope, summarize_costs
from oattt.stream.memory import ReflectionMemory
from oattt.utils.config import load_config
from scripts.profile_flamegraph import profile_run

CFG = {"agent": {"react": True}, "train": {}, "credit": {}}


def test_exec_redundancy_distinguishes_productive_vs_empty_containers_even_under_coarse_keys():
    # Crucial rigor test: cabinet 1 (empty) and cabinet 2 (contains mug 1, later picked up)
    # share the SAME coarse state_key "k_cab". ExecRedundancy must mask cabinet 1 (0.0)
    # and KEEP cabinet 2 + pickup (1.0)!
    tr = make_traj(
        actions=[
            "go to cabinet 1",
            "open cabinet 1",
            "go to cabinet 2",
            "open cabinet 2",
            "take mug 1 from cabinet 2",
        ],
        keys=["k_start", "k_cab", "k_cab", "k_cab", "k_cab"],
        valid=[True, True, True, True, True],
        success=1,
    )
    tr.turns[0].obs, tr.turns[0].next_obs = "room", "You arrive at cabinet 1."
    tr.turns[1].obs, tr.turns[1].next_obs = "at cab 1", "You open the cabinet 1. The cabinet 1 is open. In it, you see nothing."
    tr.turns[2].obs, tr.turns[2].next_obs = "cab 1 empty", "You arrive at cabinet 2."
    tr.turns[3].obs, tr.turns[3].next_obs = "at cab 2", "You open the cabinet 2. The cabinet 2 is open. In it, you see a mug 1."
    tr.turns[4].obs, tr.turns[4].next_obs = "see mug 1", "You pick up the mug 1 from cabinet 2."

    tw = ExecRedundancy(CFG).assign(tr, CreditContext(CFG))
    assert tw.as_list(5) == [0.0, 0.0, 1.0, 1.0, 1.0]
    assert tw.info["teacher_tokens"] == 0


def test_exec_pivot_does_not_false_trigger_on_coarse_key_search():
    # Searching cabinet 1 then cabinet 2 shares coarse key "k_cab" but is NOT a loop;
    # pivot must cut at turn 3 (invalid stoveburner action), rescuing turns 0..2!
    tr = make_traj(
        actions=["go to cabinet 1", "go to cabinet 2", "take mug 1 from cabinet 2", "heat mug 1 with stoveburner 1"],
        keys=["k_cab", "k_cab", "k_cab", "k_hold"],
        valid=[True, True, True, False],
        success=0,
    )
    tr.turns[0].obs, tr.turns[0].next_obs = "start", "You arrive at cabinet 1."
    tr.turns[1].obs, tr.turns[1].next_obs = "cab 1", "You arrive at cabinet 2."
    tr.turns[2].obs, tr.turns[2].next_obs = "cab 2", "You pick up the mug 1 from cabinet 2."
    tr.turns[3].obs, tr.turns[3].next_obs = "hold mug", "Nothing happens."

    tw = ExecPivot(CFG, {"min_prefix": 1}).assign(tr, CreditContext(CFG))
    assert tw.as_list(4) == [1.0, 1.0, 1.0, 0.0]
    assert tw.info["rescued"] is True and tw.info["reason"] == "invalid_action"


def test_goal_verified_pivot_blocks_wrong_object_pickup_and_empty_drawers_on_failure():
    # Regression test for NR-11 (Task 4: goal='clean some plate', agent opened empty drawer 1
    # and picked up `spoon 1`). Must NOT rescue `take spoon 1` or empty `open drawer 1`!
    cfg = load_config("configs/method/mfull_exec_v2.yaml")
    cm = make_credit(cfg)
    tr = make_traj(
        actions=["go to drawer 1", "open drawer 1", "go to diningtable 1", "take spoon 1 from diningtable 1"],
        keys=["k0", "k1", "k2", "k3"],
        valid=[True, True, True, True],
        success=0,
    )
    tr.goal = "clean some plate and put it in microwave."
    tr.turns[0].obs, tr.turns[0].next_obs = "room", "You arrive at drawer 1."
    tr.turns[1].obs, tr.turns[1].next_obs = "d1", "You open the drawer 1. The drawer 1 is open. In it, you see nothing."
    tr.turns[2].obs, tr.turns[2].next_obs = "d1", "You arrive at diningtable 1."
    tr.turns[3].obs, tr.turns[3].next_obs = "dt1", "You pick up the spoon 1 from the diningtable 1."

    tw = cm.assign(tr, CreditContext(cfg, task_index=0))
    assert tw.total() == 0.0


def test_v3_epistemic_safe_keeps_first_open_masks_revisit_and_splits_action_span():
    from oattt.llm.hf_peft import HFPeftBackend
    pre, act = HFPeftBackend.split_action_span("Thought: I should open cabinet 1.\nAction: open cabinet 1")
    assert pre.endswith("Action:") and act == " open cabinet 1"

    cfg = load_config("configs/method/mfull_exec_v3.yaml")
    cm = make_credit(cfg)
    # First open of empty cabinet 1 is epistemically valid -> kept (w > 0);
    # Later revisit `go to cabinet 1` after seeing it empty -> masked (w == 0)!
    tr = make_traj(
        actions=["go to cabinet 1", "open cabinet 1", "go to cabinet 2", "open cabinet 2",
                 "go to cabinet 1", "take mug 1 from cabinet 2"],
        keys=["k0", "k1", "k1", "k1", "k1", "k2"],
        valid=[True, True, True, True, True, True],
        success=1,
    )
    tr.goal = "put a mug in desk."
    tr.turns[0].obs, tr.turns[0].next_obs = "room", "You arrive at cabinet 1."
    tr.turns[1].obs, tr.turns[1].next_obs = "c1", "You open the cabinet 1. The cabinet 1 is open. In it, you see nothing."
    tr.turns[2].obs, tr.turns[2].next_obs = "c1", "You arrive at cabinet 2."
    tr.turns[3].obs, tr.turns[3].next_obs = "c2", "You open the cabinet 2. The cabinet 2 is open. In it, you see a mug 1."
    tr.turns[4].obs, tr.turns[4].next_obs = "c2", "You arrive at cabinet 1."
    tr.turns[5].obs, tr.turns[5].next_obs = "c1", "You pick up the mug 1 from cabinet 2."

    tw = cm.assign(tr, CreditContext(cfg, task_index=0))
    w = tw.as_list(6)
    assert w[0] == 1.0 and w[1] == 1.0   # First exploration of cabinet 1 preserved!
    assert w[4] == 0.0                   # Revisit to known-empty cabinet 1 masked!
    assert w[2] == 1.0 and w[3] == 1.0 and w[5] == 1.0


def test_routed_credit_does_not_pollute_anchor_values_with_failed_zeros():
    cfg = {
        "agent": {"react": True},
        "train": {},
        "credit": {
            "name": "routed",
            "stream_anchor": {"m": 2, "tau": 1.0, "gamma": 0.95, "require_cross_task": True, "dedup_episode": True},
            "exec_pivot": {"min_prefix": 1},
            "exec_redundancy": {"floor": 0.0},
            "routed": {
                "success_modules": ["stream_anchor", "exec_redundancy", "invalid_filter"],
                "failure_modules": ["exec_pivot", "exec_redundancy", "invalid_filter"],
                "anchor_on_failure": True,
            },
        },
    }
    credit = make_credit(cfg)

    for idx in range(2):
        t_succ = make_traj(["go to fridge 1", "take apple 1 from fridge 1"], keys=["s0", "s1"], success=1)
        t_succ.task_id = f"succ_{idx}"
        t_succ.turns[0].obs, t_succ.turns[0].next_obs = "room", "You arrive at fridge 1."
        t_succ.turns[1].obs, t_succ.turns[1].next_obs = "at fridge", "You pick up the apple 1."
        credit.assign(t_succ, CreditContext(cfg, task_index=idx))

    anchor = credit.shared["stream_anchor"]
    v_s0_before, _ = anchor.state_value("s0")
    assert v_s0_before is not None and v_s0_before > 0.9

    # Failed episode visits s0 validly, then fails at s_bad. s0's anchor value MUST NOT drop!
    t_fail = make_traj(["go to fridge 1", "bad cmd"], keys=["s0", "s_bad"], valid=[True, False], success=0)
    t_fail.task_id = "fail_0"
    t_fail.turns[0].obs, t_fail.turns[0].next_obs = "room", "You arrive at fridge 1."
    t_fail.turns[1].obs, t_fail.turns[1].next_obs = "at fridge", "Nothing happens."
    tw_fail = credit.assign(t_fail, CreditContext(cfg, task_index=2))
    v_s0_after, _ = anchor.state_value("s0")
    assert v_s0_after == v_s0_before
    assert tw_fail.as_list(2)[0] > 0.0 and tw_fail.as_list(2)[1] == 0.0


def test_oracle_bellman_envelope_repairs_transient_handcoded_inf():
    # C[1] = INF while C[3] = 10 -> C[1] must be bounded by <= 2 + 10 = 12, not INF!
    raw = [15.0, INF, 14.0, 10.0]
    env = bellman_envelope(raw)
    assert env == [13.0, 12.0, 11.0, 10.0]
    s = summarize_costs(raw, jump=2, budget=50, success=0)
    assert s["tstar"] is None  # No false tstar=0 anymore!


def test_episode_reinforce_and_retrieved_memory():
    er = EpisodeReinforce(CFG, {"init_baseline": 0.5, "ema_alpha": 0.2, "neg_scale": 0.5})
    t_fail = make_traj(["a", "b"], success=0)
    tw_f = er.assign(t_fail, CreditContext(CFG))
    assert all(w < 0 for w in tw_f.as_list(2))

    class DummyBackend:
        def chat(self, *a, **kw):
            class Out:
                text = "Check microwave 1 when heating a mug."
            return Out()

    mem = ReflectionMemory(DummyBackend(), mode="retrieved", top_k=2)
    t_mug = make_traj(["go to microwave 1"], success=1)
    t_mug.task_type = "pick_heat_then_place_in_recep"
    t_mug.goal = "heat mug and put in cabinet"
    mem.update(t_mug)
    txt = mem.text_for("pick_heat_then_place_in_recep", "mug microwave")
    assert txt is not None and "Check microwave 1" in txt


def test_compact_admissible_and_history_compression_save_tokens():
    adm = [f"open drawer {i}" for i in range(1, 15)]
    long_obs = "You open drawer 1. The drawer 1 is open. In it, you see nothing at all, completely empty space here." * 2
    hist = [(f"open drawer {i}", long_obs) for i in range(1, 7)]

    m_verbose = build_messages("TASK", hist, "obs", adm, history_k=6, compact_admissible=False, compress_history=False)
    m_compact = build_messages("TASK", hist, "obs", adm, history_k=6, compact_admissible=True, compress_history=True)
    assert len(m_compact[1]["content"]) < 0.72 * len(m_verbose[1]["content"])

    # Index matching works when allow_index=True, rejected when allow_index=False
    assert match_admissible("[2]", adm, allow_index=True) == ("open drawer 3", True)
    assert match_admissible("2", adm, allow_index=True) == ("open drawer 3", True)
    assert match_admissible("[2] open drawer 3", adm, allow_index=True) == ("open drawer 3", True)
    assert match_admissible("[2]", adm, allow_index=False)[1] is False


def test_mfull_exec_and_ablation_configs_load():
    for name in [
        "mfull_exec",
        "mfull_exec_compact",
        "b0_compact",
        "b1_retrieved",
        "b2_reinforce",
        "m_no_kl",
        "m_klsd",
        "m_no_inv",
        "m_no_pivot",
        "m_no_anchor",
    ]:
        cfg = load_config(f"configs/method/{name}.yaml")
        cm = make_credit(cfg)
        assert cm is not None


def test_flamegraph_profiler_generates_artifacts(tmp_path):
    run_dir = tmp_path / "sample_run"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(json.dumps({
        "llm": {"backend": "hf_peft"},
        "agent": {"react": True, "rules_hint": True, "history_k": 6},
        "credit": {"name": "routed"},
        "train": {"enabled": True, "loss": "kl_sd", "steps_per_task": 1},
    }), encoding="utf-8")
    rec = {
        "type": "task",
        "i": 0,
        "task_id": "t0",
        "task_type": "pick_and_place_simple",
        "goal": "put mug in desk",
        "success": 1,
        "steps": 2,
        "n_invalid": 0,
        "meta": {"wall_time_s": 4.2, "task_desc": "Room description.\nYour task is to: put mug in desk."},
        "turns": [
            {"t": 0, "obs": "Room", "completion": "Thought: go\nAction: go to desk 1", "action": "go to desk 1",
             "valid": True, "admissible": ["go to desk 1", "look"], "next_obs": "At desk 1", "n_tokens": 14,
             "state_key": "k0", "info": {"prompt_tokens": 220, "completion_tokens": 14}},
            {"t": 1, "obs": "At desk 1", "completion": "Thought: put\nAction: put mug 1 in/on desk 1",
             "action": "put mug 1 in/on desk 1", "valid": True, "admissible": ["put mug 1 in/on desk 1"],
             "next_obs": "You put mug 1.", "n_tokens": 16, "state_key": "k1",
             "info": {"prompt_tokens": 245, "completion_tokens": 16}},
        ],
        "update": {"trained": True, "n_active": 2, "update_time_s": 1.8},
        "credit_time_s": 0.01,
        "wall_time_s": 6.01,
    }
    (run_dir / "tasks.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")

    audit = profile_run(str(run_dir))
    assert audit is not None and audit["grand_total_tokens"] > 0
    assert os.path.exists(run_dir / "profile" / "flamegraph_tokens.html")
    assert os.path.exists(run_dir / "profile" / "flamegraph_time.html")
    assert os.path.exists(run_dir / "profile" / "stacks_tokens.folded")
    assert os.path.exists(run_dir / "profile" / "token_audit.json")
