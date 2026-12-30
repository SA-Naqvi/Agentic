"""Zero-dependency AI Token & Wall-Clock Latency Flame Graph Profiler for OaTTT.

Generates for any run directory (`runs/<run_name>`):
  - profile/stacks_tokens.folded  (Brendan Gregg / Speedscope / @flamedeck/flamechart-mcp format)
  - profile/stacks_time.folded    (Wall-clock seconds * 1000 ms folded stacks)
  - profile/flamegraph_tokens.html (Self-contained interactive SVG Flame Graph + Waste Audit)
  - profile/flamegraph_time.html   (Self-contained interactive Wall-Clock Latency Flame Graph)
  - profile/token_audit.json       (Exact token breakdown, waste %, and optimization projections)

Usage:
  python scripts/profile_flamegraph.py --run runs/mfull_oattt_stream
  python scripts/profile_flamegraph.py --all
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import html
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from oattt.agent.prompts import RULES_HINT, SYSTEM_ACT, SYSTEM_REACT

CHARS_PER_TOKEN = 3.8  # Fallback calibrated on Qwen3 BPE (~124,568 chars / 33,026 tokens = 3.77)


def _try_load_tokenizer(model_name: str | None):
    if not model_name:
        return None
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except Exception:
        return None


def make_token_counter(tok):
    if tok is not None:
        return (lambda text: len(tok(text, add_special_tokens=False)["input_ids"]) if text else 0), "exact_hf_tokenizer"
    return (lambda text: max(1, int(round(len(text) / CHARS_PER_TOKEN))) if text else 0), "char_calibrated_estimate"


def profile_run(run_dir: str, tokenizer_name: str | None = None) -> dict | None:
    tasks_p = os.path.join(run_dir, "tasks.jsonl")
    pilot_p = os.path.join(run_dir, "pilot.jsonl")
    src_p = tasks_p if os.path.exists(tasks_p) else (pilot_p if os.path.exists(pilot_p) else None)
    if src_p is None:
        return None

    cfg_p = os.path.join(run_dir, "config.json")
    cfg = json.load(open(cfg_p, encoding="utf-8")) if os.path.exists(cfg_p) else {}
    agent_cfg = cfg.get("agent", {})
    train_cfg = cfg.get("train", {})
    credit_cfg = cfg.get("credit", {})
    llm_cfg = cfg.get("llm", {})

    tok = _try_load_tokenizer(tokenizer_name or llm_cfg.get("model_name"))
    est_tokens, tok_mode = make_token_counter(tok)

    react = bool(agent_cfg.get("react", True))
    rules_hint = bool(agent_cfg.get("rules_hint", True))
    history_k = int(agent_cfg.get("history_k", 8))
    show_adm = bool(agent_cfg.get("show_admissible", True))
    compact_adm = bool(agent_cfg.get("compact_admissible", False))
    compress_hist = bool(agent_cfg.get("compress_history", False))

    sys_base_tok = est_tokens(SYSTEM_REACT if react else SYSTEM_ACT)
    rules_tok = est_tokens(RULES_HINT) if rules_hint else 0

    with open(src_p, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    tasks = [r for r in records if r.get("type", "task") == "task"]
    if not tasks:
        return None

    run_name = os.path.basename(os.path.normpath(run_dir))
    tok_stacks: dict[str, int] = defaultdict(int)
    ms_stacks: dict[str, int] = defaultdict(int)

    totals = defaultdict(int)
    n_tasks = len(tasks)
    n_succ = sum(1 for r in tasks if r.get("success"))
    total_turns = 0
    invalid_turns = 0
    unchanged_turns = 0

    backend_kind = llm_cfg.get("backend", "unknown")
    oa_supports_lp = llm_cfg.get("openai_server", {}).get("supports_logprobs", False)
    choice_k = int(llm_cfg.get("openai_server", {}).get("choice_samples", 5))
    credit_modules = credit_cfg.get("modules", [credit_cfg.get("name", "episode_gate")])
    if credit_cfg.get("name") == "routed":
        routed_sub = credit_cfg.get("routed", credit_cfg)
        credit_modules = list(set(routed_sub.get("success_modules", []) + routed_sub.get("failure_modules", [])))

    uses_llm_pivot = ("prefix_rescue" in credit_modules or "naive_dropin" in credit_modules)
    uses_llm_redundancy = ("redundancy" in credit_modules)

    for r in tasks:
        ttype = r.get("task_type", "unknown")
        turns = r.get("turns", [])
        T = len(turns)
        total_turns += T
        meta = r.get("meta", {})
        task_desc = meta.get("task_desc", "")

        # Detect memory buffer prefix if present ("Lessons from earlier tasks:\n...")
        mem_tok = 0
        clean_desc = task_desc
        if task_desc.startswith("Lessons from earlier tasks:"):
            parts = task_desc.split("\n\n", 1)
            mem_tok = est_tokens(parts[0])
            clean_desc = parts[1] if len(parts) > 1 else ""
        desc_tok = est_tokens(clean_desc)

        history: list[tuple[str, str]] = []
        ep_prompt_toks = 0
        ep_comp_toks = 0

        for idx, t in enumerate(turns):
            valid = bool(t.get("valid", True))
            if not valid:
                invalid_turns += 1
            next_key = turns[idx + 1].get("state_key") if idx + 1 < T else None
            cur_key = t.get("state_key")
            obs_same = (cur_key is not None and next_key is not None and cur_key == next_key) or (
                t.get("obs", "").strip() == t.get("next_obs", "").strip() and t.get("obs", "").strip() != ""
            )
            if obs_same:
                unchanged_turns += 1

            # Reconstruct prompt component proportions
            recent = history[-history_k:] if history_k > 0 else []
            if compress_hist and len(recent) > 2:
                hist_chars = sum(len(a) + min(120, len(o)) + 16 for a, o in recent[:-2]) + sum(
                    len(a) + len(o) + 16 for a, o in recent[-2:]
                )
            else:
                hist_chars = sum(len(a) + len(o) + 16 for a, o in recent)
            hist_tok = int(round(hist_chars / CHARS_PER_TOKEN))

            cur_obs_tok = est_tokens(t.get("obs", "")) if idx > 0 else 6
            adm = t.get("admissible", [])
            if show_adm and adm:
                if compact_adm:
                    adm_chars = sum(len(a) + 6 for a in adm)
                else:
                    adm_chars = sum(len(a) + 3 for a in adm)
                adm_tok = int(round(adm_chars / CHARS_PER_TOKEN))
            else:
                adm_tok = 0

            est_p_sum = max(1, sys_base_tok + rules_tok + mem_tok + desc_tok + cur_obs_tok + hist_tok + adm_tok)
            actual_p = (t.get("info") or {}).get("prompt_tokens") or est_p_sum
            scale = actual_p / est_p_sum

            p_sys = int(round((sys_base_tok + rules_tok) * scale))
            p_mem = int(round(mem_tok * scale))
            p_task = int(round((desc_tok + cur_obs_tok) * scale))
            p_hist = int(round(hist_tok * scale))
            p_adm = max(0, actual_p - (p_sys + p_mem + p_task + p_hist))

            c_tok = t.get("n_tokens") or (t.get("info") or {}).get("completion_tokens") or est_tokens(t.get("completion", ""))

            turn_State = "invalid_turn" if not valid else ("unchanged_detour_turn" if obs_same else "productive_turn")

            tok_stacks[f"{run_name};{ttype};1_episode_rollout;prompt_prefill;system_and_rules"] += p_sys
            if p_mem > 0:
                tok_stacks[f"{run_name};{ttype};1_episode_rollout;prompt_prefill;memory_buffer"] += p_mem
            tok_stacks[f"{run_name};{ttype};1_episode_rollout;prompt_prefill;task_and_current_obs"] += p_task
            tok_stacks[f"{run_name};{ttype};1_episode_rollout;prompt_prefill;sliding_history"] += p_hist
            tok_stacks[f"{run_name};{ttype};1_episode_rollout;prompt_prefill;admissible_actions"] += p_adm
            tok_stacks[f"{run_name};{ttype};1_episode_rollout;completion_decode;{turn_State}"] += c_tok

            totals["prompt_system_rules"] += p_sys
            totals["prompt_memory"] += p_mem
            totals["prompt_task_obs"] += p_task
            totals["prompt_history"] += p_hist
            totals["prompt_admissible"] += p_adm
            totals["rollout_prompt_total"] += actual_p
            totals["rollout_completion_total"] += c_tok
            if not valid:
                totals["wasted_invalid_tokens"] += actual_p + c_tok
            elif obs_same:
                totals["wasted_detour_tokens"] += actual_p + c_tok

            ep_prompt_toks += actual_p
            ep_comp_toks += c_tok
            history.append((t.get("action", ""), t.get("next_obs", "")))

        # Stage 2: Credit assignment (SelfTeacher tokens if LLM-teacher modules ran)
        transcript_tok = desc_tok + sum(
            est_tokens(t.get("action", "")) + min(80, est_tokens(t.get("next_obs", ""))) + 6 for t in turns
        )
        ci = r.get("credit_info") or {}
        is_pilot = "pilot.jsonl" in src_p

        teacher_pivot_tok = 0
        teacher_red_tok = 0
        if is_pilot:
            if r.get("teacher_pivot_p") is not None:
                mult = choice_k if (backend_kind == "openai_server" and not oa_supports_lp) else T
                teacher_pivot_tok = (transcript_tok + 45) * mult
            if r.get("teacher_p_yes") is not None:
                mult = choice_k if (backend_kind == "openai_server" and not oa_supports_lp) else 2
                teacher_red_tok = T * (transcript_tok + 45) * mult
        else:
            if uses_llm_pivot and not r.get("success") and "prefix_rescue" in ci and not ci["prefix_rescue"].get("skipped"):
                # HFPeftBackend ran score() once per option (T options)
                mult = T if backend_kind == "hf_peft" else choice_k
                teacher_pivot_tok = (transcript_tok + 45) * mult
            if uses_llm_redundancy and r.get("success") and "redundancy" in ci and not ci["redundancy"].get("skipped"):
                mult = 2 if backend_kind == "hf_peft" else choice_k
                teacher_red_tok = T * (transcript_tok + 45) * mult

        if teacher_pivot_tok > 0:
            tok_stacks[f"{run_name};{ttype};2_credit_assignment;self_teacher;pivot_distribution_passes"] += teacher_pivot_tok
        if teacher_red_tok > 0:
            tok_stacks[f"{run_name};{ttype};2_credit_assignment;self_teacher;redundancy_turn_passes"] += teacher_red_tok
        totals["teacher_credit_tokens"] += teacher_pivot_tok + teacher_red_tok

        # Memory reflection generation tokens (B1)
        if r.get("lesson"):
            mem_gen_tok = transcript_tok + 40 + est_tokens(r["lesson"])
            tok_stacks[f"{run_name};{ttype};2_credit_assignment;reflection_memory_update"] += mem_gen_tok
            totals["memory_update_tokens"] += mem_gen_tok

        # Stage 3: Online LoRA Update tokens
        upd = r.get("update") or {}
        if isinstance(upd, dict) and upd.get("trained"):
            n_active = int(upd.get("n_active", 0))
            steps_per_task = int(train_cfg.get("steps_per_task", 1))
            loss_kind = train_cfg.get("loss", "nll")
            kl_base = float(train_cfg.get("kl_to_base", 0.0))
            avg_turn_tok = int(round((ep_prompt_toks + ep_comp_toks) / max(1, T)))

            student_upd_tok = n_active * avg_turn_tok * steps_per_task
            tok_stacks[f"{run_name};{ttype};3_lora_update;student_forward_backward"] += student_upd_tok
            totals["train_student_tokens"] += student_upd_tok

            if loss_kind == "kl_sd":
                hindsight_extra = est_tokens("; ".join(t.get("action", "") for t in turns)) + 20
                teacher_kl_tok = n_active * (avg_turn_tok + hindsight_extra) * steps_per_task
                tok_stacks[f"{run_name};{ttype};3_lora_update;teacher_hindsight_kl_forward"] += teacher_kl_tok
                totals["train_teacher_tokens"] += teacher_kl_tok
            if kl_base > 0:
                base_kl_tok = n_active * avg_turn_tok * steps_per_task
                tok_stacks[f"{run_name};{ttype};3_lora_update;base_kl_regularizer_forward"] += base_kl_tok
                totals["train_base_kl_tokens"] += base_kl_tok

        # Wall-clock latency stacks (in milliseconds for integer precision)
        ep_s = float(meta.get("wall_time_s", r.get("t_episode", 0.0)) or 0.0)
        upd_s = float(upd.get("update_time_s", 0.0) if isinstance(upd, dict) else 0.0)
        oracle_s = float(r.get("t_oracle", 0.0) or 0.0)
        total_s = float(r.get("wall_time_s", 0.0) or (ep_s + float(r.get("t_teacher", 0.0) or 0.0) + oracle_s))
        cred_s = float(r.get("credit_time_s", r.get("t_teacher", max(0.0, total_s - ep_s - upd_s - oracle_s))))

        prod_ratio = max(0.0, (T - sum(1 for t in turns if not t.get("valid", True))) / max(1, T))
        ep_ms = int(round(ep_s * 1000))
        prod_ms = int(round(ep_ms * prod_ratio))
        inv_ms = max(0, ep_ms - prod_ms)

        if prod_ms > 0:
            ms_stacks[f"{run_name};{ttype};1_episode_rollout;valid_steps"] += prod_ms
        if inv_ms > 0:
            ms_stacks[f"{run_name};{ttype};1_episode_rollout;invalid_steps"] += inv_ms
        if cred_s > 0.01:
            ms_stacks[f"{run_name};{ttype};2_credit_assignment;teacher_or_credit"] += int(round(cred_s * 1000))
        if upd_s > 0.01:
            ms_stacks[f"{run_name};{ttype};3_lora_update;adamw_backprop"] += int(round(upd_s * 1000))
        if oracle_s > 0.01:
            ms_stacks[f"{run_name};{ttype};4_eval_oracle;expert_replay"] += int(round(oracle_s * 1000))

        totals["ep_ms"] += ep_ms
        totals["cred_ms"] += int(round(cred_s * 1000))
        totals["upd_ms"] += int(round(upd_s * 1000))
        totals["oracle_ms"] += int(round(oracle_s * 1000))

    grand_tokens = sum(tok_stacks.values())
    grand_ms = sum(ms_stacks.values())

    prof_dir = os.path.join(run_dir, "profile")
    os.makedirs(prof_dir, exist_ok=True)

    _write_folded(os.path.join(prof_dir, "stacks_tokens.folded"), tok_stacks)
    _write_folded(os.path.join(prof_dir, "stacks_time.folded"), ms_stacks)

    # Automated token waste & savings projections
    teacher_share = (totals["teacher_credit_tokens"] / max(1, grand_tokens)) * 100.0
    adm_share = (totals["prompt_admissible"] / max(1, grand_tokens)) * 100.0
    hist_share = (totals["prompt_history"] / max(1, grand_tokens)) * 100.0
    wasted_rollout_share = (
        (totals["wasted_invalid_tokens"] + totals["wasted_detour_tokens"])
        / max(1, totals["rollout_prompt_total"] + totals["rollout_completion_total"])
    ) * 100.0

    projected_savings_tok = (
        totals["teacher_credit_tokens"]
        + int(0.28 * totals["prompt_admissible"])
        + int(0.30 * totals["prompt_history"])
    )

    has_logged_prompt = any((t.get("info") or {}).get("prompt_tokens") for r in tasks for t in r.get("turns", []))
    accounting_mode = "logged_usage" if has_logged_prompt else tok_mode

    audit = {
        "run_name": run_name,
        "token_accounting_mode": accounting_mode,
        "n_tasks": n_tasks,
        "n_success": n_succ,
        "tsr_pct": round(100.0 * n_succ / max(1, n_tasks), 2),
        "total_turns": total_turns,
        "invalid_turn_pct": round(100.0 * invalid_turns / max(1, total_turns), 2),
        "state_unchanged_turn_pct": round(100.0 * unchanged_turns / max(1, total_turns), 2),
        "grand_total_tokens": grand_tokens,
        "tokens_per_task": int(round(grand_tokens / max(1, n_tasks))),
        "rollout_tokens": totals["rollout_prompt_total"] + totals["rollout_completion_total"],
        "rollout_prompt_tokens": totals["rollout_prompt_total"],
        "rollout_completion_tokens": totals["rollout_completion_total"],
        "teacher_credit_tokens": totals["teacher_credit_tokens"],
        "lora_update_tokens": (
            totals["train_student_tokens"] + totals["train_teacher_tokens"] + totals["train_base_kl_tokens"]
        ),
        "prompt_breakdown": {
            "system_and_rules": totals["prompt_system_rules"],
            "memory_buffer": totals["prompt_memory"],
            "task_and_obs": totals["prompt_task_obs"],
            "sliding_history": totals["prompt_history"],
            "admissible_actions": totals["prompt_admissible"],
        },
        "waste_diagnostics": {
            "teacher_credit_overhead_pct": round(teacher_share, 2),
            "admissible_list_share_pct": round(adm_share, 2),
            "sliding_history_share_pct": round(hist_share, 2),
            "rollout_detour_or_invalid_pct": round(wasted_rollout_share, 2),
            "projected_token_savings_with_mfull_exec": projected_savings_tok,
            "projected_token_savings_pct": round(100.0 * projected_savings_tok / max(1, grand_tokens), 2),
        },
        "wall_clock_sec": {
            "total_sec": round(grand_ms / 1000.0, 2),
            "mean_per_task_sec": round(grand_ms / 1000.0 / max(1, n_tasks), 2),
            "episode_rollout_sec": round(totals["ep_ms"] / 1000.0, 2),
            "credit_assignment_sec": round(totals["cred_ms"] / 1000.0, 2),
            "lora_update_sec": round(totals["upd_ms"] / 1000.0, 2),
            "eval_oracle_sec": round(totals["oracle_ms"] / 1000.0, 2),
        },
    }

    with open(os.path.join(prof_dir, "token_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    _render_html_flamegraph(
        os.path.join(prof_dir, "flamegraph_tokens.html"),
        title=f"OaTTT AI Token Flame Graph — {run_name}",
        unit="tokens",
        stacks=tok_stacks,
        audit=audit,
    )
    _render_html_flamegraph(
        os.path.join(prof_dir, "flamegraph_time.html"),
        title=f"OaTTT Wall-Clock Latency Flame Graph — {run_name}",
        unit="ms",
        stacks=ms_stacks,
        audit=audit,
    )
    return audit


def _write_folded(path: str, stacks: dict[str, int]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for k in sorted(stacks):
            if stacks[k] > 0:
                f.write(f"{k} {stacks[k]}\n")


def _build_tree(stacks: dict[str, int]) -> dict:
    root = {"name": "all", "value": 0, "children": {}}
    for stack, val in stacks.items():
        if val <= 0:
            continue
        root["value"] += val
        cur = root
        for frame in stack.split(";"):
            ch = cur["children"].setdefault(frame, {"name": frame, "value": 0, "children": {}})
            ch["value"] += val
            cur = ch

    def to_list_node(node: dict) -> dict:
        kids = [to_list_node(c) for c in sorted(node["children"].values(), key=lambda x: -x["value"])]
        return {"name": node["name"], "value": node["value"], "children": kids}

    return to_list_node(root)


def _render_html_flamegraph(out_path: str, title: str, unit: str, stacks: dict[str, int], audit: dict) -> None:
    tree_json = json.dumps(_build_tree(stacks))
    wd = audit["waste_diagnostics"]
    wc = audit["wall_clock_sec"]
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 20px 28px; }}
  h1 {{ font-size: 20px; margin: 0 0 6px 0; color: #e2e8f0; }}
  .sub {{ font-size: 13px; color: #94a3b8; margin-bottom: 16px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 12px 14px; }}
  .card .k {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: #94a3b8; }}
  .card .v {{ font-size: 20px; font-weight: 700; margin-top: 4px; color: #38bdf8; }}
  .card .v.warn {{ color: #fb923c; }}
  .card .v.good {{ color: #4ade80; }}
  .toolbar {{ display: flex; gap: 10px; align-items: center; margin-bottom: 10px; }}
  input[type=text] {{ background: #1e293b; border: 1px solid #475569; color: #f8fafc; padding: 6px 10px; border-radius: 6px; width: 260px; }}
  button {{ background: #334155; border: 1px solid #475569; color: #f8fafc; padding: 6px 12px; border-radius: 6px; cursor: pointer; }}
  button:hover {{ background: #475569; }}
  #details {{ font-size: 13px; color: #cbd5e1; background: #1e293b; padding: 8px 12px; border-radius: 6px; margin-bottom: 10px; border: 1px solid #334155; }}
  #chart {{ width: 100%; overflow-x: hidden; background: #0b1120; border: 1px solid #334155; border-radius: 8px; padding: 8px 0; }}
  .frame {{ cursor: pointer; transition: opacity 0.12s; }}
  .frame:hover {{ opacity: 0.85; stroke: #f8fafc; stroke-width: 1px; }}
  .label {{ font-size: 11.5px; fill: #0f172a; font-weight: 600; pointer-events: none; }}
</style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <div class="sub">Tasks: {audit['n_tasks']} | TSR: {audit['tsr_pct']}% | Total Tokens: {audit['grand_total_tokens']:,} ({audit['tokens_per_task']:,}/task) | Wall Time: {wc['total_sec']:,.1f}s ({wc['mean_per_task_sec']:.1f}s/task)</div>
  <div class="cards">
    <div class="card"><div class="k">Rollout Tokens</div><div class="v">{audit['rollout_tokens']:,}</div></div>
    <div class="card"><div class="k">SelfTeacher Overhead</div><div class="v {'warn' if wd['teacher_credit_overhead_pct'] > 10 else 'good'}">{audit['teacher_credit_tokens']:,} ({wd['teacher_credit_overhead_pct']}%)</div></div>
    <div class="card"><div class="k">LoRA Update Tokens</div><div class="v">{audit['lora_update_tokens']:,}</div></div>
    <div class="card"><div class="k">Rollout Detour/Invalid Share</div><div class="v warn">{wd['rollout_detour_or_invalid_pct']}%</div></div>
    <div class="card"><div class="k">Est. Savings w/ mfull_exec</div><div class="v good">-{wd['projected_token_savings_pct']}% ({wd['projected_token_savings_with_mfull_exec']:,} tok)</div></div>
  </div>
  <div class="toolbar">
    <button onclick="resetZoom()">Reset Zoom</button>
    <input id="search" type="text" placeholder="Highlight frames (e.g. self_teacher, admissible, detour)..." oninput="render()"/>
  </div>
  <div id="details">Hover or click any frame to inspect exact {html.escape(unit)} and share of total budget.</div>
  <div id="chart"></div>
<script>
const ROOT = {tree_json};
const UNIT = {json.dumps(unit)};
let focusNode = ROOT;

function colorFor(name) {{
  if (name.includes("self_teacher") || name.includes("invalid") || name.includes("detour")) return "#fb923c";
  if (name.includes("memory")) return "#f472b6";
  if (name.includes("lora_update") || name.includes("backprop")) return "#a78bfa";
  if (name.includes("admissible") || name.includes("history")) return "#facc15";
  if (name.includes("productive") || name.includes("valid")) return "#4ade80";
  if (name.includes("oracle")) return "#94a3b8";
  let h = 0;
  for (let i = 0; i < name.length; i++) h = (h * 31 + name.charCodeAt(i)) % 360;
  return `hsl(${{190 + (h % 55)}}, 78%, 62%)`;
}}

function maxDepth(n) {{
  if (!n.children || !n.children.length) return 1;
  return 1 + Math.max(...n.children.map(maxDepth));
}}

function resetZoom() {{ focusNode = ROOT; render(); }}

function render() {{
  const container = document.getElementById("chart");
  const W = Math.max(700, container.clientWidth - 16);
  const rowH = 24;
  const depth = maxDepth(focusNode);
  const H = depth * (rowH + 2) + 12;
  const q = (document.getElementById("search").value || "").toLowerCase().trim();
  const total = ROOT.value || 1;
  const baseVal = focusNode.value || 1;

  let rects = [];
  function walk(node, x0, w, level) {{
    const y = 6 + level * (rowH + 2);
    const match = q && node.name.toLowerCase().includes(q);
    const fill = match ? "#ef4444" : colorFor(node.name);
    const pctTotal = ((node.value / total) * 100).toFixed(2);
    const pctView = ((node.value / baseVal) * 100).toFixed(1);
    rects.push({{node, x: x0, y, w, fill, pctTotal, pctView}});
    if (!node.children) return;
    let cx = x0;
    for (const ch of node.children) {{
      const cw = (ch.value / baseVal) * W;
      if (cw >= 1.0) walk(ch, cx, cw, level + 1);
      cx += cw;
    }}
  }}
  walk(focusNode, 8, W, 0);

  const svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("width", W + 16);
  svg.setAttribute("height", H);

  for (const r of rects) {{
    const g = document.createElementNS(svgNS, "g");
    const rect = document.createElementNS(svgNS, "rect");
    rect.setAttribute("x", r.x);
    rect.setAttribute("y", r.y);
    rect.setAttribute("width", Math.max(1, r.w - 1));
    rect.setAttribute("height", rowH);
    rect.setAttribute("rx", 3);
    rect.setAttribute("fill", r.fill);
    rect.setAttribute("class", "frame");
    const msg = `${{r.node.name}} — ${{r.node.value.toLocaleString()}} ${{UNIT}} (${{r.pctTotal}}% of run, ${{r.pctView}}% of zoom)`;
    rect.addEventListener("mouseenter", () => {{ document.getElementById("details").textContent = msg; }});
    rect.addEventListener("click", () => {{ focusNode = r.node; render(); }});
    g.appendChild(rect);

    if (r.w > 52) {{
      const txt = document.createElementNS(svgNS, "text");
      txt.setAttribute("x", r.x + 5);
      txt.setAttribute("y", r.y + 16);
      txt.setAttribute("class", "label");
      const maxChars = Math.floor((r.w - 10) / 6.8);
      const label = `${{r.node.name}} (${{r.pctTotal}}%)`;
      txt.textContent = label.length > maxChars ? label.slice(0, Math.max(3, maxChars - 1)) + "…" : label;
      g.appendChild(txt);
    }}
    svg.appendChild(g);
  }}
  container.innerHTML = "";
  container.appendChild(svg);
}}
window.addEventListener("resize", render);
render();
</script>
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(doc)


def main():
    ap = argparse.ArgumentParser(description="Generate AI token & latency flame graphs for OaTTT runs.")
    ap.add_argument("--run", type=str, help="Path to a single run directory (e.g. runs/mfull_oattt_stream)")
    ap.add_argument("--all", action="store_true", help="Profile all run directories under runs/")
    args = ap.parse_args()

    targets = []
    if args.all:
        targets = sorted(d for d in glob.glob("runs/*") if os.path.isdir(d))
    elif args.run:
        targets = [args.run]
    else:
        ap.error("Specify --run <run_dir> or --all")

    summaries = []
    for d in targets:
        res = profile_run(d)
        if res is not None:
            summaries.append(res)
            wd = res["waste_diagnostics"]
            print(
                f"[profiled] {res['run_name']:32s} | tasks={res['n_tasks']:3d} | "
                f"tokens={res['grand_total_tokens']:10,d} ({res['tokens_per_task']:7,d}/task) | "
                f"teacher_oh={wd['teacher_credit_overhead_pct']:5.1f}% | "
                f"est_save={wd['projected_token_savings_pct']:5.1f}%"
            )

    if args.all and summaries:
        os.makedirs("runs", exist_ok=True)
        with open("runs/token_comparison.json", "w", encoding="utf-8") as f:
            json.dump(summaries, f, indent=2)
        print(f"\nWrote cross-run token comparison ({len(summaries)} runs) to runs/token_comparison.json")


if __name__ == "__main__":
    main()
