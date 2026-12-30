# OaTTT System Architecture & Codebase Guide

This document explains how the **OaTTT** (*Safe Step-Level Credit Assignment for Single-Attempt Online Test-Time Training of Long-Horizon Agents*) codebase works end-to-end, how its mathematical formulation maps to Python modules, and how the Milestone 0.5 fixes reconcile the original paper draft with the live code.

---

## 1. Problem Setting: Single-Attempt Online Deployment ($G = 1$)

An LLM agent interacts with an ordered stream of tasks $\{T_1, T_2, \dots, T_N\}$.
- **Single-Attempt Constraint ($G = 1$):** For each task $T_i$, the agent executes **one** trajectory $\tau_i = (o_0, a_0, o_1, a_1, \dots, o_{H_i})$ up to step budget $H_{\max} = 50$, with **no environment reset, no MCTS branching, and no multi-rollout group baseline** (unlike PPO, GRPO, or GiGPO).
- **Sparse Outcome Feedback:** At episode termination, the environment returns binary task completion $v_i \in \{0, 1\}$, alongside observable per-turn execution signals (whether action $a_t$ was admissible/accepted and the next text observation $o_{t+1}$).
- **Online Parameter Update:** Immediately after task $T_i$, OaTTT assigns step weights $w_t \ge 0$ to each turn $t \in \{0, \dots, H_i - 1\}$, takes $K$ (1–2) AdamW gradient steps on a lightweight LoRA adapter $\Delta\theta = B A$ attached to the frozen 4-bit NF4 base LLM $\theta_0$, and carries the updated weights $\theta_{i+1}$ forward to task $T_{i+1}$.

```mermaid
flowchart LR
    T["Task T_i (G=1)"] --> P["ReAct / Act Policy (Base LLM + LoRA)"]
    P -->|"Trajectory tau_i + v in {0,1}"| C["Credit Engine (oattt/credit/)"]
    A[("Cross-Task Anchor Cache")] <-->|"State Key Lookup & Update"| C
    C -->|"Turn Weights w_t"| D["Online LoRA Trainer (kl_sd / nll + kl_to_base)"]
    D -->|"Updated Adapter theta_{i+1}"| P
    P -.->|"Eval-Only Cost-to-Go"| O["ALFWorld Oracle (Never Imported by Credit)"]
```

---

## 2. Directory & Module Map

| Module / Path | Responsibility | Key Classes / Functions |
| :--- | :--- | :--- |
| `configs/base.yaml` | Root hyperparameter defaults (LLM, LoRA, agent prompt, credit, trainer, stream) | Merged via `oattt.utils.config.load_config` |
| `configs/alfworld_pilot.yaml` | ALFWorld split, coarse state abstraction, eval-only oracle settings, pre-registered pilot gates | Inherits `base.yaml` + `?server_check.yaml` |
| `configs/method/*.yaml` | Method definitions (`b0`–`b4`, `m1`–`m3`, `mfull`, `mfull_exec`) | Every method = `CreditModule` + `train` loss config |
| `oattt/llm/` | Unified `LLMBackend` protocol across inference servers and trainable PEFT models | `OpenAIServerBackend` (REST/LM Studio/vLLM), `HFPeftBackend` (4-bit NF4 + LoRA; `teacher()` disables adapter in-place with 0 extra VRAM) |
| `oattt/envs/` | Environment wrappers and method-visible canonical state trackers | `AlfworldEnv`, `AlfworldStateTracker` (SHA-1 hash of `(goal_type, location, holding, opened, modified)`) |
| `oattt/agent/` | Prompt construction, history windowing (`history_k=8`), compact admissible indexing, action parsing | `build_messages`, `run_episode`, `parse_action`, `match_admissible` |
| `oattt/credit/` | Modular turn-level credit assignment (`assign(traj, ctx) -> TurnWeights`) | `EpisodeGate`, `InvalidFilter`, `StreamAnchor`, `PrefixRescue`, `Redundancy`, `ExecRedundancy`, `ExecPivot`, `RoutedCredit` |
| `oattt/teacher/` | Frozen self-teacher (`disable_adapter()`) hindsight queries | `SelfTeacher` (`redundancy_probs`, `pivot_distribution`, `hindsight_note`) |
| `oattt/train/` | Token-exact prompt/completion span encoding, weighted NLL / forward KL self-distillation, KL-to-base penalty | `Trainer`, `token_nll`, `token_kl`, `normalizer` |
| `oattt/oracle/` | **Evaluation-only** deterministic ALFWorld expert cost-to-go $C(s_t)$ and ground-truth failure pivot $t^\star$ | `AlfworldOracle` (guarded by `tests/test_leakage.py`) |
| `oattt/stream/` | Stream orchestration, seeded task permutations, periodic forgetting probes, Reflexion memory (`B1`) | `StreamRunner`, `ReflectionMemory`, `make_stream`, `probe_set` |
| `scripts/` | CLI entrypoints for pilots, streams, evaluation, figures, flame-graph profiling, and doc syncing | `run_stream.py`, `pilot_measure.py`, `profile_flamegraph.py`, `sync_run_docs.py` |

---

## 3. Reconciling Paper Formulation vs. Codebase Implementation

During the Milestone 0 forensic audit, five discrepancies between the early manuscript (`paper_updated.txt`) and the initial Python scaffold were identified and resolved:

### 1. Outcome-Routed Composition (`RoutedCredit`) vs. Multiplicative `Chain`
- **Issue:** `Chain` multiplies weights across modules: $w_t = \prod_m w_t^{(m)}$. Because `StreamAnchor` falls back to $w_t = v = 0$ on unanchored turns of failed episodes ($v = 0$), chaining `StreamAnchor` with `PrefixRescue` multiplied rescued prefix turns by $0$, forcing `configs/method/mfull.yaml` to omit `stream_anchor`.
- **Resolution (`oattt/credit/routed.py`):** `RoutedCredit` routes trajectories by terminal outcome $v$, matching Figure 1 and Algorithm 1 of the paper:
  - **If $v = 1$ (Success):** Combines `stream_anchor` $\times$ `redundancy` (execution-grounded or teacher) $\times$ `invalid_filter`.
  - **If $v = 0$ (Failure):** Applies `prefix_rescue` (execution-grounded or teacher) $\times$ `redundancy` $\times$ `invalid_filter`, optionally weighting anchored prefix states by `stream_anchor` when cluster size $\ge m$ (default baseline weight $1.0$ instead of $v=0$ for $t < t_{\text{cut}}$).

### 2. Zero-Token Execution-Grounded Credit vs. $O(T)$ LLM `SelfTeacher`
- **Issue:** `Redundancy` and `PrefixRescue` originally called `SelfTeacher` $T$ times per episode with the full trajectory transcript—burning **27.3% of total wall-clock time** (`3,167s` across 30 tasks) and **~795k extra teacher prompt tokens**, while failing (`0.0%` exact $t^\star$) on GGUF servers without logprobs.
- **Resolution (`oattt/credit/exec_credit.py`):**
  - `ExecRedundancy` (`exec_redundancy`): Flags turn $t$ as redundant ($w_t = 0$) in **0 LLM tokens** if the canonical environment state did not change (`state_key_t == state_key_{t+1}` or `obs == next_obs`) and `action` is not an information-gathering inspection verb (`look`, `examine`, `inventory`).
  - `ExecPivot` (`exec_pivot`): Cuts failed episodes ($v = 0$) in **0 LLM tokens** at the earliest execution failure or loop stall (first invalid/rejected action, or first repeated `(state_key, action)` cycle after valid progress), preserving the verified prefix $t < t^\star$ when prefix length $\ge \text{min\_prefix}$ (`default=2`).

### 3. Explicit KL-to-Base (`kl_to_base`) & Safe Prefix Hindsight
- **Issue:** `base.yaml` defaulted `train.kl_to_base: 0.0`, relying solely on `loss: kl_sd` (`KL(teacher(hindsight) || student)`), while `hindsight_note()` passed `"FAILED with actions: ..."` to the teacher even for valid rescued prefix turns.
- **Resolution:** `hindsight_note()` now scopes hindsight cleanly for rescued prefixes, and `configs/method/mfull_exec.yaml` supports explicit `kl_to_base > 0` alongside weighted NLL or `kl_sd` so `m_no_kl` is a clean single-knob ablation.

### 4. Backend Parity (`hf_peft` NF4 vs. `openai_server` GGUF)
- `OpenAIServerBackend` talks to LM Studio / vLLM over HTTP (`GGUF` Q4_K_M), while `HFPeftBackend` runs `bitsandbytes` 4-bit `NF4` + `bfloat16` compute in-process. All final benchmark tables must run `B0` and `B1` on `HFPeftBackend` (or matched FP16/NF4 weights) so quantization noise never confounds adaptation gains.

---

## 4. Configuration Inheritance Order

Every command merges YAML dictionaries left-to-right:
```text
configs/base.yaml
  └── configs/server_check.yaml (optional, auto-merged via "?server_check.yaml")
        └── configs/alfworld_pilot.yaml
              └── configs/method/<method>.yaml
                    └── CLI dot-overrides (e.g. stream.n_tasks=150 llm.max_new_tokens=64)
```
Every run saves its exact resolved config (`config.json`), git commit SHA, config SHA-12, and backend fingerprint in `runs/<run_name>/events.jsonl`.
