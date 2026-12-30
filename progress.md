# OaTTT Project Progress Tracker

**Paper Title:** *Safe Step-Level Credit Assignment for Single-Attempt Online Test-Time Training of Long-Horizon Agents*\
**Target Venues:** NeurIPS / ICML / ICLR / COLM Main Track (Tier B) + Fast-Track PhD-Committee arXiv Preprint (Tier A)\
**Last Updated:** 2026-12-31\
**Unit Test Status:** `61 / 61 passing` (`pytest -q`, Windows & WSL2)

> **Rule Reminder (`AGENTS.md`):** Update this file and [`docs/RUNS_ARCHIVE.md`](docs/RUNS_ARCHIVE.md)—and run `python scripts/profile_flamegraph.py --run <run_dir>`—immediately after **every** experimental run, including negative results.

---

## 1. Documentation Map

| Document | Purpose |
| :--- | :--- |
| [`oattt-implementation-plan.md`](oattt-implementation-plan.md) | Top-tier conference experimental roadmap, decision gates, and scope additions/removals |
| [`progress.md`](progress.md) | Live status dashboard, milestone checklist, current empirical scoreboard, and active blockers |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Complete technical walkthrough of `oattt/`, mathematical formulation, and code-vs-paper reconciliation |
| [`docs/RUNS_ARCHIVE.md`](docs/RUNS_ARCHIVE.md) | Complete forensic ledger of all 13 retrieved runs (`runs/*`) + Negative Results Registry |
| [`docs/TOKEN_OPTIMIZATION_AND_PROFILING.md`](docs/TOKEN_OPTIMIZATION_AND_PROFILING.md) | Token/latency flame graph guide (external MCPs/repos + built-in profiler) & token-saving optimizations |
| [`docs/RIGOR_AUDIT.md`](docs/RIGOR_AUDIT.md) | 8-point NeurIPS/ICML/ICLR mathematical, experimental-control, and statistical rigor audit & fixes |
| [`AGENTS.md`](AGENTS.md) | Always-on workspace rules enforcing post-run updates, oracle isolation, and token frugality |

---

## 2. Milestone Status Overview

| Milestone | Title | Status | Progress | Blocking / Next Action |
| :--- | :--- | :--- | :--- | :--- |
| **M0** | Forensic Audit of Existing ALFWorld Pilot & 13 Runs | **DONE** | 100% | All 13 runs retrieved, profiled, and archived |
| **M0.5** | Code Alignment, Token Optimizations & 1-Seed Matched NF4 Gate | **GATE TRIGGERED** | 95% | All 5 matched NF4 runs complete (`B0` 56.7% > `B1` 53.3% > `REINF`/`KLSD` 50.0% > `B2` 46.7% > `Exec-NLL` 40.0%); fix 3 diagnosed causes (`NR-11`/`NR-12`) before multi-seed scaling |
| **M1** | In-Context Memory Baseline (`b1_reflection`) & Crossover Curve | **PENDING** | 25% | `ReflectionMemory` implemented; run $N=150\text{--}200$ crossover + `eval_zero_hint.py` |
| **M2** | Leave-One-Out Ablations & Ruthless Simplification | **PENDING** | 15% | Configs ready; execute matched `hf_peft` ablation table |
| **M3** | 3-Seed Permutations, Non-Stationarity & Collateral Damage | **PENDING** | 10% | Build `eval_collateral_damage.py` (GSM8K/IFEval) + 3-seed stream runs |
| **M4** | InterCode Bash, Anchor Sparsity & Variance-Reduction Law | **PENDING** | 0% | Implement `intercode_bash_env.py` + structural CLI state abstraction |
| **M5** | Top-Tier Push: Modern Benchmark (Terminal-Bench/AppWorld) + 2nd Backbone | **PENDING** | 0% | RunPod burst after M1–M4 lock |
| **M6** | Paper Overhaul (NeurIPS/ICLR LaTeX), Failure Analysis & Reproduction | **PENDING** | 20% | Figures 1–5 scripts exist; purge legacy draft placeholder numbers |

---

## 3. Current Ground-Truth Empirical Scoreboard (Retrieved from `runs/`)

### A. Main 30-Task ALFWorld Stream Runs (`order_seed=0`, `seed=0`, `Qwen3-4B`)

| Run Directory | Method | Backend (Quant) | TSR (%) | AUAC (%) | 1st $\rightarrow$ 2nd Half | Steps (All / Succ) | Invalid (%) | State-Unchanged (%) | Tokens (Total / Task) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `runs/b0_frozen_t0_hf_s0_n30` | **`B0` Frozen (`temp=0.0` Greedy)** | `hf_peft` (4-bit NF4) | **46.67%** (14/30) | **31.81%** | **33.3% $\rightarrow$ 60.0%** | 35.93 / 19.86 | 13.17% | 52.97% | 1,133,648 (37,788) |
| `runs/b0_frozen_hf_s0_n30` | `B0` Frozen (`temp=0.7` Sampled) | `hf_peft` (4-bit NF4) | 56.67% (17/30) | 41.93% | 53.3% $\rightarrow$ 60.0% | 33.13 / 20.24 | 15.59% | 54.33% | 1,037,047 (34,568) |
| `runs/b1_retrieved_hf_s0_n30` | `B1b` BM25 Retrieved Memory | `hf_peft` (4-bit NF4) | 53.33% (16/30) | **51.15%** | **60.0% $\rightarrow$ 46.7%** | **30.57** / **13.56** | **8.18%** | 56.38% | 1,115,486 (37,183) |
| `runs/b2_reinforce_hf_s0_n30` | `B2b` Online REINFORCE (`kl=0.1`) | `hf_peft` (4-bit NF4) | 50.00% (15/30) | 39.08% | 46.7% $\rightarrow$ 53.3% | 33.47 / 16.93 | 13.15% | 53.80% | 2,891,975 (96,399) |
| `runs/mfull_oattt_stream` | `M-Full` Legacy (`SelfTeacher`, `loss=kl_sd`) | `hf_peft` (4-bit NF4) | 50.00% (15/30) | 34.90% | 40.0% $\rightarrow$ **60.0%** | 33.20 / 16.40 | 12.15% | **44.58%** | 2,895,471 (96,516) |
| `runs/b2_sft_stream` | `B2a` Episode-Gate SFT (`loss=nll`) | `hf_peft` (4-bit NF4) | 46.67% (14/30) | 30.73% | 33.3% $\rightarrow$ **60.0%** | 36.23 / 20.50 | 13.98% | 51.89% | 1,105,264 (36,842) |
| `runs/mfull_exec_hf_s0_n30` | `M-Full Exec v1` (`loss=nll`, `kl=0.1`) | `hf_peft` (4-bit NF4) | 40.00% (12/30) | 28.57% | 33.3% $\rightarrow$ 46.7% | 37.10 / 17.75 | 13.66% | 53.91% | 1,647,154 (54,905) |
| `runs/mfull_exec_v2_hf_s0_n30` | `M-Full Exec v2` (`kl_sd`, `lr=3e-6`, Attn-LoRA, hindsight empty-prune) | `hf_peft` (4-bit NF4) | 40.00% (12/30) | 29.65% | 33.3% $\rightarrow$ 46.7% | 35.47 / 13.67 | 12.69% | 54.70% | **1,331,511 (44,384)** |
| `runs/mfull_exec_v3_hf_s0_n30` | `M-Full Exec v3` (`action_only`, epistemic-safe, `min_turn_kl=0.05`) | `hf_peft` (4-bit NF4) | 36.67% (11/30) | 26.09% | 26.7% $\rightarrow$ 46.7% | 36.57 / **13.36** | **12.03%** | 53.97% | 1,457,497 (48,583) |
| `runs/b0_frozen_stream` | `B0` Frozen *(Diagnostic Only)* | `openai_server` (GGUF)* | 43.33% (13/30) | 36.14% | 40.0% $\rightarrow$ 46.7% | 33.67 / 12.31 | 8.71% | 51.78% | 837,807 (27,927) |

*\*Milestone 0.5 Decision Gate Triggered (`NR-8` through `NR-12` in `docs/RUNS_ARCHIVE.md`):*
1. **Token burn fixed:** `mfull_exec_hf_s0_n30` cut total token burn by **-43.1%** (`2.90M -> 1.65M`, **0.0% teacher overhead**) and ran with zero OOMs (`4.10 GiB` peak VRAM).
2. **Why `mfull_exec v1` dropped to `40.0%` (`NR-11`) & all `lr=1e-5` runs lagged `B0_NF4` (`56.7%`, `NR-12`):**
   - `ExecRedundancy` only pruned empty drawers on `traj.success == 1` (`if traj.success:`), and `ExecPivot` counted opening any non-empty distractor shelf (`pencil 1` instead of `cellphone`) or picking up the wrong item (`take spoon 1` when goal was `plate` on Task 4!) as a valid subgoal—feeding 16 polluted failed prefixes into **hard one-hot `loss: nll`**.
   - Hard one-hot `loss: nll` at `lr = 1e-5` overfit lexically to specific object nouns (after reinforcing `take handtowel 1` on failed Task 8, the model grabbed `towel 1` when asked for `cloth` on Task 11, failing a 7-step task that `B0` and soft full-vocab `loss: kl_sd` solved in 7 steps!).

### B. Held-Out Order Transfer Check (`runs/backward_transfer/summary.json`, `N=10`, `seed=1, order_seed=2`, `hf_peft`)

| Policy Checkpoint | TSR (%) | Mean Steps | Invalid Actions (%) | Delta vs. $\theta_0$ |
| :--- | :---: | :---: | :---: | :---: |
| Base ($\theta_0$, adapter disabled) | 50.0% (5/10) | 33.30 | 13.81% (46/333) | --- |
| `B2` Final Adapter (`b2_sft_stream`) | **60.0%** (6/10) | **27.90** | 17.92% (50/279) | +10.0% TSR (+4.11% invalids) |
| `M-Full` Final Adapter (`mfull_oattt_stream`) | **60.0%** (6/10) | 31.00 | **15.81%** (49/310) | +10.0% TSR (+2.00% invalids) |

### C. Phase 1 Structural Pilot (`runs/pilot_h_test`, `N=20`, Oracle + SelfTeacher)
- **Cross-Task Anchor Hit Rate ($m=3$):** **90.64%** ($m=2$: 93.13%, $m=5$: 88.01%) — **Strong Positive** (4.5$\times$ above 20% decision gate).
- **Redundant Turn Rate in Successes ($\Delta C \ge 0$):** **55.45%** (56/101 turns); SelfTeacher redundancy judge Recall = **100.0%**, Precision = **62.9%**, F1 = **77.2%**.
- **Sampled `SelfTeacher` Pivot Accuracy (`k=5` without server logprobs):** **0.0% exact**, **0.0% $\hat{t} \le t^\star$** (**Important Negative Result** — motivated zero-token execution-grounded pivot detection and single-pass `hf_peft` logprob scoring).

---

## 4. Key Negative Results & Forensic Bugs Caught So Far

1. **[Negative Result] Unhinted 4B Model Collapses on ALFWorld Domain Syntax (`smoke_openai_server_1794203126`):** Without task-agnostic environment verb rules (`rules_hint: false`), frozen `Qwen3-4B` achieved **5.0% TSR (1/20)** and **91.22% state-unchanged turns** (e.g., repeatedly trying `heat mug with stoveburner` instead of `microwave`). Adding fixed task-agnostic `RULES_HINT` raised frozen TSR to **43.3–50.0%**.
2. **[Negative Result] Sample-Fallback `SelfTeacher` Fails Pivot Localization (`pilot_h_test`):** When a server lacks `logprobs`, `k=5` sampling across $T=50$ turn options produces near-uniform Laplace-smoothed weights (`p ≈ 0.01/turn`), pushing cumulative cut $q=0.3$ to turn ~25 regardless of where failure occurred (`0.0%` exact $t^\star$).
3. **[Negative Result] Uniform Episode-Gated SFT (`B2`) Causes Early-Stream Performance Dip & Detour Bloat (`b2_sft_stream`):** `B2` AUAC dropped to **30.73%** (below frozen `B0`'s **36.14%**) and mean steps per completed task jumped **+66.5%** (`12.31` $\rightarrow$ `20.50`) because 55.4% of turns in successful episodes are non-progress detours that uniform SFT reinforces.
4. **[Negative Bottleneck] `SelfTeacher` $O(T)$ Full-Transcript Scoring Burned 56.9% of All Tokens & 27.3% of Runtime (`mfull_oattt_stream`):** Running $T$ teacher forward passes per task took **3,166.6s** (52.8 min) across just 30 tasks—nearly $2\times$ longer than LoRA backprop itself (**1,662.8s**)—and burned **1,648,370 extra teacher tokens** out of 2,895,471 total run tokens (`56.9%`). Replaced by zero-token execution-grounded modules (`exec_redundancy`, `exec_pivot`) in `configs/method/mfull_exec.yaml`, cutting total stream token burn by **60.5%** (~1.75M tokens saved per 30 tasks).
5. **[Code Bug Caught] `stream_anchor` Was Inactive in `mfull.yaml`:** Multiplicative `Chain` multiplied `prefix_rescue` weights by `stream_anchor`'s $v=0$ fallback on failed episodes; fixed via `oattt_routed` composition (`oattt/credit/routed.py`).
6. **[Code Bug Caught] `eval_backward_transfer.py` Seed Mismatch:** Evaluated `seed=1, order_seed=2` instead of `seed=0, order_seed=0` tasks `0..9`; documented honestly as held-out order transfer and updated script to support both true early-stream replay and held-out evaluation.
7. **[Paper Draft Bug Caught] Legacy Placeholder Numbers in `paper_updated.txt`:** `paper_updated.txt` mixed unrun placeholder tables (`N=300` ALFWorld 78.4%, `N=150` InterCode 73.3% on `Qwen2.5-7B`) with real 30-task `Qwen3-4B` tables (Tables V–VI). Flagged for complete replacement from verified `runs/` logs in Milestone 6.

---

## 5. Detailed Action Checklist

### Milestone 0.5: Code Alignment & Token Optimization
- [x] Retrieve and audit all historical and matched NF4 runs (`18` runs archived in `docs/RUNS_ARCHIVE.md`)
- [x] Implement `mfull_exec_v3` (`action_only: true`, epistemic-safe POMDP exploration filter, high-KL divergence gate `min_turn_kl: 0.05`)
- [x] Run 30-task `hf_peft` verification of `mfull_exec_v3` (`NR-14`: repaired `open` exploration, `-34.0%` steps on success, `443s` total update time, and exposed `temperature=0.7` PRNG desynchronization noise on $G=1$ single-seed runs)
- [ ] Run deterministic greedy (`llm.temperature=0.0`) $G=1$ matched ladder (`b0_frozen_t0` vs. `b1_retrieved_t0` vs. `mfull_exec_v3_t0` via `bash scripts/run_deterministic_t0_s0.sh 30 Qwen/Qwen3-4B`), then scale to `Qwen2.5-7B-Instruct` / `Qwen3-8B`

### Milestone 1: In-Context Memory Crossover
- [ ] Run `b1_reflection` (`hf_peft`, `N=150`) vs. `mfull_exec` (`N=150`) and generate side-by-side token flame graphs
- [ ] Implement and run `scripts/eval_zero_hint.py` (50 `valid_unseen` tasks, zero prompt hints)

### Milestone 2–6: Ablations, Rigor, Bash & Main-Track Scaling
- [ ] Run 7-row leave-one-out ablation matrix on ALFWorld (`hf_peft`)
- [ ] Run 3-seed task orderings (`order_seed = 0, 1, 2`) + non-stationary category-blocked stream
- [ ] Implement `scripts/eval_collateral_damage.py` (GSM8K + IFEval + `valid_unseen`)
- [ ] Implement `oattt/envs/intercode_bash_env.py` + state-abstraction sparsity study + anchor variance law plot
- [ ] Integrate Terminal-Bench or AppWorld + 2nd backbone (`Qwen3-8B` / `Llama-3.1-8B-Instruct`)
- [ ] Overhaul LaTeX manuscript into NeurIPS/ICLR template with 100% script-generated tables & mechanistic error analysis
