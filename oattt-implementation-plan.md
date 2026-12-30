# OaTTT Implementation & Experimental Roadmap (Top-Tier Main-Track Edition)

**Project:** *Safe Step-Level Credit Assignment for Single-Attempt Online Test-Time Training of Long-Horizon Agents* (OaTTT)\
**Repo:** `c:\Agentic\project` (`github.com/SA-Naqvi/Agentic`)\
**Target Venues:** NeurIPS / ICML / ICLR / COLM Main Track (with fast-track arXiv PhD-committee preprint at Milestone 4)\
**Compute Context:** Local RTX 3070 Ti Laptop GPU (8 GB VRAM, WSL2 Ubuntu-24.04), University PC (Tailscale), Colab T4, and RunPod serverless bursts (`Qwen/Qwen3-4B` local fast dev; `Qwen/Qwen3-8B` / `Qwen2.5-7B-Instruct` primary main-track backbone).\
**Mandatory Tracking Rule:** Every run—including smoke tests, ablations, and **negative results**—must immediately update `progress.md` and `docs/RUNS_ARCHIVE.md` and generate a token/latency profile (`scripts/profile_flamegraph.py`), as enforced by `AGENTS.md`.

---

## North-Star Research Thesis

Center the entire paper—and every experiment below—on one sharp, reviewer-proof thesis:

> **The Single-Attempt Credit Assignment Problem ($G = 1$):** Standard agentic RL (PPO, GRPO, GiGPO) assumes a resettable simulator where you can sample $G > 1$ rollouts of the *same* task to estimate baselines and step advantages. In real deployment, an agent gets **one attempt per task ($G = 1$)**. Naive online updates collapse from high-variance credit assignment, failed-trajectory contamination, detour reinforcement, and catastrophic forgetting; non-parametric in-context memory avoids forgetting but hits a context-clutter, retrieval-brittleness, and prefill-latency wall on long streams. **OaTTT** compresses single-attempt online experience into constant-size LoRA weights safely and frugally.

### Target Finish Lines

| Tier | Target Venue / Goal | Required Milestones |
| :--- | :--- | :--- |
| **Tier A: PhD-Committee Preprint / Strong Workshop** | arXiv preprint + ICLR/ICML/NeurIPS Workshop | Milestones 0–4 + Milestone 6 |
| **Tier B: Top-Tier Main Track** | NeurIPS / ICML / ICLR / COLM Main Track | Milestones 0–6 (5-seed paired bootstrap CIs, retrieved memory + REINFORCE baselines, modern realistic benchmark, 2nd backbone, and variance-reduction law; see [`docs/RIGOR_AUDIT.md`](docs/RIGOR_AUDIT.md)) |

---

## What Was Added & Removed After Forensic Audit

### Added (Critical Pre-Scaling Fixes & Top-Venue Upgrades)
1. **5 Code-vs-Paper Integrity Blockers (Milestone 0.5):**
   - **Enable `stream_anchor` safely in `mfull.yaml`:** Currently `configs/method/mfull.yaml` omits `stream_anchor` because multiplicative weight chaining sets $w_t = 0$ on unanchored failed episodes, erasing `prefix_rescue`. Add outcome-routed / additive-gated composition so `stream_anchor` scores successful/recurring states while `prefix_rescue` rescues failed prefixes.
   - **Separate `kl_sd` from `kl_to_base` & fix failed-episode hindsight:** Currently `kl_to_base: 0.0` in `base.yaml`, and `hindsight_note()` labels failed episodes `"FAILED with actions: ..."` while distilling rescued prefix actions. Fix prefix hindsight phrasing and explicitly ablate `kl_to_base > 0` vs. `kl_sd`.
   - **Fix `B0` Backend Quantization Mismatch:** `runs/b0_frozen_stream` ran on LM Studio GGUF (`openai_server`) while `b2_sft_stream` and `mfull_oattt_stream` ran on bitsandbytes 4-bit NF4 (`hf_peft`). Re-run `B0` and `B1` on `hf_peft` for apples-to-apples tables.
   - **Fix `eval_backward_transfer.py` Seed Mismatch:** Previously evaluated `seed=1, order_seed=2` (10 unseen-order tasks) instead of re-evaluating early stream tasks `T_0..T_{29}` from `order_seed=0`. Split cleanly into *True Backward Transfer* (early stream tasks) and *Held-Out Forward Transfer* (`valid_unseen`, $N \ge 50$).
   - **Zero-Token Execution-Grounded Credit vs. $O(T)$ LLM Self-Teacher:** In `runs/mfull_oattt_stream`, `SelfTeacher` ran $T$ full-transcript forward passes per episode—consuming **27.3% of wall-clock time (3,167s on 30 tasks)** and **0.0% exact $t^\star$ accuracy on GGUF** in `pilot_h_test`. Implement deterministic execution-grounded state-invariance (`state_key` invariance + invalid action pivot) alongside single-pass batched teacher scoring.
2. **Token & Latency Flame Graphs + Frugal Token Optimizations (Milestone 0.5):** Built-in `scripts/profile_flamegraph.py` (HTML interactive flame graph + Speedscope `.folded` stacks) plus concrete token savers (`max_new_tokens: 64`, compact admissible action IDs, zero-token execution credit).
3. **Transferable Scientific Law / Variance Proposition (Milestone 4.5):** Formal + empirical characterization of step-advantage variance $\mathrm{Var}[\widehat{A}_t]$ as a function of cross-task state-recurrence density $\rho$ across structured (ALFWorld, $\rho = 90.6\%$) vs. open-ended CLI states (InterCode Bash / Terminal-Bench).

### Removed (GPU-Wasting / Reviewer-Weak Scope)
1. **Removed WebShop (`oattt/envs/webshop_env.py` stub):** Saturated 2022 e-commerce toy benchmark; replaced completely by InterCode Bash (Milestone 4) + one modern 2025–2027 agent benchmark (Terminal-Bench or AppWorld in Milestone 5).
2. **Removed Multi-Paraphrase Teacher Hint Corrections (`correction: true, n_hint_paraphrases: 3`):** Already failed the pre-registered `pilot_h_test` gate (`t_hat <= t*` rate `0.00 < 0.60`) and triples teacher inference tokens. Lock prefix-only rescue + negative pivot weight.
3. **Removed Duplicate `oattt/baselines/memory_agent.py` Rewrite:** Reuse and upgrade the already-implemented `oattt/stream/memory.py` (`ReflectionMemory`) and `configs/method/b1_reflection.yaml`.
4. **Purged Unverified Placeholder Numbers in `paper_updated.txt`:** All legacy course-draft placeholder numbers (`N=300` 78.4%, `N=150` 73.3% on `Qwen2.5-7B-Instruct`) are quarantined until replaced 1-for-1 by reproducible JSONL logs in `runs/`.

---

## Milestone 0: Forensic Audit of Existing 30-Task Pilot (COMPLETED — 0 GPU Hours)

**Status:** Completed (see `progress.md` and `docs/RUNS_ARCHIVE.md` for full 13-run telemetry).

### Key Empirical Findings Already Established on `Qwen3-4B` ($N = 30$)
* **Stream TSR & Step Efficiency:** `b0_frozen` (GGUF): **43.33%** (12.31 steps on success) $\rightarrow$ `b2_sft` (NF4): **46.67%** (20.50 steps on success; **+66.5% detour bloat**, early-stream AUAC dip to **30.73%**) $\rightarrow$ `mfull_oattt` (NF4, without `stream_anchor`): **50.00%** (16.40 steps on success; **-20.0% detour reduction** vs. `b2`, AUAC **34.90%**, state-unchanged turns reduced from **51.89%** to **44.58%**).
* **Pilot Structural Validation (`pilot_h_test`, $N = 20$):** Cross-task anchor hit rate at $m = 3$ is **90.64%** ($\gg 20\%$ threshold); redundant turn rate in successful trajectories is **55.45%** (judge recall **100.0%**, F1 **77.2%**); sample-fallback `SelfTeacher` pivot localization hit **0.0% exact accuracy** (valuable negative result motivating execution-grounded / single-pass logprob pivot detection).

---

## Milestone 0.5: Code Alignment, Token Optimization & Profiling Harness (1–2 GPU Hours)

**Goal:** Fix all 5 architectural/evaluation bugs and cut per-episode token & wall-clock burn by 40–60% *before* scaling from $N = 30$ to $N = 150\text{--}300$.

### Concrete Tasks
1. **Fix `CreditModule` Composition (`oattt/credit/`):** Add a `routed` / `oattt_full` credit combiner so `stream_anchor` provides step advantages on successful episodes (and anchored prefix steps) without zeroing out `prefix_rescue` on failed episodes. Update `configs/method/mfull.yaml` so all 4 components are genuinely active.
2. **Implement Two-Tier Zero-Token Execution-Grounded Credit (`oattt/credit/exec_credit.py`):**
   * *Tier (a) Universal execution signals (`exec_noop`, `fine_state_key`, `is_inspect`):* Available across ALFWorld, InterCode Bash, and Terminal-Bench; avoids coarse `state_key` collisions (**50.0% in-sample safe-cut sanity check** with `require_subgoal: false`).
   * *Tier (b) Optional domain milestone hooks (`subgoal_achieved`, `empty_container`):* Used in structured environments (`require_subgoal: true`, **60.0% in-sample sanity check** on `pilot_h_test`; must re-verify out-of-sample on unseen-seed `hf_peft` `b0_frozen` failures, and ablate `require_subgoal: false` before Bash).
   * *1-step bootstrapped TD progress weighting on rescued prefixes:* Use $\widehat{A}_t^{\text{TD}} = \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ mapped to strictly non-negative weights $\in [0, 1]$ (motivated by potential differences, without claiming Ng et al. static-MDP invariance) instead of polluting `StreamAnchor` with terminal $R_t = 0$.
3. **De-Confounded Prompt & Token Optimizations + Exact BPE Flame Graphs:**
   * Keep canonical `configs/method/mfull_exec.yaml` **100% prompt-matched** (`history_k: 8`, `compact_admissible: false`, `compress_history: false`) to `B0–B3` so zero prompt changes confound main-table gains.
   * Evaluate token-compressed prompts (`max_new_tokens: 64`, `compact_admissible: true`, `compress_history: true`, `history_k: 6`) in a paired systems ablation (`b0_compact.yaml` vs. `mfull_exec_compact.yaml`).
   * Log exact `prompt_tokens`, `completion_tokens`, `peak_vram_mb`, and phase latencies per task, and run `scripts/profile_flamegraph.py` (with cached HF `AutoTokenizer` exact BPE mode) after every run.
4. **Fix `scripts/eval_backward_transfer.py` & Re-run `B0` on `hf_peft`:** Verify `B0` on `hf_peft` (`N = 30`) so quantization matches `B2` and `OaTTT` identically.

### Decision Gate
* **Pass condition:** All unit tests pass (`pytest -q`), `mfull` wall-clock per task drops by $\ge 35\%$, token flame graph confirms zero wasted teacher loops, and `mfull` with `stream_anchor` active beats `b0_hf_peft` and `b2_sft` on the 30-task calibration slice.

---

## Milestone 1: In-Context Memory Baseline & Crossover Experiment (`b1_memory_stream`)

**Goal:** Win the existential fight against non-parametric memory: prove a **structural crossover regime** where OaTTT's constant-size LoRA updates overtake growing prompt memory in accuracy, token cost, and prefill latency.

### Concrete Tasks
1. **Upgrade `oattt/stream/memory.py` (`ReflectionMemory` — Two Strong Baselines):** Support both (a) `b1_reflection.yaml` (FIFO per-type sliding buffer, `max_per_type=5`) and (b) `b1_retrieved.yaml` (**TF-IDF / BM25 top-$k$ similarity-retrieved episodic memory** across all prior tasks, preempting "weak memory strawman" critiques).
2. **Long-Stream Scaling (`N = 150`–`200` tasks on ALFWorld) + Trajectory REINFORCE Baseline:** Run `b0_frozen`, `b1_reflection`, `b1_retrieved`, `b2_episode_gate` (filtered SFT), `b2_reinforce` (online trajectory-level REINFORCE $w_t = v - \bar{v}$ with bounded unlikelihood), and `mfull_exec` on the identical `hf_peft` backbone and task permutations.
3. **Skill Internalization Eval (`scripts/eval_zero_hint.py`):** Evaluate the post-stream `mfull_exec` LoRA checkpoint on 50 `valid_unseen` tasks with a **clean zero-memory prompt** vs. `b0_frozen` and `b1_retrieved` (with and without its memory buffer).
4. **Dual Crossover & Flame Graph Comparison:** Plot rolling TSR against **both** (a) per-task Inference Prefill Tokens and (b) **Cumulative Total GPU Wall-Clock Seconds (Rollout + LoRA Backprop / Reflection Generation)** across $t = 1 \dots N$, paired with side-by-side token flame graphs.

### Decision Gate
* **If OaTTT overtakes `b1_reflection` on longer streams (or matches TSR at $\ge 2\times$ lower inference token/latency cost and wins zero-hint eval):** Lock as **Figure 2** of the paper.
* **If `b1_reflection` wins pure TSR across 200 tasks:** Test **Hybrid (`OaTTT + top-2 memory`)** vs. large `b1_reflection`. If hybrid wins at fraction of token cost, frame paper honestly around *"Parametric Memory Distillation: Breaking the Agentic Context-Scaling Wall."*

---

## Milestone 2: Leave-One-Out Ablations & Ruthless Simplification

**Goal:** Tie every component of OaTTT to a distinct, measurable failure mode of single-attempt online RL—or cut any component that does not earn its complexity.

### Concrete Ablation Matrix (ALFWorld, `hf_peft`, Matched Stream)

| Config / Run | Component Removed / Changed | Failure Mode Tested | Primary Diagnostic Metric |
| :--- | :--- | :--- | :--- |
| `mfull_exec` | None (Full OaTTT: Eq. 6 `nll` + `kl_to_base: 0.10`) | Prompt-matched reference | TSR, AUAC, Steps/Succ, Tokens/Task |
| `m_no_kl` | Single-scalar toggle: `kl_to_base: 0.10 -> 0.0` | Policy drift & catastrophic forgetting | Backward transfer drop & `adapter_delta_norm` divergence |
| `m_klsd` | Objective swap: `loss: kl_sd` (ASCENT hindsight KL) | Hindsight distillation vs. Eq. 6 AWR+KL | TSR, update latency, teacher token cost |
| `m_no_inv` | Remove state-invariance filter | Detour & no-op loop reinforcement | `state_unchanged_turns` (%) & mean steps per success |
| `m_no_pivot_drop` | Discard failed episodes ($w_t=0$ if $r=0$) | Sample starvation under $G=1$ | Early-stream AUAC & gradient utilization (%) |
| `m_no_pivot_naive` | Train uniformly on failed episodes | Failed-trajectory contamination | Negative transfer / invalid action spike (%) |
| `m_no_anchor` | Remove `stream_anchor` | High-variance episode-level credit | Step-weight SNR / TSR delta |
| `m_llm_vs_exec` | LLM `SelfTeacher` vs. Execution-Grounded credit | Teacher bias & $O(T)$ token overhead | Credit F1 vs. Oracle + total token burn (Flame Graph) |

### Decision Gate
* **Keep rule:** Keep a component in the main algorithm **only** if removing it degrades TSR by $\ge 2\%$ OR degrades its target safety/efficiency metric by $\ge 15\%$.
* **Cut rule:** Any component below threshold is cut from Algorithm 1 and reported transparently as a negative ablation finding in Section 5 / Appendix.

---

## Milestone 3: Multi-Seed Rigor, Non-Stationarity & Collateral Damage

**Goal:** Make online numbers reviewer-proof and prove OaTTT does not buy environment gains by wrecking general reasoning.

### Concrete Tasks
1. **Tiered Seed Budget & Paired Non-Parametric Statistics:** Run **5 random task-order seeds (`order_seed = 0..4`)** strictly on the **5-method core headline ladder** (`b0_frozen`, `b1_retrieved`, `b2_episode_gate`, `b2_reinforce`, `mfull_exec`), and **3 seeds (`order_seed = 0..2`)** on leave-one-out ablations (`m_no_*`, `m_klsd`) and compact systems pairs (`b0_compact`, `mfull_exec_compact`) to protect GPU budget. Report `mean ± std`, **Interquartile Mean (IQM)**, **stratified bootstrap 95% CIs** (*Agarwal et al., NeurIPS 2021*), and **paired McNemar's test** across matched tasks.
2. **Non-Stationary Category-Switch Stress Test (`configs/alfworld_nonstationary.yaml`):** Stream tasks blocked sequentially by family (`pick_and_place` $\rightarrow$ `clean` $\rightarrow$ `heat` $\rightarrow$ `cool` $\rightarrow$ `examine` $\rightarrow$ `pick_two`). Measure per-block backward retention on periodic probe sets.
3. **Collateral Damage Eval (`scripts/eval_collateral_damage.py`):** Evaluate frozen base $\theta_0$, post-stream `b2_episode_gate`, `m_no_kl`, and post-stream `mfull_oattt` on:
   * **GSM8K** (200-problem deterministic subset — math reasoning retention),
   * **IFEval** (instruction/format adherence retention),
   * **ALFWorld `valid_unseen`** (out-of-distribution household rooms).

### Decision Gate
* **Pass condition:** OaTTT retains $\ge 98\text{--}99\%$ of base GSM8K/IFEval accuracy while `m_no_kl` / `b2` show measurable drift or formatting degradation. If OaTTT drops $>3\%$ on GSM8K/IFEval, increase `kl_to_base` ($\beta \in \{0.05, 0.1, 0.2\}$) or restrict LoRA to attention projections (`q_proj, v_proj`).

---

## Milestone 4: InterCode Bash, Anchor Sparsity & Variance-Reduction Law

**Goal:** Prove OaTTT generalizes from structured text states to noisy shell execution—and deliver a **transferable scientific insight** on state-recurrence density.

### Concrete Tasks
1. **Implement `oattt/envs/intercode_bash_env.py` + `configs/intercode_bash.yaml`:** Docker/WSL2-sandboxed Bash execution returning `(stdout, stderr, exit_code)` with unit tests (`tests/test_intercode_env.py`).
2. **Structural State Abstraction for CLI:** Compare exact output hashing vs. structural CLI state signature `(last_cmd_verb, exit_code_bucket, cwd_depth, file_delta_signature)` vs. lightweight frozen embedding clustering.
3. **Run 4-Way Baseline Ladder (`N = 150`, 3 seeds):** `b0_frozen`, `b1_reflection`, `b2_episode_gate`, `mfull_oattt`.
4. **Transferable Empirical & Theoretical Law (`scripts/analyze_anchor_variance.py`):**
   * Derive and empirically verify the variance-reduction ratio $\mathrm{Var}[\widehat{A}_{\text{anchor}}] / \mathrm{Var}[\widehat{A}_{\text{ep}}]$ as a function of anchor hit rate $\rho$ and minimum cluster size $m$.
   * Plot credit variance and TSR gain vs. $\rho$ across ALFWorld ($\rho \approx 91\%$) and InterCode Bash (exact vs. structural abstraction).

---

## Milestone 5: Top-Tier Main-Track Push (Modern Benchmark + 2nd Backbone)

**Goal:** Eliminate the *"saturated 2020–2023 sandboxes / single model family"* critique at NeurIPS, ICML, and ICLR.

### Concrete Tasks
1. **One Modern Long-Horizon Benchmark (RunPod Burst):**
   * **Primary Pick — Terminal-Bench (or AppWorld):** Multi-step realistic CLI/system engineering or multi-API workflows where 4B–8B models struggle ($15\text{--}35\%$ base TSR) and execution feedback (`exit_code`, test/API assertions) grounds pivot detection naturally.
2. **Second Model Family / Scale Crossover:**
   * Compare `Qwen3-4B` + OaTTT vs. frozen `Qwen3-8B` (frugal parameter-efficiency crossover: *"Can online TTT make a 4B model match a frozen 8B model?"*), AND run one non-Qwen backbone (`Llama-3.1-8B-Instruct`) on ALFWorld + InterCode Bash to prove architecture independence.

---

## Milestone 6: Paper Overhaul, Mechanistic Failure Analysis & Reproducible Release

**Goal:** Pass the 5-minute Area Chair / PhD-committee skim effortlessly.

### Concrete Tasks
1. **Convert Manuscript to NeurIPS / ICLR / ICML LaTeX Template & Purge Legacy Numbers:** Every table/figure generated automatically via `scripts/make_figures.py` from `runs/` JSONL logs.
2. **Figure 1 Redesign:** Single crisp schematic tracing one failed single-attempt trajectory through execution-grounded pivot cut ($t^\star$), cross-task anchor advantage ($\widehat{A}_t$), state-invariance mask, and KL-bounded LoRA update—paired with the token/accuracy crossover curve vs. in-context memory.
3. **Honest Mechanistic Error Analysis (0.5 Page):**
   * **2 Genuine Failure Trajectories** from real logs: (a) early covert planning error that causes no immediate syntax/execution error until 10 steps later (delaying $t^\star$), and (b) ultra-sparse novel CLI states where anchor cache falls back to episode credit.
4. **Compute, VRAM & Token Accounting Table:** Report exact wall-clock seconds/task, peak VRAM (MB), prompt/completion/teacher/update tokens, and flame-graph waste % across every method.
5. **One-Command Reproduction (`scripts/reproduce_paper.sh`):** End-to-end deterministic reproduction + Zenodo/GitHub artifact release.
