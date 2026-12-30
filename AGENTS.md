# OaTTT Workspace Rules (`AGENTS.md`)

These rules apply unconditionally to every AI agent working in `c:\Agentic\project`.

---

## 1. Mandatory Post-Run Documentation Rule (Positive & Negative Results)

After **every** experimental execution—including stream runs (`scripts/run_stream.py`), pilot runs (`scripts/pilot_measure.py`), smoke tests (`scripts/smoke_episodes.py`), backward-transfer / collateral-damage evaluations, or hyperparameter sweeps—you **MUST** immediately perform all three steps before concluding your turn:

1. **Profile Token & Wall-Clock Usage:**
   Run `python scripts/profile_flamegraph.py --run <run_dir>` to generate the interactive token & latency flame graphs (`flamegraph_tokens.html`, `flamegraph_time.html`, `stacks_tokens.folded`, and `token_audit.json`) inside `<run_dir>/profile/`.
2. **Archive the Run in `docs/RUNS_ARCHIVE.md`:**
   Append (or update via `python scripts/sync_run_docs.py`) a complete entry recording:
   - Run directory, timestamp, `git_hash`, `config_hash`, backend (`hf_peft` NF4 vs. `openai_server` GGUF), model, and seed/order_seed.
   - Core metrics: `TSR (%)`, `AUAC (%)`, `Mean Steps (All / Success)`, `Invalid Rate (%)`, `State-Unchanged Rate (%)`, `Wall-Clock Breakdown (Episode / Credit / Update)`, and `Token Breakdown (Prompt / Completion / Teacher / Update)`.
   - **Negative Result Honesty Clause:** Never delete, overwrite, or omit failed runs, regressions, OOMs, collapsed adapters, or flat baselines. Explicitly log *why* a negative result occurred in the **Negative Results & Diagnostic Lessons** section of `docs/RUNS_ARCHIVE.md`.
3. **Update `progress.md`:**
   Update the milestone checklist, current best numbers table, open blockers, and next queued experiment in `progress.md`.
4. **Commit & Push to Git Immediately (Mandatory Version History Rule):**
   After **every** meaningful code/config/documentation change AND after **every** experimental run (positive or negative), create a descriptive, scoped Git commit (e.g., `feat(credit): ...`, `fix(train): ...`, `exp(runs): archive <run_name> (<TSR>% TSR) and update docs`) and push to `origin` (`git push`). Never leave completed runs or code edits uncommitted, and never stage binary model weights (`*.safetensors`, `*.bin`).

---

## 2. Scientific & Evaluation Integrity Rules

- **Oracle Isolation (Zero Leakage):** Modules under `oattt/credit/`, `oattt/agent/`, `oattt/teacher/`, and `oattt/train/` must **never** import `oattt.oracle`. Always run `pytest -q` (which includes `tests/test_leakage.py`) after any code change.
- **Apples-to-Apples Quantization:** Never compare an `openai_server` GGUF run against an `hf_peft` bitsandbytes 4-bit NF4 run in a final paper table without re-running the frozen/memory baseline on `hf_peft` (or explicitly labeling the quantization difference as diagnostic-only).
- **Zero Fabricated / Extrapolated Numbers:** Every table cell and figure point in any manuscript draft must trace 1-to-1 to a committed `runs/<run_name>/*.jsonl` or `summary.json` file via a deterministic script in `scripts/`.
- **Frozen Metric Definitions:** Do not alter how `TSR`, `AUAC`, `state_unchanged_turns`, or `backward_transfer` are computed mid-milestone without re-scoring all compared runs identically.

---

## 3. AI Token & Compute Frugality Rules

- **Prefer Execution-Grounded Credit (`0` Extra LLM Tokens):** Use deterministic state-invariance (`exec_redundancy`) and execution-error pivot detection (`exec_pivot`) by default; only invoke LLM `SelfTeacher` in single-pass logprob mode or dedicated ablations (`m_llm_vs_exec`), never $O(T)$ multi-sample loops on servers without logprobs.
- **Bound Generation & Prompt Bloat:** Keep `llm.max_new_tokens <= 64` for standard action turns (`react: true`) and `<= 24` when `react: false`. Enable `agent.compact_admissible: true` (indexed action selection or deduplicated admissible list) when testing token-optimized configs.
- **Audit Flame Graphs Before Long Streams:** Before launching any $N \ge 100$ stream, run a 5-task smoke check and inspect `<run_dir>/profile/token_audit.json` to ensure wasted/teacher overhead tokens are within budget.
