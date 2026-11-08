# OaTTT — safe step-level credit for single-attempt online test-time training

The code that goes with `oattt-code-plan.md`. One agent and one LoRA adapter work through a stream of tasks, one attempt per task (G = 1). After each task the code assigns credit per turn and makes a few updates to the adapter. The ALFWorld expert is used for **evaluation only**.

## Setup (Windows: use WSL2)

TextWorld/ALFWorld don't run natively on Windows, so run everything inside **WSL2 Ubuntu**. The GPU works in WSL2 with the normal Windows NVIDIA driver.

```bash
# in WSL2, from this folder (/mnt/c/Agentic/project)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
alfworld-download                  # downloads game files; sets up ~/.cache/alfworld
export ALFWORLD_DATA=~/.cache/alfworld
pytest -q                          # 51 unit tests, no GPU / ALFWorld needed
```

**Reaching the server from WSL2.** The model server runs on Windows at `localhost:1235`. To reach that from WSL2, do one of these:
- turn on mirrored networking: put `[wsl2]\nnetworkingMode=mirrored` in `%UserProfile%\.wslconfig`, then run `wsl --shutdown`; or
- make the server listen on all interfaces and set `llm.openai_server.base_url=http://$(ip route | awk '/default/{print $3}'):1235/v1`.

## Phase 0 checklist → scripts

| Plan step | Command |
|---|---|
| 5 server questions (§2.1) | `python scripts/check_server.py --write-config` → writes `configs/server_check.yaml` (merged into every config automatically) |
| 20 frozen episodes, 20–60% success | `python scripts/smoke_episodes.py --config configs/method/b0_frozen.yaml --n 20` |
| Oracle check (ΔC = −1 on expert runs) + timing | `python scripts/check_oracle.py --n 10` |
| GGUF? Download HF weights, then compare backends | `huggingface-cli download Qwen/Qwen3-8B` → **stop the server** → `python scripts/smoke_episodes.py --n 20 llm.backend=hf_peft` |
| Peak memory / time per update: go/no-go at 8B | `python scripts/check_hf_backend.py` (add `llm.model_name=Qwen/Qwen3-4B` for the fallback) |

## Phase 1 pilot

```bash
python scripts/pilot_measure.py --config configs/alfworld_pilot.yaml --out runs/pilot   # resumable
python scripts/analyze_pilot.py --run runs/pilot      # 5 measurements + decision gate
```
**Set the gate thresholds in `configs/alfworld_pilot.yaml` → `pilot.gate` before you look at results.** The plan fixes only the anchor threshold (~20%), so the other two are placeholders for you to set.

## Phases 2–4

```bash
python scripts/run_stream.py --config configs/method/b2_episode_gate.yaml seed=0 stream.order_seed=0
bash scripts/sweep.sh b0_frozen b1_reflection b2_episode_gate b3_sd_invalid b4_naive_dropin
python scripts/make_figures.py --runs runs/* --out figures
```
Any config key can be overridden on the command line, e.g. `train.lr=2e-5 credit.prefix_rescue.q=0.5`.

## Layout

Every method is a `CreditModule` (or a `chain` of them, whose weights multiply) plus a loss setting (`train.loss: nll | kl_sd`). The runner, trainer and logging are shared by all methods.

| Path | What |
|---|---|
| `oattt/llm/` | `LLMBackend` protocol; `OpenAIServerBackend` (REST, frozen runs; choice probabilities from first-token logprobs or k-sample fallback); `HFPeftBackend` (4-bit NF4 + LoRA; teacher = `disable_adapter()`) |
| `oattt/envs/` | ALFWorld wrapper (never requests the expert) and a text-only state tracker for anchor keys |
| `oattt/agent/` | ReAct prompt (task description + last K turns + admissible list), parsing, episode rollout |
| `oattt/credit/` | `episode_gate`, `invalid_filter`, `redundancy` (RQ2a), `stream_anchor` (RQ1), `prefix_rescue` (RQ2b), `naive_dropin` (B4), `gate` math |
| `oattt/teacher/` | Self-teacher hindsight prompts: redundancy P(yes), pivot distribution, hints |
| `oattt/train/` | Weighted KL self-distillation / NLL, per-episode normalization, few-step AdamW |
| `oattt/oracle/` | **Eval only.** Cost-to-go by deterministic replay; ΔC, redundant turns, true t* |
| `oattt/metrics/` | Stream AUC, final window, steps/success, forgetting, credit-vs-oracle quality, decision gate |
| `tests/` | Credit math, masking/normalization, state keys, oracle math, episode loop, server backend (mocked), **leakage test** |

## Things to confirm in Phase 0 (the code is written defensively but hasn't been run against them yet)
- **ALFWorld wrapper API**: `make_tw_env` uses `AlfredDemangler / AlfredInfos / AlfredExpert` from `alfworld.agents.environment.alfred_tw_env`. If your alfworld version names them differently, that's the only function to change.
- **Expert plan shape**: `check_oracle.py` prints `first_plan_len`. If it equals T for expert runs, set `oracle.mode=plan_length` (O(T) instead of O(T²) replay).
- **Server logprobs**: if `check_server.py` says no, choices fall back to k=5 samples (plan option b).
