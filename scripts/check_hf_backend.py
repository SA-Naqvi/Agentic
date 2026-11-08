"""Phase 0 go/no-go: peak memory and time per generation / per update with Qwen3-8B 4-bit + LoRA.
Stop the local server first (it holds the GPU).

    python scripts/check_hf_backend.py --config configs/method/b3_sd_invalid.yaml
    python scripts/check_hf_backend.py --config configs/method/b3_sd_invalid.yaml llm.model_name=Qwen/Qwen3-4B
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from oattt.agent.prompts import build_messages  # noqa: E402
from oattt.data.trajectory import Trajectory, Turn, TurnWeights  # noqa: E402
from oattt.utils.config import load_config  # noqa: E402

FAKE_OBS = ("You are in the middle of a room. Looking quickly around you, you see a cabinet 1, a "
            "cabinet 2, a countertop 1, a drawer 1, a fridge 1, a microwave 1, a sinkbasin 1, a "
            "stoveburner 1, and a toaster 1.\n\nYour task is to: put a clean apple in fridge.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/method/b3_sd_invalid.yaml")
    ap.add_argument("--turns", type=int, default=12)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, ["llm.backend=hf_peft", "train.enabled=true"] + a.overrides)
    import torch
    from oattt.llm.hf_peft import HFPeftBackend
    from oattt.train.trainer import Trainer

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    b = HFPeftBackend(cfg)
    print(f"load: {time.time() - t0:.0f}s  mem after load: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    print("info:", b.info())

    adm = [f"go to cabinet {i}" for i in range(1, 20)] + ["look", "inventory"]
    hist = [(f"go to cabinet {i}", f"You arrive at cabinet {i}. The cabinet {i} is closed.")
            for i in range(1, cfg["agent"]["history_k"] + 1)]
    msgs = build_messages(FAKE_OBS, hist, "You arrive at countertop 1. On the countertop 1, you see an apple 1.",
                          adm, cfg["agent"]["history_k"], cfg["agent"]["react"])
    ptoks = len(b.tok(b.render(msgs))["input_ids"])
    t0 = time.time()
    out = b.chat(msgs, max_tokens=cfg["llm"]["max_new_tokens"], temperature=0.7, seed=0)
    gt = time.time() - t0
    print(f"generate: prompt {ptoks} tok -> {len(out.token_ids)} new tok in {gt:.1f}s "
          f"({len(out.token_ids) / gt:.1f} tok/s)\n  output: {out.text!r}")

    turns = [Turn(t=i, obs="", messages=msgs, completion=out.text or "Thought: x\nAction: look",
                  action="look", valid=True) for i in range(a.turns)]
    traj = Trajectory("fake", "pick_clean_then_place_in_recep", "x", turns, success=1)
    tr = Trainer(b, cfg)
    torch.cuda.reset_peak_memory_stats()
    st = tr.update(traj, TurnWeights({i: 1.0 for i in range(a.turns)}))
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"update ({cfg['train']['loss']}, {a.turns} turns x {tr.steps} steps): "
          f"{st['update_time_s']}s  peak mem {peak:.2f} GB  loss {st['loss']}")
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"\nGO/NO-GO: peak {peak:.1f} / {total:.1f} GB. "
          f"Est. per task ~{gt * 15 + st['update_time_s']:.0f}s for a 15-step episode + update.")


if __name__ == "__main__":
    main()
