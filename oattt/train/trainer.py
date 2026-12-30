"""Few-step LoRA update per task (Phase 2+). One trajectory at a time, turn by turn,
gradient accumulation across turns, grad clip, persistent AdamW across the stream."""
from __future__ import annotations

import time
from dataclasses import dataclass

from oattt.teacher.self_teacher import hindsight_note, with_hindsight
from oattt.train.losses import normalizer, token_kl, token_nll


@dataclass
class Example:
    student_msgs: list[dict]
    teacher_msgs: list[dict]
    completion: str
    weight: float
    kind: str = "turn"     # turn | correction


def build_examples(traj, tw, cfg) -> list[Example]:
    T = len(traj)
    w = tw.as_list(T)
    react = cfg["agent"].get("react", True)
    # Scope hindsight cleanly: pass ONLY active causal/rescued turns (w_t > 0) to the teacher's
    # hindsight note so empty-container detours are excluded from teacher conditioning too!
    if any(x > 0 for x in w):
        active_turns = [t for t in traj.turns if w[t.t] > 0]
        acts = "; ".join(t.action for t in active_turns)
        if traj.success:
            note = f"Hindsight (verified minimal causal actions that SUCCEEDED at {traj.goal}): {acts}"
        else:
            note = f"Hindsight (verified valid sub-goal prefix actions toward {traj.goal}): {acts}"
    else:
        note = hindsight_note(traj)
    ex = [Example(t.messages, with_hindsight(t.messages, note), t.completion, w[t.t])
          for t in traj.turns]
    c = tw.correction
    if c and c.get("target_action"):
        turn = traj.turns[c["t"]]
        comp = (f"Thought: {c['hint']}\nAction: {c['target_action']}" if react
                else f"Action: {c['target_action']}")
        ex.append(Example(turn.messages, with_hindsight(turn.messages, hindsight_note(traj, c["hint"])),
                          comp, float(cfg["train"].get("correction_weight", 1.0)), "correction"))
    return ex


class Trainer:
    def __init__(self, backend, cfg: dict):
        import torch
        self.torch = torch
        self.b = backend
        self.cfg = cfg
        tr = cfg["train"]
        self.loss_kind = tr.get("loss", "nll")
        self.steps = int(tr.get("steps_per_task", 2))
        self.clip = float(tr.get("grad_clip", 1.0))
        self.kl_base = float(tr.get("kl_to_base", 0.0))
        self.min_weight = float(tr.get("min_weight", 0.0))
        self.action_only = bool(tr.get("action_only", False))
        self.min_turn_kl = float(tr.get("min_turn_kl", 0.0))
        self.norm_mode = cfg["credit"].get("normalize", "tokens")
        self.max_turns = int(tr.get("max_turns_per_step", 64))
        self.params = [p for p in backend.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=float(tr["lr"]),
                                     weight_decay=float(tr.get("weight_decay", 0.0)))

    def _n_tokens(self, completion: str) -> int:
        from oattt.llm.qwen3 import IM_END
        span = completion
        if self.action_only and hasattr(self.b, "split_action_span"):
            _, span = self.b.split_action_span(completion)
        return len(self.b.tok(span + IM_END, add_special_tokens=False)["input_ids"])

    def _completion_logits(self, msgs, completion):
        try:
            return self.b.completion_logits(msgs, completion, action_only=self.action_only)
        except TypeError:
            return self.b.completion_logits(msgs, completion)

    def _get_ref_logits(self, msgs, completion, key, cpu_cache: dict | None, device):
        torch = self.torch
        if cpu_cache is not None and key in cpu_cache:
            return cpu_cache[key].to(device=device, dtype=torch.float32)
        with torch.no_grad(), self.b.teacher():
            ref_logits, _ = self._completion_logits(msgs, completion)
            ref_logits = ref_logits.detach()
        if cpu_cache is not None:
            # Store in CPU bfloat16 (0 bytes GPU VRAM leak across 50-turn episodes!)
            cpu_cache[key] = ref_logits.to(device="cpu", dtype=torch.bfloat16)
        return ref_logits

    def _example_loss(self, e: Example, weight: float, cpu_cache: dict | None, idx: int):
        torch = self.torch
        s_logits, tgt = self._completion_logits(e.student_msgs, e.completion)
        dev = s_logits.device
        if self.loss_kind == "nll":
            nll = token_nll(s_logits, tgt)
            if weight >= 0:
                loss = weight * nll.sum()
            else:
                probs = (-nll).exp().clamp(max=0.999)
                loss = abs(weight) * (-torch.log(1.0 - probs + 1e-6)).sum()
        elif self.loss_kind == "kl_sd":
            t_logits = self._get_ref_logits(e.teacher_msgs, e.completion, ("t", idx), cpu_cache, dev)
            per_tok_kl = token_kl(t_logits, s_logits)
            del t_logits
            # High-leverage divergence gate (Zhang 2026 / TTEL): skip low-divergence routine steps
            if self.min_turn_kl > 0.0 and float(per_tok_kl.detach().mean()) < self.min_turn_kl:
                del s_logits, per_tok_kl
                return None
            loss = max(0.0, weight) * per_tok_kl.sum()
        else:
            raise ValueError(self.loss_kind)
        if self.kl_base > 0:
            b_logits = self._get_ref_logits(e.student_msgs, e.completion, ("b", idx), cpu_cache, dev)
            loss = loss + abs(weight) * self.kl_base * token_kl(s_logits, b_logits).sum()
            del b_logits
        del s_logits
        return loss

    def update(self, traj, tw) -> dict:
        torch = self.torch
        t0 = time.time()
        exs = build_examples(traj, tw, self.cfg)
        ntok = [self._n_tokens(e.completion) for e in exs]
        Z = normalizer([abs(e.weight) for e in exs], ntok, self.norm_mode)
        allow_neg = bool(self.cfg["train"].get("allow_negative_weights", False))
        active = [
            e for e in exs
            if (abs(e.weight) > self.min_weight if allow_neg else e.weight > self.min_weight)
        ][: self.max_turns]
        if not active:
            return {"trained": False, "n_active": 0}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.b.model.train()
        losses, gnorms = [], []
        # Only cache reference logits on CPU when steps > 1; for steps == 1, 0 cache needed
        cpu_cache: dict | None = {} if self.steps > 1 else None
        n_skipped_kl = 0
        n_backprop = 0
        for _ in range(self.steps):
            self.opt.zero_grad(set_to_none=True)
            tot = 0.0
            step_bp = 0
            for idx, e in enumerate(active):
                raw_loss = self._example_loss(e, e.weight, cpu_cache, idx)
                if raw_loss is None:
                    n_skipped_kl += 1
                    continue
                loss = raw_loss / Z
                del raw_loss
                loss.backward()
                tot += float(loss.detach())
                del loss
                step_bp += 1
            n_backprop += step_bp
            if step_bp > 0:
                g = torch.nn.utils.clip_grad_norm_(self.params, self.clip)
                self.opt.step()
            else:
                g = 0.0
            losses.append(tot)
            gnorms.append(float(g))
        del cpu_cache
        self.b.model.eval()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        peak_vram_mb = (round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
                        if torch.cuda.is_available() else 0.0)
        return {"trained": n_backprop > 0, "n_active": len(active), "n_backprop": n_backprop,
                "n_skipped_low_kl": n_skipped_kl, "n_examples": len(exs), "Z": Z,
                "loss": losses, "grad_norm": gnorms,
                "n_corrections": sum(e.kind == "correction" for e in active),
                "adapter_delta_norm": self.b.adapter_delta_norm(),
                "peak_vram_mb": peak_vram_mb,
                "update_time_s": round(time.time() - t0, 2)}
