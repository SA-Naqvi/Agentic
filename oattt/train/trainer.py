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
        self.norm_mode = cfg["credit"].get("normalize", "tokens")
        self.max_turns = int(tr.get("max_turns_per_step", 64))
        self.params = [p for p in backend.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=float(tr["lr"]),
                                     weight_decay=float(tr.get("weight_decay", 0.0)))

    def _n_tokens(self, completion: str) -> int:
        from oattt.llm.qwen3 import IM_END
        return len(self.b.tok(completion + IM_END, add_special_tokens=False)["input_ids"])

    def _example_loss(self, e: Example):
        torch = self.torch
        s_logits, tgt = self.b.completion_logits(e.student_msgs, e.completion)
        if self.loss_kind == "nll":
            per_tok = token_nll(s_logits, tgt)
        elif self.loss_kind == "kl_sd":
            with torch.no_grad(), self.b.teacher():
                t_logits, _ = self.b.completion_logits(e.teacher_msgs, e.completion)
            per_tok = token_kl(t_logits, s_logits)
        else:
            raise ValueError(self.loss_kind)
        loss = per_tok.sum()
        if self.kl_base > 0:
            with torch.no_grad(), self.b.teacher():
                b_logits, _ = self.b.completion_logits(e.student_msgs, e.completion)
            loss = loss + self.kl_base * token_kl(s_logits, b_logits).sum()   # KL(student||base)
        return loss

    def update(self, traj, tw) -> dict:
        torch = self.torch
        t0 = time.time()
        exs = build_examples(traj, tw, self.cfg)
        ntok = [self._n_tokens(e.completion) for e in exs]
        Z = normalizer([e.weight for e in exs], ntok, self.norm_mode)
        active = [e for e in exs if e.weight > 0][: self.max_turns]
        if not active:
            return {"trained": False, "n_active": 0}
        self.b.model.train()
        losses, gnorms = [], []
        for _ in range(self.steps):
            self.opt.zero_grad(set_to_none=True)
            tot = 0.0
            for e in active:
                loss = e.weight * self._example_loss(e) / Z
                loss.backward()
                tot += float(loss.detach())
            g = torch.nn.utils.clip_grad_norm_(self.params, self.clip)
            self.opt.step()
            losses.append(tot)
            gnorms.append(float(g))
        self.b.model.eval()
        return {"trained": True, "n_active": len(active), "n_examples": len(exs), "Z": Z,
                "loss": losses, "grad_norm": gnorms,
                "n_corrections": sum(e.kind == "correction" for e in active),
                "adapter_delta_norm": self.b.adapter_delta_norm(),
                "update_time_s": round(time.time() - t0, 2)}
