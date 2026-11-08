"""Weighted self-distillation (token-level KL) and weighted NLL.

L = (1/Z) * sum_t w_t * sum_{tokens in turn t} l_tok
  l_tok = KL( pi_teacher(.|hindsight ctx) || pi_student(.|original ctx) )   (kl_sd)
        = -log pi_student(token | original ctx)                             (nll)
Z ("normalize"):
  tokens          -> sum_t n_t      (all completion tokens in the episode; low-credit
                                     episodes contribute less - keeps credit meaningful)
  weighted_tokens -> sum_t w_t n_t  (per-token weighted mean)
"""
from __future__ import annotations


def normalizer(weights: list[float], n_tokens: list[int], mode: str = "tokens") -> float:
    if mode == "tokens":
        z = float(sum(n_tokens))
    elif mode == "weighted_tokens":
        z = float(sum(w * n for w, n in zip(weights, n_tokens)))
    else:
        raise ValueError(mode)
    return z if z > 0 else 1.0


def token_nll(student_logits, targets):
    import torch
    return -torch.log_softmax(student_logits, -1).gather(-1, targets[:, None])[:, 0]


def token_kl(teacher_logits, student_logits):
    """Forward KL(teacher || student) per position, full vocabulary."""
    import torch
    t_logp = torch.log_softmax(teacher_logits, -1)
    s_logp = torch.log_softmax(student_logits, -1)
    return (t_logp.exp() * (t_logp - s_logp)).sum(-1)
