"""HFPeftBackend: Qwen3-8B in 4-bit NF4 + LoRA (Phases 2-4).

The frozen teacher is the same base model with the adapter disabled (`teacher()` context),
so only one copy of the weights lives on the GPU.
"""
from __future__ import annotations

import contextlib
import math
from typing import Optional

from oattt.llm.backend import GenOut, normalize_logprobs
from oattt.llm.qwen3 import IM_END, render_prompt, strip_think, template_fingerprint


class HFPeftBackend:
    trainable = True

    def __init__(self, cfg: dict):
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        L = cfg["llm"]
        h = L["hf_peft"]
        self.enable_thinking = L.get("enable_thinking", False)
        self.model_name, self.revision = L["model_name"], L.get("hf_revision", "main")
        dtype = getattr(torch, h.get("compute_dtype", "bfloat16"))

        self.tok = AutoTokenizer.from_pretrained(self.model_name, revision=self.revision)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        quant = None
        if h.get("load_in_4bit", True):
            quant = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type=h.get("bnb_quant_type", "nf4"),
                bnb_4bit_use_double_quant=h.get("bnb_double_quant", True),
                bnb_4bit_compute_dtype=dtype)
        base = AutoModelForCausalLM.from_pretrained(
            self.model_name, revision=self.revision, quantization_config=quant,
            torch_dtype=dtype, device_map={"": 0},
            attn_implementation=h.get("attn_implementation", "sdpa"))
        if quant is not None:
            base = prepare_model_for_kbit_training(
                base, use_gradient_checkpointing=h.get("gradient_checkpointing", True))
        elif h.get("gradient_checkpointing", True):
            base.gradient_checkpointing_enable()
        lc = h["lora"]
        self.model = get_peft_model(base, LoraConfig(
            r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
            target_modules=lc["target_modules"], task_type="CAUSAL_LM"))
        self.model.config.use_cache = False
        self.device = next(self.model.parameters()).device

    # ------------------------------------------------------------ helpers
    def info(self) -> dict:
        return {"backend": "hf_peft", "model": self.model_name, "revision": self.revision,
                "template_sha": template_fingerprint(self.tok)}

    def render(self, messages: list[dict]) -> str:
        return render_prompt(self.tok, messages, self.enable_thinking)

    def encode_pair(self, messages: list[dict], completion: str, add_eot: bool = True):
        """-> (input_ids [1, P+C], n_prompt). Prompt and completion are tokenized separately
        so the completion span is exact."""
        torch = self.torch
        p_ids = self.tok(self.render(messages), add_special_tokens=False)["input_ids"]
        c_ids = self.tok(completion + (IM_END if add_eot else ""), add_special_tokens=False)["input_ids"]
        ids = torch.tensor([p_ids + c_ids], device=self.device)
        return ids, len(p_ids)

    def completion_logits(self, messages, completion, add_eot=True):
        """Logits predicting each completion token: [C, V] (float32)."""
        ids, P = self.encode_pair(messages, completion, add_eot)
        out = self.model(input_ids=ids)
        return out.logits[0, P - 1:-1].float(), ids[0, P:]

    @contextlib.contextmanager
    def teacher(self):
        """Frozen teacher = base model with adapter disabled."""
        with self.model.disable_adapter():
            yield

    # ------------------------------------------------------------ protocol
    def chat(self, messages, max_tokens=256, temperature=0.7, seed: Optional[int] = None) -> GenOut:
        torch = self.torch
        was_training = self.model.training
        self.model.eval()
        if seed is not None:
            torch.manual_seed(seed)
        enc = self.tok(self.render(messages), return_tensors="pt", add_special_tokens=False).to(self.device)
        kw = dict(max_new_tokens=max_tokens, use_cache=True, pad_token_id=self.tok.pad_token_id)
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
        else:
            kw.update(do_sample=False)
        with torch.no_grad():
            gen = self.model.generate(**enc, **kw)
        new = gen[0, enc["input_ids"].shape[1]:].tolist()
        raw = self.tok.decode(new, skip_special_tokens=True)
        if was_training:
            self.model.train()
        return GenOut(text=strip_think(raw), token_ids=new, raw_text=raw)

    def score(self, messages, continuation, add_eot: bool = False) -> list[float]:
        torch = self.torch
        with torch.no_grad():
            logits, tgt = self.completion_logits(messages, continuation, add_eot)
            lp = torch.log_softmax(logits, -1).gather(-1, tgt[:, None])[:, 0]
        return lp.tolist()

    def choice_logprobs(self, messages, options: list[str]) -> dict[str, float]:
        raw = {o: float(sum(self.score(messages, o))) for o in options}
        return normalize_logprobs(raw)

    # ------------------------------------------------------------ adapter io
    def save_adapter(self, path: str) -> None:
        self.model.save_pretrained(path)

    def load_adapter(self, path: str, adapter_name: str = "default") -> None:
        from peft import load_peft_weights, set_peft_model_state_dict
        weights = load_peft_weights(path, device=str(self.device))
        set_peft_model_state_dict(self.model, weights, adapter_name=adapter_name)

    def adapter_delta_norm(self) -> float:
        """||B A|| summed over LoRA modules (how far the adapter moved the weights)."""
        torch = self.torch
        tot = 0.0
        with torch.no_grad():
            for name, mod in self.model.named_modules():
                if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
                    A = mod.lora_A["default"].weight.float()
                    B = mod.lora_B["default"].weight.float()
                    tot += float((B @ A).pow(2).sum())
        return math.sqrt(tot)
