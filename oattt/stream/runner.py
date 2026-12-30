"""Main loop: act -> credit -> train -> (oracle annotate, eval only) -> log."""
from __future__ import annotations

import os
import time

from oattt.agent.policy import run_episode
from oattt.credit import CreditContext, make_credit
from oattt.envs.factory import make_env
from oattt.llm import make_backend
from oattt.stream.task_order import make_stream, probe_set
from oattt.teacher.self_teacher import SelfTeacher
from oattt.utils.config import config_hash
from oattt.utils.logging import JsonlLogger
from oattt.utils.seed import derive_seed, set_seed


def load_tasks(cfg):
    if cfg["env"]["name"] == "alfworld":
        from oattt.envs.alfworld_env import list_tasks
        e = cfg["env"]
        return list_tasks(e.get("data_dir"), e.get("split", "train"), e.get("task_types", "all"))
    raise NotImplementedError(cfg["env"]["name"])


def run_name(cfg) -> str:
    return cfg.get("run_name") or (f"{cfg.get('method', 'run')}_s{cfg['seed']}"
                                   f"_o{cfg['stream']['order_seed']}_{config_hash(cfg)}")


class StreamRunner:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        set_seed(cfg["seed"])
        self.backend = make_backend(cfg)
        self.env = make_env(cfg)
        self.teacher = SelfTeacher(self.backend, cfg)
        self.credit = make_credit(cfg)
        self.trainer = None
        if cfg["train"]["enabled"]:
            if not getattr(self.backend, "trainable", False):
                raise RuntimeError("train.enabled requires llm.backend=hf_peft")
            from oattt.train.trainer import Trainer
            self.trainer = Trainer(self.backend, cfg)
        self.memory = None
        if cfg.get("memory", {}).get("enabled", False):
            from oattt.stream.memory import ReflectionMemory
            m_cfg = cfg["memory"]
            self.memory = ReflectionMemory(
                self.backend,
                max_per_type=int(m_cfg.get("max_per_type", 5)),
                mode=m_cfg.get("mode", "fifo"),
                top_k=int(m_cfg.get("top_k", 5)),
            )
        self.oracle = None
        if cfg.get("oracle", {}).get("enabled", False):
            from oattt.oracle.alfworld_oracle import AlfworldOracle   # eval only
            self.oracle = AlfworldOracle(cfg)
        self.run_dir = os.path.join(cfg["out_dir"], run_name(cfg))
        self.log = JsonlLogger(self.run_dir, cfg, {"backend": self.backend.info()})

    def _episode(self, task, idx, tag="stream"):
        mem = self.memory.text_for(task.task_type, task.task_id) if self.memory else None
        return run_episode(self.env, self.backend, task, self.cfg,
                           seed=derive_seed(self.cfg["seed"], tag, idx), memory_text=mem)

    def probe(self, probes, at_index):
        succ = []
        for j, task in enumerate(probes):
            tr = self._episode(task, f"{at_index}-{j}", tag="probe")
            succ.append(tr.success)
        rec = {"type": "probe", "at_task": at_index, "success": succ,
               "mean": sum(succ) / max(1, len(succ))}
        self.log.log("probes", rec)
        return rec

    def run(self):
        cfg = self.cfg
        s = cfg["stream"]
        stream = make_stream(load_tasks(cfg), s["n_tasks"], s["order_seed"])
        probes = probe_set(stream, s.get("probe_size", 30))
        self.log.log("events", {"type": "stream", "task_ids": [t.task_id for t in stream]})
        for i, task in enumerate(stream):
            t0 = time.time()
            traj = self._episode(task, i)
            tc0 = time.time()
            ctx = CreditContext(cfg=cfg, teacher=self.teacher, task_index=i)
            tw = self.credit.assign(traj, ctx)
            credit_time_s = round(time.time() - tc0, 2)
            if self.trainer:
                set_seed(derive_seed(cfg["seed"], "train", i))
            upd = self.trainer.update(traj, tw) if self.trainer else {"trained": False}
            lesson = self.memory.update(traj) if self.memory else None
            oracle = self.oracle.annotate(traj) if self.oracle else None   # after credit: eval only
            prompt_toks = sum(t.info.get("prompt_tokens", 0) for t in traj.turns)
            comp_toks = sum((t.n_tokens or 0) for t in traj.turns)
            rec = {"type": "task", "i": i, **traj.to_dict(), "weights": tw.as_list(len(traj)),
                   "correction": tw.correction, "credit_info": tw.info,
                   "credit_time_s": credit_time_s, "update": upd,
                   "token_stats": {"prompt_tokens": prompt_toks, "completion_tokens": comp_toks},
                   "oracle": oracle, "lesson": lesson, "wall_time_s": round(time.time() - t0, 2)}
            self.log.log("tasks", rec)
            print(f"[{i + 1}/{len(stream)}] {task.task_type:32s} success={traj.success} "
                  f"steps={len(traj)} inv={traj.n_invalid} w_sum={tw.total():.2f} "
                  f"{'loss=%.4f' % upd['loss'][-1] if upd.get('trained') else ''}", flush=True)
            pe = s.get("probe_every", 0)
            if pe and (i + 1) % pe == 0 and i + 1 >= len(probes):
                self.probe(probes, i + 1)
        if self.trainer:
            self.backend.save_adapter(os.path.join(self.run_dir, "adapter_final"))
        self.log.close()
        self.env.close()
