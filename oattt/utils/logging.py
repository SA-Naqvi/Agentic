"""JSONL logging. Every run directory gets a header with git hash, config hash and template info."""
from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import asdict, is_dataclass
from typing import Any

from oattt.utils.config import config_hash


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                       cwd=os.path.dirname(__file__)).decode().strip()
    except Exception:
        return "nogit"


def _default(o: Any):
    if is_dataclass(o):
        return asdict(o)
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    return str(o)


class JsonlLogger:
    def __init__(self, run_dir: str, cfg: dict, extra_header: dict | None = None):
        os.makedirs(run_dir, exist_ok=True)
        self.run_dir = run_dir
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, default=_default)
        self.header = {
            "type": "header",
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_hash": git_hash(),
            "config_hash": config_hash(cfg),
            **(extra_header or {}),
        }
        self._files: dict[str, Any] = {}
        self.log("events", self.header)

    def log(self, stream: str, record: dict) -> None:
        if stream not in self._files:
            self._files[stream] = open(os.path.join(self.run_dir, f"{stream}.jsonl"), "a", encoding="utf-8")
        f = self._files[stream]
        f.write(json.dumps(record, default=_default, ensure_ascii=False) + "\n")
        f.flush()

    def close(self) -> None:
        for f in self._files.values():
            f.close()


def read_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
