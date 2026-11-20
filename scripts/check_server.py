"""Phase 0, plan §2.1: the five server questions.

    python scripts/check_server.py                       # report only
    python scripts/check_server.py --write-config        # also writes configs/server_check.yaml

1. Which server is it?  2. Model format (GGUF?)  3. Logprobs?  4. Thinking off?  5. Determinism?
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import requests
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from oattt.llm.qwen3 import add_no_think  # noqa: E402

PROBE_MSG = [{"role": "user", "content": "In one short sentence: what is 17 + 25?"}]


def get(url, **kw):
    try:
        r = requests.get(url, timeout=10, **kw)
        return r.status_code, (r.json() if "json" in r.headers.get("content-type", "") else r.text)
    except Exception as e:
        return None, str(e)


def post(base, body, headers):
    t0 = time.time()
    r = requests.post(f"{base}/chat/completions", json=body, headers=headers, timeout=300)
    dt = time.time() - t0
    if r.status_code != 200:
        return None, f"{r.status_code}: {r.text[:300]}", dt
    return r.json(), None, dt


def detect_server(base: str, headers) -> dict:
    root = base[:-3] if base.endswith("/v1") else base
    info = {"kind": "unknown", "format": "unknown", "details": {}}
    code, js = get(f"{root}/api/v0/models", headers=headers)          # LM Studio REST API
    if code == 200 and isinstance(js, dict) and "data" in js:
        info["kind"] = "lmstudio"
        info["details"]["lmstudio_models"] = js["data"]
        loaded = [m for m in js["data"] if m.get("state") == "loaded"] or js["data"]
        fmts = {m.get("compatibility_type", "unknown") for m in loaded}
        info["format"] = ",".join(sorted(fmts))
        return info
    code, js = get(f"{root}/api/tags", headers=headers)               # Ollama
    if code == 200 and isinstance(js, dict) and "models" in js:
        info.update(kind="ollama", format="gguf")
        return info
    code, js = get(f"{root}/version", headers=headers)                # vLLM
    if code == 200 and isinstance(js, dict) and "version" in js:
        info.update(kind="vllm", format="hf (safetensors)")
        info["details"]["version"] = js["version"]
        return info
    code, js = get(f"{root}/props", headers=headers)                  # llama.cpp server
    if code == 200:
        info.update(kind="llama.cpp", format="gguf")
        return info
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:1234/v1")
    ap.add_argument("--api-key", default="local")
    ap.add_argument("--model", default=None)
    ap.add_argument("--write-config", action="store_true")
    a = ap.parse_args()
    base, H = a.base_url.rstrip("/"), {"Authorization": f"Bearer {a.api_key}"}
    report: dict = {}

    # 1. which server + models
    code, js = get(f"{base}/models", headers=H)
    if code != 200:
        sys.exit(f"GET {base}/models failed: {code} {js}\nIs the server running on this machine?")
    models = [m["id"] for m in js.get("data", [])]
    model = a.model or next((m for m in models if "qwen3" in m.lower() and "8b" in m.lower()), models[0])
    report["models"], report["model"] = models, model
    report["server"] = detect_server(base, H)
    print(f"[1] server: {report['server']['kind']}   models: {models}\n    using: {model}")

    # 2. format
    fmt = report["server"]["format"]
    gguf = "gguf" in fmt.lower() or "gguf" in model.lower()
    report["is_gguf"] = gguf
    print(f"[2] model format: {fmt}  -> GGUF={gguf}" +
          ("\n    GGUF cannot be trained with transformers+peft: download HF Qwen/Qwen3-8B "
           "safetensors for HFPeftBackend, and rerun B0 on it for final tables." if gguf else ""))

    # basic call + timing
    js, err, dt = post(base, {"model": model, "messages": PROBE_MSG, "max_tokens": 64,
                              "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}, H)
    if err:
        sys.exit(f"chat call failed: {err}")
    usage = js.get("usage") or {}
    report["chat_ok"] = True
    report["tokens_per_s"] = round(usage.get("completion_tokens", 0) / dt, 1) if dt else None
    print(f"    chat ok ({dt:.1f}s, ~{report['tokens_per_s']} tok/s): {js['choices'][0]['message'].get('content')!r}")

    # 3. logprobs
    js, err, _ = post(base, {"model": model, "messages": PROBE_MSG, "max_tokens": 3, "temperature": 0,
                             "logprobs": True, "top_logprobs": 5,
                             "chat_template_kwargs": {"enable_thinking": False}}, H)
    lp = None if err else (js["choices"][0].get("logprobs") or {}).get("content")
    has_top = bool(lp and lp[0].get("top_logprobs"))
    report["supports_logprobs"] = bool(lp) and has_top
    print(f"[3] logprobs: {bool(lp)}  top_logprobs: {has_top}" + (f"  err={err}" if err else ""))
    if lp:
        print("    first token top-5:", [(t['token'], round(t['logprob'], 3)) for t in lp[0].get('top_logprobs', [])])

    # 4. thinking off
    def thinks(js):
        msg = js["choices"][0]["message"]
        c = msg.get("content") or ""
        rc = msg.get("reasoning_content") or msg.get("reasoning") or ""
        body = c.split("</think>")[0] if "<think>" in c else ""
        return bool(rc.strip()) or bool(body.replace("<think>", "").strip())

    method = None
    q = [{"role": "user", "content": "Is 91 prime? Answer yes or no."}]
    js1, e1, _ = post(base, {"model": model, "messages": q, "max_tokens": 200, "temperature": 0,
                             "chat_template_kwargs": {"enable_thinking": False}}, H)
    if not e1 and not thinks(js1):
        method = "chat_template_kwargs"
    else:
        js2, e2, _ = post(base, {"model": model, "messages": add_no_think(q), "max_tokens": 200,
                                 "temperature": 0}, H)
        if not e2 and not thinks(js2):
            method = "no_think_suffix"
        else:
            js3, e3, _ = post(base, {"model": model, "messages": add_no_think(q), "max_tokens": 200,
                                     "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}, H)
            method = "both" if (not e3 and not thinks(js3)) else None
    report["thinking_off_method"] = method
    print(f"[4] thinking off via: {method or 'NONE WORKED - check the server chat template'}")

    # 5. determinism
    def gen(temp, seed):
        js, err, _ = post(base, {"model": model, "messages": [{"role": "user", "content":
                          "Write a random 12-word sentence about a kitchen."}], "max_tokens": 40,
                          "temperature": temp, "seed": seed,
                          "chat_template_kwargs": {"enable_thinking": False}}, H)
        return None if err else js["choices"][0]["message"].get("content")
    d0 = gen(0, 123) == gen(0, 123)
    d7 = gen(0.7, 123) == gen(0.7, 123)
    report["deterministic_t0"], report["deterministic_t07_seeded"] = d0, d7
    print(f"[5] determinism: temperature=0 -> {d0};  temperature=0.7 + same seed -> {d7}")

    print("\n" + json.dumps(report, indent=2, default=str)[:3000])
    if a.write_config:
        out = {"llm": {"openai_server": {
                   "model": model, "supports_logprobs": report["supports_logprobs"],
                   "supports_seed_determinism": d7,
                   "thinking_off_method": method or "both"}},
               "server_check": {k: v for k, v in report.items() if k != "server"} |
                               {"server_kind": report["server"]["kind"], "server_format": fmt}}
        path = os.path.join(os.path.dirname(__file__), "..", "configs", "server_check.yaml")
        with open(path, "w", encoding="utf-8") as f:
            f.write("# Written by scripts/check_server.py - merged by alfworld_pilot.yaml\n")
            yaml.safe_dump(out, f, sort_keys=False)
        print(f"\nwrote {os.path.abspath(path)}")


if __name__ == "__main__":
    main()
