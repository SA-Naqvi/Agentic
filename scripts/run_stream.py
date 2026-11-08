"""One method x one seed x one stream order.

    python scripts/run_stream.py --config configs/method/b2_episode_gate.yaml seed=1 stream.order_seed=2
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from oattt.stream.runner import StreamRunner  # noqa: E402
from oattt.utils.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*", help="dotted key=value overrides")
    a = ap.parse_args()
    StreamRunner(load_config(a.config, a.overrides)).run()


if __name__ == "__main__":
    main()
