#!/usr/bin/env python
"""Pipeline stop checks after one Milestone 2 step-04 run (CPU, instant): exit 0 = carry on, exit 3 = stop.
Usage: scripts/m2_check_sweep.py <donor>__to__<recipient> [--config configs/m2_sweep.yaml]"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.evaluate import pipeline_stop_reasons  # noqa: E402
from pkt.run import load_yaml  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pair")
    ap.add_argument("--config", default="configs/m2_sweep.yaml")
    args = ap.parse_args()
    d = os.path.join(load_yaml(args.config)["out_root"], args.pair)
    with open(os.path.join(d, "controls.json"), encoding="utf-8") as f:
        controls = json.load(f)
    with open(os.path.join(d, "self_swap.json"), encoding="utf-8") as f:
        self_swap = json.load(f)
    reasons = pipeline_stop_reasons(controls, self_swap)
    if reasons:
        print(f"STOP {args.pair}: " + "; ".join(reasons))
        sys.exit(3)
    print(f"ok {args.pair}")
