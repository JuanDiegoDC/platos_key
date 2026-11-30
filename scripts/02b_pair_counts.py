#!/usr/bin/env python
"""Regenerate results/m1_recall/pair_counts.{json,md} from the finished recall runs (CPU, seconds)."""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.run import load_yaml  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m1_recall.yaml")
    ap.add_argument("--out-root", default=None)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    spec = importlib.util.spec_from_file_location("recall", os.path.join(os.path.dirname(__file__), "02_recall_filter.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.write_pair_counts(args.out_root or cfg["out_root"], os.path.join(cfg["facts_run"], "facts.parquet"))
