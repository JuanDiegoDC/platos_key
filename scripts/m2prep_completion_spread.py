#!/usr/bin/env python
"""Milestone 2 preparation, diagnostic: how much does validation transfer depend on the arbitrary completion of
the Procrustes rotation off the training span (n_train < min(d_A, d_B))?

Same cells and pairings as scripts/m2prep_procrustes_check.py. For each cell, evaluates three seeded random
completions (pkt.maps, completion_seed 1-3; each is an equally valid Procrustes solution) at batch size 64 and
compares them with each other and with the reference (numpy) and fast (QR basis) completions saved by the check.
If the reference-vs-fast flips are of the same size as the flips between random completions, numpy's completion
is one arbitrary draw and the difference is not an error of the fast path. Exploratory; output in
results/m1_exploratory/procrustes_completion_spread/.
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m2prep_procrustes_check import CELLS  # noqa: E402
from pkt.data import cap_train  # noqa: E402
from pkt.evaluate import load_pair, make_pairing, run_swap  # noqa: E402
from pkt.maps import SpanFactor, fit_procrustes, fit_procrustes_factored  # noqa: E402
from pkt.models import load_model_and_tokenizer  # noqa: E402
from pkt.run import load_yaml, resolve_model, start_run  # noqa: E402
from pkt.stats import flip_share  # noqa: E402

SEEDS = (1, 2, 3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m1_sweep.yaml")
    ap.add_argument("--out", default="results/m1_exploratory/procrustes_completion_spread")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    seed, bs, mnt = int(cfg["seed"]), int(cfg["batch_size"]), int(cfg["max_new_tokens"])
    run = start_run(args.out, {**cfg, "completion_seeds": list(SEEDS), "label": "exploratory (Registration 1 and 2)"},
                    seed=seed, force=args.force)
    rows = []
    loaded: dict[str, tuple] = {}
    for (donor, recipient), cells in CELLS.items():
        pair = load_pair(cfg["cache_root"], donor, recipient, os.path.join(cfg["facts_run"], "facts.parquet"))
        train_all, val = pair.facts("train"), pair.facts("val")
        train = train_all.iloc[cap_train(list(range(len(train_all))), cap=int(cfg["train_cap"]), seed=seed)].reset_index(drop=True)
        val_pairs = make_pairing(val, seed=seed)
        val_d = [d for d, _ in val_pairs]
        if recipient not in loaded:
            loaded.clear()
            torch.cuda.empty_cache()
            entry = resolve_model("configs/models.yaml", recipient)
            loaded[recipient] = load_model_and_tokenizer(entry["hf_id"], device="cuda",
                                                         attn_implementation=entry.get("attn_implementation"))
        model, tok = loaded[recipient]
        for lA, lB in cells:
            K_A, K_B = pair.keys("A", train, lA), pair.keys("B", train, lB)
            fa, fb = SpanFactor(K_A, "cuda"), SpanFactor(K_B, "cuda")
            V = pair.keys("A", val, lA)[val_d]
            maps = {"reference": fit_procrustes(K_A, K_B, method="reference"), "fast": fit_procrustes_factored(fa, fb)}
            maps |= {f"random{s}": fit_procrustes_factored(fa, fb, completion_seed=s) for s in SEEDS}
            out = {name: run_swap(model, tok, val, val_pairs, m.apply(V), layer_B=lB, batch_size=bs,
                                  max_new_tokens=mnt)["successes"] for name, m in maps.items()}
            row = {"donor": donor, "recipient": recipient, "layer_A": lA, "layer_B": lB, "n": len(val_pairs)}
            row |= {f"acc_{k}": float(v.mean()) for k, v in out.items()}
            for a, b in itertools.combinations(out, 2):
                row[f"flip_{a}_vs_{b}"] = flip_share(out[a], out[b])["flip_share"]
            rows.append(row)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
            pd.DataFrame(rows).to_parquet(run.path("cells.parquet"), index=False)
    df = pd.DataFrame(rows)
    rand_pairs = [c for c in df.columns if c.startswith("flip_random") and "_vs_random" in c]
    acc_cols = [c for c in df.columns if c.startswith("acc_")]
    summary = {
        "n_cells": len(df),
        "mean_flip_reference_vs_fast": float(df["flip_reference_vs_fast"].mean()),
        "mean_flip_between_random_completions": float(df[rand_pairs].to_numpy().mean()),
        "mean_flip_reference_vs_random": float(df[[c for c in df.columns if c.startswith("flip_reference_vs_random")]].to_numpy().mean()),
        "max_acc_range_over_completions_points": float(100 * (df[acc_cols].max(axis=1) - df[acc_cols].min(axis=1)).max()),
        "mean_acc_range_over_completions_points": float(100 * (df[acc_cols].max(axis=1) - df[acc_cols].min(axis=1)).mean()),
        "label": "exploratory",
    }
    run.finish(summary)
    print(summary)


if __name__ == "__main__":
    main()
