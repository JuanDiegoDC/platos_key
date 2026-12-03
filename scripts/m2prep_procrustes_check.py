#!/usr/bin/env python
"""Milestone 2 preparation: does the fast Procrustes path (SVD in the span of the training facts, torch float64)
change transfer on Milestone 1 cells beyond the noise floor?

For each listed cell, on the pair's validation pairs:
  - reference map (Milestone 1 numpy path), batch size 64  -> per-fact outcomes O_ref
  - fast map (span path), batch size 64                     -> O_fast
  - reference map, batch size 1                             -> O_ref1 (the noise floor: same map, other batch)
Reports the share of flipped outcomes O_ref vs O_fast against O_ref vs O_ref1, and the reference accuracy against
the stored Milestone 1 val_grid.parquet value (a reproducibility check). Exploratory; output in
results/m1_exploratory/procrustes_check/.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.data import cap_train  # noqa: E402
from pkt.evaluate import load_pair, make_pairing, run_swap  # noqa: E402
from pkt.maps import SpanFactor, fit_procrustes, fit_procrustes_factored  # noqa: E402
from pkt.models import load_model_and_tokenizer  # noqa: E402
from pkt.run import load_yaml, resolve_model, start_run  # noqa: E402
from pkt.stats import flip_share  # noqa: E402

CELLS = {  # (donor, recipient): cells (ℓA, ℓB): the M1 selected cell, a near-plateau cell, an off-peak cell
    ("llama-3.2-3b", "qwen2.5-1.5b"): [(18, 9), (14, 9), (4, 14)],  # d_B < d_A: off-span part is projected
    ("qwen2.5-1.5b", "llama-3.2-3b"): [(10, 9), (8, 10), (2, 16)],  # d_B > d_A: off-span part kept as isometry
    ("granite-3.1-2b", "llama-3.2-3b"): [(24, 10), (8, 9), (14, 4)],  # (8, 9) is the M1 gesdd-failure cell
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m1_sweep.yaml")
    ap.add_argument("--out", default="results/m1_exploratory/procrustes_check")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    seed, bs, mnt = int(cfg["seed"]), int(cfg["batch_size"]), int(cfg["max_new_tokens"])
    run = start_run(args.out, {**cfg, "cells": {f"{d}__to__{r}": c for (d, r), c in CELLS.items()},
                               "label": "exploratory (Registration 1 and 2)"}, seed=seed, force=args.force)
    rows = []
    model_cache: dict[str, tuple] = {}
    for (donor, recipient), cells in CELLS.items():
        pair = load_pair(cfg["cache_root"], donor, recipient, os.path.join(cfg["facts_run"], "facts.parquet"))
        train_all, val = pair.facts("train"), pair.facts("val")
        train = train_all.iloc[cap_train(list(range(len(train_all))), cap=int(cfg["train_cap"]), seed=seed)].reset_index(drop=True)
        val_pairs = make_pairing(val, seed=seed)
        val_d = [d for d, _ in val_pairs]
        stored = pd.read_parquet(os.path.join(cfg["out_root"], f"{donor}__to__{recipient}", "val_grid.parquet"))
        if recipient not in model_cache:
            model_cache.clear()
            torch.cuda.empty_cache()
            entry = resolve_model("configs/models.yaml", recipient)
            model_cache[recipient] = load_model_and_tokenizer(entry["hf_id"], device="cuda",
                                                              attn_implementation=entry.get("attn_implementation"))
        model, tok = model_cache[recipient]
        for lA, lB in cells:
            K_A, K_B = pair.keys("A", train, lA), pair.keys("B", train, lB)
            t = time.time()
            m_ref = fit_procrustes(K_A, K_B, method="reference")
            t_ref = time.time() - t
            t = time.time()
            m_fast = fit_procrustes_factored(SpanFactor(K_A, "cuda"), SpanFactor(K_B, "cuda"))
            t_fast = time.time() - t
            V = pair.keys("A", val, lA)[val_d]
            r_ref = run_swap(model, tok, val, val_pairs, m_ref.apply(V), layer_B=lB, batch_size=bs, max_new_tokens=mnt)
            r_fast = run_swap(model, tok, val, val_pairs, m_fast.apply(V), layer_B=lB, batch_size=bs, max_new_tokens=mnt)
            r_ref1 = run_swap(model, tok, val, val_pairs, m_ref.apply(V), layer_B=lB, batch_size=1, max_new_tokens=mnt)
            f_method = flip_share(r_ref["successes"], r_fast["successes"])
            f_noise = flip_share(r_ref["successes"], r_ref1["successes"])
            st = stored[(stored.layer_A == lA) & (stored.layer_B == lB)]
            row = {
                "donor": donor, "recipient": recipient, "layer_A": lA, "layer_B": lB, "n": r_ref["n"],
                "acc_ref": r_ref["acc"], "acc_fast": r_fast["acc"], "acc_ref_bs1": r_ref1["acc"],
                "acc_stored_m1": float(st["acc"].iloc[0]) if len(st) else None,
                "flip_ref_vs_fast": f_method["flip_share"], "flip_ref_bs64_vs_bs1": f_noise["flip_share"],
                "max_abs_mapped_diff": float(np.abs(m_ref.apply(V) - m_fast.apply(V)).max()),
                "max_abs_mapped_train_diff": float(np.abs(m_ref.apply(K_A) - m_fast.apply(K_A)).max()),
                "seconds_fit_reference": round(t_ref, 2), "seconds_fit_fast": round(t_fast, 2),
            }
            rows.append(row)
            print(row, flush=True)
            pd.DataFrame(rows).to_parquet(run.path("cells.parquet"), index=False)
    df = pd.DataFrame(rows)
    summary = {
        "n_cells": len(df),
        "max_flip_ref_vs_fast": float(df.flip_ref_vs_fast.max()),
        "mean_flip_ref_vs_fast": float(df.flip_ref_vs_fast.mean()),
        "max_flip_noise_floor": float(df.flip_ref_bs64_vs_bs1.max()),
        "mean_flip_noise_floor": float(df.flip_ref_bs64_vs_bs1.mean()),
        "max_abs_acc_diff_ref_vs_fast": float((df.acc_ref - df.acc_fast).abs().max()),
        "max_abs_acc_diff_ref_vs_stored_m1": float((df.acc_ref - df.acc_stored_m1).abs().max()),
        "within_noise_floor_2pct_rule": bool((df.flip_ref_vs_fast <= 0.02).all()),
        "label": "exploratory",
    }
    run.finish(summary)
    print(summary)


if __name__ == "__main__":
    main()
