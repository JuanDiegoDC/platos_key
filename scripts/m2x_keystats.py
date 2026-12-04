#!/usr/bin/env python
"""Block F (exploratory, after Milestone 2), step 2c(ii): per-layer key statistics of the four Milestone 2 models.

For each model and every layer, on the model's own training keys (primary facts it recalls, train split, capped
as in step 04): mean key norm, share of variance in the top 1, 8 and 64 principal components, and the number of
dimensions on which some training key has |z| > 10 (per-dimension z-score, training mean and std). Also, because
the first position of a prompt is known to carry very large activations in some models: the number of training keys
whose last subject token is the first token of the sequence (position 0 in the unpadded sequence, from the key
index), the mean key norm of those keys and of the others, and the top-1 variance share without them; the number
of keys whose norm exceeds five times the median norm ("outlier keys"), the ratio of their median norm to the
overall median, and the factor by which they inflate the centered Frobenius norm ‖Z‖_F (the quantity the
Procrustes scale s = ‖Z_B‖_F / ‖Z_A‖_F is made of): ‖Z‖_F with all keys over ‖Z‖_F without the outlier keys,
each divided by the square root of its number of keys. CPU only.
Output: <out>/key_stats.parquet, summary.json.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.evaluate import depth_fraction  # noqa: E402
from pkt.m2x import key_statistics  # noqa: E402
from pkt.pipeline import model_keys, pair_splits  # noqa: E402
from pkt.run import load_yaml, start_run  # noqa: E402

MODELS = ["qwen2.5-7b", "mistral-7b-v0.3", "gemma-2-9b", "falcon3-7b"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m2_sweep.yaml")
    ap.add_argument("--out", default="results/m2x/keystats")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    run = start_run(args.out, {**cfg, "step": "m2x_keystats", "label": "exploratory (after Milestone 2)", "models": MODELS},
                    seed=int(cfg["seed"]), force=args.force)
    t0 = time.time()
    rows = []
    for m in MODELS:
        keys = model_keys(cfg["cache_root"], m, os.path.join(cfg["facts_run"], "facts.parquet"))
        train, _, _ = pair_splits(keys, int(cfg["train_cap"]), int(cfg["seed"]))
        # position of the last subject token in the unpadded sequence, from the key index written by step 03
        pos = pd.concat([pd.read_parquet(os.path.join(cfg["cache_root"], m, f))[["fact_id", "position"]]
                         for f in sorted(os.listdir(os.path.join(cfg["cache_root"], m))) if f.endswith(".index.parquet")])
        first = train[["fact_id"]].merge(pos, on="fact_id", how="left", validate="one_to_one")["position"].to_numpy() == 0
        for l in range(keys.n_layers_A):
            K = keys.keys("A", train, l)
            st = key_statistics(K)
            norms = np.linalg.norm(K, axis=1)
            extra = {"n_keys_at_position_0": int(first.sum()),
                     "mean_norm_position_0": float(norms[first].mean()) if first.any() else float("nan"),
                     "mean_norm_other_positions": float(norms[~first].mean()),
                     "var_share_top1_without_position_0": key_statistics(K[~first])["var_share_top1"] if first.any() else st["var_share_top1"]}
            out = norms > 5 * np.median(norms)
            rms = lambda X: float(np.linalg.norm(X - X.mean(axis=0)) / np.sqrt(len(X)))  # noqa: E731
            extra.update({"n_outlier_keys": int(out.sum()),
                          "outlier_norm_over_median": float(np.median(norms[out]) / np.median(norms)) if out.any() else float("nan"),
                          "frobenius_inflation": rms(K) / rms(K[~out]),
                          "var_share_top1_without_outliers": key_statistics(K[~out])["var_share_top1"] if out.any() else st["var_share_top1"]})
            rows.append({"model": m, "layer": l, "depth": depth_fraction(l, keys.n_layers_A), "d": keys.d_A, **st, **extra})
        print(f"{m}: {keys.n_layers_A} layers, {len(train)} training keys, {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_parquet(run.path("key_stats.parquet"), index=False)
    run.finish({"label": "exploratory (after Milestone 2)", "models": MODELS, "seconds": round(time.time() - t0, 1)})
