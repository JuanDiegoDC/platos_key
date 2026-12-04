#!/usr/bin/env python
"""Step 6 (P1): similarity surfaces over the layer grid against the transfer surface, for one directed pair.

For every grid cell of the pair's step-04 sweep, on the pair's validation facts (all of them, not only paired
ones): mutual kNN (k = 10, cosine; primary), linear CKA (secondary) and Procrustes similarity (descriptive)
between donor keys at ℓA and recipient keys at ℓB, for each key version: raw, zscore (primary standardization),
centered, pcrm1/2/4/8 (secondary). Statistics for z-scoring and PCs come from each model's training keys of the
pair at that layer. For each (measure, version): the peak-region centroid (cells ≥ 90% of the maximum), its
Euclidean distance in depth units to the transfer peak, and Spearman ρ with transfer across cells.

Outputs in <out_root>/<donor>__to__<recipient>/: similarity_surfaces.parquet, summary.json. CPU only.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.evaluate import load_pair  # noqa: E402
from pkt.metrics import KeyStats, LayerSimilarityFactors, similarity_from_factors, transform_keys  # noqa: E402
from pkt.pipeline import load_sweep, pair_splits, peak_distance, transfer_surface  # noqa: E402
from pkt.run import load_yaml, start_run  # noqa: E402
from pkt.stats import spearman  # noqa: E402
from pkt.surfaces import peak_centroid  # noqa: E402

VERSIONS = ("raw", "zscore", "centered", "pcrm1", "pcrm2", "pcrm4", "pcrm8")
MEASURES = ("mknn", "cka", "procrustes")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="the step-04 config of the sweep (facts, cache, out_root)")
    ap.add_argument("--donor", required=True)
    ap.add_argument("--recipient", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--label", choices=("confirmatory", "exploratory"), default=None,
                    help="override the config's label (Milestone 2: exploratory if Gate 1b failed)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    if args.label is not None:
        cfg["label"] = args.label
    name = f"{args.donor}__to__{args.recipient}"
    sweep = load_sweep(os.path.join(cfg["out_root"], name))
    run = start_run(os.path.join(args.out_root, name), {**cfg, "step": "06_p1_profiles", "donor": args.donor,
                    "recipient": args.recipient, "k": args.k, "versions": list(VERSIONS)}, seed=int(cfg["seed"]),
                    force=args.force)
    pair = load_pair(cfg["cache_root"], args.donor, args.recipient, os.path.join(cfg["facts_run"], "facts.parquet"))
    train, val, _ = pair_splits(pair, int(cfg["train_cap"]), int(cfg["seed"]))
    grid = sweep["grid"]
    layers_A, layers_B = sorted(grid.layer_A.unique()), sorted(grid.layer_B.unique())

    t0 = time.time()

    def factors(side: str, layer: int) -> dict[str, LayerSimilarityFactors]:
        st = KeyStats.fit(pair.keys(side, train, layer))
        V = pair.keys(side, val, layer)
        return {v: LayerSimilarityFactors.build(transform_keys(V, st, v), k=args.k) for v in VERSIONS}

    fac_A = {l: factors("A", l) for l in layers_A}
    t_factors_A = time.time() - t0
    rows = []
    for i, lB in enumerate(layers_B):
        fB = factors("B", lB)
        print(f"  recipient layer {lB} ({i + 1}/{len(layers_B)}), {time.time() - t0:.0f}s", flush=True)
        for lA in layers_A:
            for v in VERSIONS:
                for m, val_ in similarity_from_factors(fac_A[lA][v], fB[v]).items():
                    rows.append({"layer_A": lA, "layer_B": lB, "version": v, "measure": m, "value": val_})
    sims = pd.DataFrame(rows)
    sims.to_parquet(run.path("similarity_surfaces.parquet"), index=False)

    T = transfer_surface(grid)
    nA, nB = pair.n_layers_A, pair.n_layers_B
    t_peak = peak_centroid(T, nA, nB)
    results = {}
    for (m, v), g in sims.groupby(["measure", "version"]):
        g = g.sort_values(["layer_A", "layer_B"]).reset_index(drop=True)
        merged = g.merge(T, on=["layer_A", "layer_B"], suffixes=("_sim", "_transfer"))
        if len(merged) != len(T):
            raise ValueError("similarity and transfer surfaces cover different cells")
        p = peak_centroid(g[["layer_A", "layer_B", "value"]], nA, nB)
        results[f"{m}/{v}"] = {"measure": m, "version": v, "peak": p, "distance_to_transfer_peak": peak_distance(p, t_peak),
                               "spearman_with_transfer": spearman(merged["value_sim"], merged["value_transfer"])}
    summary = {"donor": args.donor, "recipient": args.recipient, "label": cfg.get("label", "confirmatory"),
               "n_val_facts": len(val), "n_train": len(train), "n_cells": len(T), "transfer_peak": t_peak,
               "per_measure_version": results, "seconds": round(time.time() - t0, 1),
               "seconds_factors_A": round(t_factors_A, 1)}
    run.finish(summary)
    for key in ("mknn/raw", "mknn/zscore", "cka/raw", "cka/zscore"):
        r = results[key]
        print(f"{key:14s} peak ({r['peak']['depth_A']:.2f}, {r['peak']['depth_B']:.2f})  dist {r['distance_to_transfer_peak']:.2f}"
              f"  rho {r['spearman_with_transfer']:+.2f}")
    print(f"transfer peak ({t_peak['depth_A']:.2f}, {t_peak['depth_B']:.2f}); {summary['seconds']}s")


if __name__ == "__main__":
    main()
