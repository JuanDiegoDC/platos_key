#!/usr/bin/env python
"""Step 10 (P5): peak region of the validation transfer surface and Δ = donor peak depth − recipient peak depth,
with a 95% bootstrap CI over validation facts (the same resample in every cell), for one directed pair.

Reads step 04's val_outcomes.parquet. Outputs in <out_root>/<donor>__to__<recipient>/: summary.json. CPU.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.pipeline import load_sweep  # noqa: E402
from pkt.run import load_yaml, start_run  # noqa: E402
from pkt.surfaces import p5_delta, peak_centroid, surface_from_outcomes  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--donor", required=True)
    ap.add_argument("--recipient", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--label", choices=("confirmatory", "exploratory"), default=None,
                    help="override the config's label (Milestone 2: exploratory if Gate 1b failed)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    if args.label is not None:
        cfg["label"] = args.label
    name = f"{args.donor}__to__{args.recipient}"
    sweep = load_sweep(os.path.join(cfg["out_root"], name))
    if sweep["val_outcomes"] is None:
        raise SystemExit(f"{name}: no val_outcomes.parquet (sweep run before per-fact outcomes were saved)")
    run = start_run(os.path.join(args.out_root, name), {**cfg, "step": "10_p5_peaks", "donor": args.donor,
                    "recipient": args.recipient}, seed=int(cfg["seed"]), force=args.force)
    t0 = time.time()
    s = sweep["summary"]
    nA, nB = int(s["n_layers_A"]), int(s["n_layers_B"])
    surf = surface_from_outcomes(sweep["val_outcomes"])
    # the surface from per-fact outcomes must equal the stored grid accuracies
    chk = surf.merge(sweep["grid"], on=["layer_A", "layer_B"])
    if len(chk) != len(sweep["grid"]) or (chk["value"] - chk["acc"]).abs().max() > 1e-12:
        raise ValueError("val_outcomes.parquet does not reproduce val_grid.parquet")
    r = p5_delta(sweep["val_outcomes"], nA, nB, n_boot=int(cfg["n_boot"]), seed=int(cfg["seed"]))
    summary = {"donor": args.donor, "recipient": args.recipient, "label": cfg.get("label", "confirmatory"),
               "transfer_peak": peak_centroid(surf, nA, nB), "p5": r,
               "grid_A_max_depth": float((surf.layer_A.max() + 1) / nA), "grid_B_max_depth": float((surf.layer_B.max() + 1) / nB),
               "seconds": round(time.time() - t0, 1)}
    run.finish(summary)
    print(f"{name}: Δ = {r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] (donor {r['donor_peak_depth']:.2f}, "
          f"recipient {r['recipient_peak_depth']:.2f}; {summary['transfer_peak']['n_cells']} cells in the peak region)")


if __name__ == "__main__":
    main()
