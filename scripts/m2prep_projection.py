#!/usr/bin/env python
"""Milestone 2 preparation: project the GPU-hours Milestone 2 needs from timings measured in the dress rehearsal.

Every input number is read from a saved run (rehearsal sweeps in results/m1_exploratory/sweep, the analysis
summaries in results/m1_exploratory/p1..p5, gpu_time.log) or from the models' config.json; every assumption is a
named parameter written to the output. This is an ESTIMATE, not a measurement: no Milestone 2 model has been run.

Cost model per directed pair (recipient R, donor D, n_val validation pairs):
  sweep = n_cells(D, R) × per_cell(R)        per_cell = swap time per validation pair × n_val (the CPU map is
                                              overlapped with the swap; flagged if the projected map is longer)
  rest  = fixed step-04 extras (test, self-swap, controls, noise floor) + steps 06–10, scaled like the swaps
Swap time per validation pair is scaled from the rehearsal recipient Llama-3.2-3B by parameter count (linear;
conservative, because small models leave the GPU underused) with a low end at no scaling.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.evaluate import layer_grid  # noqa: E402

# from each model's config.json (fetched 2026-12-03); parameters in billions from the model cards
M2 = {
    "qwen2.5-7b": {"layers": 28, "d": 3584, "params_b": 7.6},
    "mistral-7b-v0.3": {"layers": 32, "d": 4096, "params_b": 7.2},
    "gemma-2-9b": {"layers": 42, "d": 3584, "params_b": 9.2, "note": "eager attention (slower than sdpa)"},
    "falcon3-7b": {"layers": 28, "d": 3072, "params_b": 7.5},
}
ANCHOR = {"model": "llama-3.2-3b", "params_b": 3.2}


def parse_gpu_log(path: str) -> dict[str, int]:
    out = {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"END (.+?) rc=0 seconds=(\d+)", line.strip())
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="results/m1_exploratory")
    ap.add_argument("--n-val", type=int, nargs="+", default=[250, 400, 600],
                    help="assumed validation pairs per M2 pair (M1 had 215-261; larger models recall more)")
    ap.add_argument("--exclude-from-anchor", nargs="*", default=["granite-3.1-2b__to__llama-3.2-3b"],
                    help="rehearsal pairs whose timing is contaminated (granite->llama ran next to a CPU-heavy job)")
    ap.add_argument("--map-seconds", type=float, nargs="+", default=[1.0, 3.0, 7.7],
                    help="per-cell map time on this machine for n_train ~ 750 / 1,500 / 2,500 at M2 widths "
                         "(scripts/m2prep_* synthetic timing, notes/m2_prep.md)")
    args = ap.parse_args()
    R = args.root
    log = parse_gpu_log(os.path.join(R, "gpu_time.log"))
    rows = []
    for name in sorted(os.listdir(os.path.join(R, "sweep"))):
        g = pd.read_parquet(os.path.join(R, "sweep", name, "val_grid.parquet"))
        s = json.load(open(os.path.join(R, "sweep", name, "summary.json")))
        rows.append({"pair": name, "recipient": s["recipient"], "n_cells": len(g), "n_val": s["n_val_pairs"],
                     "swap_s_per_cell_median": float(g["seconds_swap"].median()),
                     "map_s_per_cell_median": float(g["seconds_map"].median()),
                     "sweep_s": s["sweep_seconds"], "step04_total_s": log.get(name),
                     "extras_s": (log.get(name) or np.nan) - s["sweep_seconds"]})
    meas = pd.DataFrame(rows)
    meas["swap_s_per_val_pair"] = meas["swap_s_per_cell_median"] / meas["n_val"]
    anchor = meas[(meas.recipient == ANCHOR["model"]) & (~meas.pair.isin(args.exclude_from_anchor))]
    if anchor.empty:
        raise SystemExit("no rehearsal sweep with Llama-3.2-3B as recipient")
    per_pair_anchor = float(anchor["swap_s_per_val_pair"].median())
    extras_anchor = float(anchor["extras_s"].median())
    analyses = {k: v for k, v in log.items() if k[:2] in {"06", "07", "08", "09", "10", "11"}}
    an = pd.DataFrame([{"step": k.split()[0], "pair": k.split()[1] if " " in k else "", "seconds": v} for k, v in analyses.items()])
    an_anchor = an[an.pair.str.endswith(ANCHOR["model"])].groupby("step")["seconds"].median().to_dict() if len(an) else {}

    grids = {m: len(layer_grid(c["layers"], max_depth=1.0)) for m, c in M2.items()}
    pairs = [(a, b) for a in M2 for b in M2 if a != b]
    proj = []
    for n_val in args.n_val:
        for scaling in ("none", "linear_params"):
            total = 0.0
            per = {}
            for d, r in pairs:
                f = 1.0 if scaling == "none" else M2[r]["params_b"] / ANCHOR["params_b"]
                cell = per_pair_anchor * n_val * f
                sweep = grids[d] * grids[r] * cell
                extras = extras_anchor * f * n_val / float(anchor["n_val"].median())
                gpu_analyses = sum(an_anchor.get(s, 0.0) for s in ("07", "08", "09")) * f * n_val / float(anchor["n_val"].median())
                per[f"{d}__to__{r}"] = sweep + extras + gpu_analyses
                total += per[f"{d}__to__{r}"]
            proj.append({"n_val_assumed": n_val, "swap_scaling": scaling, "gpu_hours_total": round(total / 3600, 1),
                         "max_pair_hours": round(max(per.values()) / 3600, 2), "per_cell_seconds_range":
                         [round(per_pair_anchor * n_val * (1 if scaling == "none" else min(c["params_b"] for c in M2.values()) / ANCHOR["params_b"]), 2),
                          round(per_pair_anchor * n_val * (1 if scaling == "none" else max(c["params_b"] for c in M2.values()) / ANCHOR["params_b"]), 2)]})
    out = {
        "label": "ESTIMATE (no Milestone 2 model has been run); inputs measured in the exploratory rehearsal",
        "measured_rehearsal": meas.to_dict("records"),
        "measured_analysis_seconds": an.to_dict("records"),
        "anchor_pairs": anchor["pair"].tolist(), "excluded_from_anchor": args.exclude_from_anchor,
        "anchor": {**ANCHOR, "swap_seconds_per_val_pair": per_pair_anchor, "step04_extras_seconds": extras_anchor,
                   "analysis_seconds_by_step": an_anchor},
        "m2_grids": grids, "m2_cells_total": int(sum(grids[d] * grids[r] for d, r in pairs)),
        "map_seconds_assumed": args.map_seconds,
        "map_overlap_note": "the CPU map overlaps the GPU swap; it adds wall time only where it exceeds the swap time",
        "projection": proj,
        "one_time_costs_not_included": "model downloads (~65 GB), steps 02-03 recall and keys for 4 models "
                                       "(M1: 33-72 s recall and 27-255 s keys per 1.5-3B model)",
    }
    os.makedirs(os.path.join(R, "projection"), exist_ok=True)
    with open(os.path.join(R, "projection", "projection.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(meas.to_string())
    print(pd.DataFrame(proj).to_string())
    print(f"M2 grids {grids}, cells {out['m2_cells_total']}")


if __name__ == "__main__":
    main()
