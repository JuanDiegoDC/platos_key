#!/usr/bin/env python
"""Milestone 3, step 1 (Registration 3, Section 4): build and freeze the depth template T. CPU only; no model.

Input: the Milestone 2 validation transfer surfaces under map A, all 12 directed pairs
(results/m2x/scale/A_outlier_excluded/<pair>/val_grid.parquet, Block G, commit 53f163a).
Method: pkt.m3.build_template = the Block F step 1d functions of pkt.m2x: each surface divided by its maximum,
averaged within a 10 x 10 grid of depth bins of width 0.1, the mean over the 12 pairs, the best rank-1
approximation with nonnegative signs. For a new pair T is evaluated by bilinear interpolation between bin centres
(0.05 ... 0.95), constant beyond the outer centres (pkt.m3.template_surface).

Outputs in results/m3_template/: template_T.npy (10 x 10 float64, donor bin x recipient bin), template.json (T, the
binned mean, the rank-1 factors, the per-pair binned surfaces, input file hashes, T's sha256), in_sample.json / .md
(Spearman rho of T with each Milestone 2 surface: a check, in sample), code/ (copies of this script, pkt/m3.py and
pkt/m2x.py as run), config.yaml, meta.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from pkt import m3  # noqa: E402
from pkt.evaluate import milestone2_pair_names  # noqa: E402
from pkt.pipeline import transfer_surface  # noqa: E402
from pkt.run import start_run  # noqa: E402
from pkt.stats import spearman  # noqa: E402

SRC = "results/m2x/scale/A_outlier_excluded"
OUT = "results/m3_template"


def sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main() -> None:
    run = start_run(OUT, {"step": "m3_template", "registration": "Registration 3 (https://osf.io/d37us), Section 4",
                          "source_surfaces": SRC, "source_commit": "53f163a", "n_bins": m3.N_BINS,
                          "block_f_1d_functions": "pkt.m2x.binned_normalised_surface, mean_template, rank1_template, "
                                                  "interpolate_template (commit 073e6ef)"}, seed=0, force=True)
    pairs = milestone2_pair_names()
    surfaces, inputs, dims = [], {}, {}
    for p in pairs:
        gp = os.path.join(SRC, p, "val_grid.parquet")
        with open(os.path.join(SRC, p, "summary.json"), encoding="utf-8") as f:
            s = json.load(f)
        T_p = transfer_surface(pd.read_parquet(gp))
        if len(T_p) != s["n_cells"]:
            raise RuntimeError(f"{p}: the saved grid holds {len(T_p)} cells, the summary says {s['n_cells']}")
        surfaces.append((T_p, s["n_layers_A"], s["n_layers_B"]))
        dims[p] = (s["n_layers_A"], s["n_layers_B"])
        inputs[p] = {"val_grid_sha256": sha256_file(gp), "n_cells": len(T_p), "max": float(T_p["value"].max()),
                     "n_layers_A": s["n_layers_A"], "n_layers_B": s["n_layers_B"]}
    out = m3.build_template(surfaces)
    T = out["T"]
    np.save(run.path("template_T.npy"), T)
    sha = m3.template_sha256(T)
    centres = ((np.arange(m3.N_BINS) + 0.5) / m3.N_BINS).tolist()
    run.write_json("template.json", {
        "definition": "T[i][j] = value at donor-depth bin centre i and recipient-depth bin centre j; "
                      "T = outer(f_donor, g_recipient), the best rank-1 approximation of binned_mean",
        "bin_centres": centres, "T": T.tolist(), "T_sha256_le_float64_c_order": sha,
        "template_T_npy_sha256": sha256_file(run.path("template_T.npy")),
        "binned_mean": out["binned_mean"].tolist(), "f_donor": out["f_donor"].tolist(),
        "g_recipient": out["g_recipient"].tolist(),
        "rank1_relative_residual": float(np.linalg.norm(out["binned_mean"] - T) / np.linalg.norm(out["binned_mean"])),
        "pairs": pairs, "inputs": inputs, "binned_per_pair": {p: b.tolist() for p, b in zip(pairs, out["binned"])}})

    # check (in sample): Spearman rho between T on each Milestone 2 pair's grid and that pair's surface
    rows = {}
    for p, (T_p, nA, nB) in zip(pairs, surfaces):
        S = m3.template_surface(T, nA, nB, sorted(T_p.layer_A.unique()), sorted(T_p.layer_B.unique()))
        m = S.merge(T_p, on=["layer_A", "layer_B"], suffixes=("_t", "_s"))
        if len(m) != len(T_p):
            raise RuntimeError(f"{p}: the template grid and the surface cover different cells")
        rows[p] = {"rho": spearman(m["value_t"], m["value_s"]), "template_cell": list(m3.template_cell(S)),
                   "n_cells": len(m)}
    rhos = [r["rho"] for r in rows.values()]
    insample = {"note": "in sample: T was fitted on these 12 surfaces", "per_pair": rows,
                "median": float(np.median(rhos)), "min": float(min(rhos)), "max": float(max(rhos))}
    run.write_json("in_sample.json", insample)
    L = ["# Template T: in-sample check (Milestone 2 surfaces under map A)", "",
         f"T sha256 (100 little-endian float64 values, C order): `{sha}`", "",
         "| pair | Spearman ρ(T, validation surface) | template-selected cell |", "|---|---|---|"]
    L += [f"| {p} | {r['rho']:.3f} | ({r['template_cell'][0]}, {r['template_cell'][1]}) |" for p, r in rows.items()]
    L += ["", f"Median {insample['median']:.3f}, range {insample['min']:.3f} to {insample['max']:.3f} (in sample)."]
    with open(run.path("in_sample.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    os.makedirs(run.path("code"), exist_ok=True)
    for src in (os.path.abspath(__file__), os.path.join(HERE, "..", "src", "pkt", "m3.py"), os.path.join(HERE, "..", "src", "pkt", "m2x.py")):
        shutil.copy(src, run.path("code", os.path.basename(src)))
    run.finish({"T_sha256": sha, "in_sample_rho_median": insample["median"], "in_sample_rho_min": insample["min"],
                "in_sample_rho_max": insample["max"]})
    print("\n".join(L))
    print("f_donor", np.round(out["f_donor"], 4).tolist())
    print("g_recipient", np.round(out["g_recipient"], 4).tolist())


if __name__ == "__main__":
    main()
