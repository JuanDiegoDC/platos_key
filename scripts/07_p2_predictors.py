#!/usr/bin/env python
"""Step 7 (P2): rotated-probe accuracy (RPA) over the layer grid of one directed pair.

The recipient's answer probe at ℓB (one ridge probe per model and layer, fitted on all the recipient's training
facts, α chosen on its validation facts; pkt.probes) is applied to the donor's validation keys from ℓA mapped with
the step-04 Procrustes map (fitted on the pair's training facts, same method as the sweep). RPA = top-1 accuracy
among the relation's candidate answers, on the pair's validation facts. Then: Spearman ρ(RPA, transfer) over cells,
the RPA-selected cell (argmax; ties to the lowest layers) and test transfer there (one patched generation on the
test pairs, GPU), compared with test transfer at the validation-selected cell.

Outputs in <out_root>/<donor>__to__<recipient>/: rpa_surface.parquet, probe_alpha.parquet, own_probe_acc.parquet,
test_outcomes_rpa_cell.parquet, summary.json.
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
from pkt.evaluate import depth_fraction, load_pair, run_swap, select_best_cell  # noqa: E402
from pkt.maps import SpanFactor, fit_procrustes_factored  # noqa: E402
from pkt.models import load_model_and_tokenizer  # noqa: E402
from pkt.pipeline import (  # noqa: E402
    ModelProbeData, fit_map, load_sweep, pair_splits, pairings, sweep_completion, transfer_surface,
)
from pkt.run import load_yaml, resolve_model, start_run  # noqa: E402
from pkt.stats import bootstrap_ci, spearman  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--donor", required=True)
    ap.add_argument("--recipient", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--unembed-run", required=True, help="results dir of step 03b (holds <model>/answers.parquet)")
    ap.add_argument("--unembed-cache", default="cache/unembed")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--label", choices=("confirmatory", "exploratory"), default=None,
                    help="override the config's label (Milestone 2: exploratory if Gate 1b failed)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    if args.label is not None:
        cfg["label"] = args.label
    seed, cap = int(cfg["seed"]), int(cfg["train_cap"])
    name = f"{args.donor}__to__{args.recipient}"
    sweep = load_sweep(os.path.join(cfg["out_root"], name))
    method = sweep["summary"].get("procrustes_method", "reference")
    cseed = sweep_completion(sweep, args.device)  # same completion and device as step 04 (DEVIATIONS.md 2026-12-03)
    run = start_run(os.path.join(args.out_root, name), {**cfg, "step": "07_p2_predictors", "donor": args.donor,
                    "recipient": args.recipient, "procrustes_method": method, "completion_seed_used": cseed,
                    "map_device": args.device if method == "span" else "cpu"}, seed=seed, force=args.force)
    facts_path = os.path.join(cfg["facts_run"], "facts.parquet")
    pair = load_pair(cfg["cache_root"], args.donor, args.recipient, facts_path)
    train, val, test = pair_splits(pair, cap, seed)
    _, test_pairs = pairings(val, test, seed)
    grid = sweep["grid"]
    layers_A, layers_B = sorted(grid.layer_A.unique()), sorted(grid.layer_B.unique())
    t0 = time.time()

    # ---- probes: recipient at every ℓB (RPA), donor at every ℓA (descriptive) --------------------------------
    rec = ModelProbeData(cfg["cache_root"], args.recipient, facts_path, args.unembed_cache, args.unembed_run, cap, seed)
    don = ModelProbeData(cfg["cache_root"], args.donor, facts_path, args.unembed_cache, args.unembed_run, cap, seed)
    probes_B, alpha_tables, own = {}, [], []
    for lB in layers_B:
        p, tab, acc = rec.fit(lB)
        probes_B[lB] = p
        alpha_tables.append(tab.assign(model=args.recipient))
        own.append({"model": args.recipient, "role": "recipient", "layer": lB, "val_acc_own_facts": acc,
                    "val_acc_pair_facts": float(rec.top1(p, pair.keys("B", val, lB), val).mean())})
    for lA in layers_A:
        p, tab, acc = don.fit(lA)
        alpha_tables.append(tab.assign(model=args.donor))
        own.append({"model": args.donor, "role": "donor", "layer": lA, "val_acc_own_facts": acc,
                    "val_acc_pair_facts": float(don.top1(p, pair.keys("A", val, lA), val).mean())})
    pd.concat(alpha_tables).to_parquet(run.path("probe_alpha.parquet"), index=False)
    pd.DataFrame(own).to_parquet(run.path("own_probe_acc.parquet"), index=False)
    t_probes = time.time() - t0

    # ---- RPA surface ------------------------------------------------------------------------------------------
    t1 = time.time()
    dev = args.device if method == "span" else None
    fac_A: dict[int, SpanFactor] = {}
    val_A = {lA: pair.keys("A", val, lA) for lA in layers_A}  # donor validation keys, read once per layer
    rows = []
    for lB in layers_B:
        K_B = pair.keys("B", train, lB)
        fB = SpanFactor(K_B, dev) if method == "span" else None
        for lA in layers_A:
            if method == "span":
                if lA not in fac_A:
                    fac_A[lA] = SpanFactor(pair.keys("A", train, lA), dev)
                m = fit_procrustes_factored(fac_A[lA], fB, cseed)
            else:
                m = fit_map(pair.keys("A", train, lA), K_B, method, None)
            ok = rec.top1(probes_B[lB], m.apply(val_A[lA]), val)
            rows.append({"layer_A": lA, "layer_B": lB, "rpa": float(ok.mean()), "n": int(ok.size)})
    fac_A.clear()
    rpa = pd.DataFrame(rows)
    rpa.to_parquet(run.path("rpa_surface.parquet"), index=False)
    t_rpa = time.time() - t1
    T = transfer_surface(grid)
    merged = rpa.merge(T, on=["layer_A", "layer_B"])
    if len(merged) != len(T):
        raise ValueError("RPA and transfer surfaces cover different cells")
    rho = spearman(merged["rpa"], merged["value"])

    # ---- test transfer at the RPA-selected cell -------------------------------------------------------------
    lA_r, lB_r = select_best_cell(rpa.rename(columns={"rpa": "acc"}))
    sel = sweep["selected"]
    same = (lA_r, lB_r) == (sel["layer_A"], sel["layer_B"])
    t2 = time.time()
    if same:  # identical computation to step 04's test evaluation; reuse its per-fact outcomes
        succ = sweep["test_outcomes"]["success"].to_numpy()
    else:
        entry = resolve_model("configs/models.yaml", args.recipient)
        model, tok = load_model_and_tokenizer(entry["hf_id"], device=args.device, attn_implementation=entry.get("attn_implementation"))
        m = fit_map(pair.keys("A", train, lA_r), pair.keys("B", train, lB_r), method, dev, cseed)
        test_d = [d for d, _ in test_pairs]
        res = run_swap(model, tok, test, test_pairs, m.apply(pair.keys("A", test, lA_r)[test_d]), layer_B=lB_r,
                       batch_size=int(cfg["batch_size"]), max_new_tokens=int(cfg["max_new_tokens"]))
        succ = res["successes"]
        del model
        torch.cuda.empty_cache()
    t_test = time.time() - t2
    pd.DataFrame({"success": succ}).to_parquet(run.path("test_outcomes_rpa_cell.parquet"), index=False)
    ci_rpa = bootstrap_ci(succ, n_boot=int(cfg["n_boot"]), seed=seed)
    test_val_sel = float(sel["test"]["mean"])
    summary = {
        "donor": args.donor, "recipient": args.recipient, "label": cfg.get("label", "confirmatory"),
        "spearman_rpa_transfer": rho, "n_cells": len(merged),
        "rpa_selected": {"layer_A": lA_r, "layer_B": lB_r, "depth_A": depth_fraction(lA_r, pair.n_layers_A),
                         "depth_B": depth_fraction(lB_r, pair.n_layers_B),
                         "rpa": float(rpa.loc[(rpa.layer_A == lA_r) & (rpa.layer_B == lB_r), "rpa"].iloc[0]),
                         "test": ci_rpa, "same_as_val_selected": same},
        "val_selected": {"layer_A": sel["layer_A"], "layer_B": sel["layer_B"], "test_mean": test_val_sel},
        "abs_diff_test_rpa_vs_val_selected": abs(ci_rpa["mean"] - test_val_sel),
        "within_5_points": bool(abs(ci_rpa["mean"] - test_val_sel) <= 0.05),
        "max_rpa": float(rpa["rpa"].max()),
        "seconds_probes": round(t_probes, 1), "seconds_rpa_surface": round(t_rpa, 1), "seconds_test_swap": round(t_test, 1),
    }
    run.finish(summary)
    print(f"{name}: rho(RPA, transfer) {rho:+.3f}; RPA cell ({lA_r}, {lB_r}) test {ci_rpa['mean']:.3f} vs "
          f"val-selected ({sel['layer_A']}, {sel['layer_B']}) {test_val_sel:.3f}; probes {t_probes:.0f}s, RPA {t_rpa:.0f}s")


if __name__ == "__main__":
    main()
