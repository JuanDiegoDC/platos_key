#!/usr/bin/env python
"""Block K: direction without symmetry, and answer or address. Every table is "exploratory (after Milestone 3)";
nothing under results/m1_*, results/m2_* or results/m3_* is written. Definitions and readings are fixed in
notes/m3x_blockk_expectation.md (committed before any computation); helpers in pkt.m3x.

  lp        Step 2 (no model). Directional linear predictivity LP_{X->Y} on every cell of each pair's map A grid,
            24 directed pairs, four variants -> results/m3x_direction/
  answer    Steps 3 and 4 (GPU, one recipient model per call). The three "stored" checks on the recipient's
            donor-only facts, recipient keys for them, and per donor: reproduction of the saved test outcomes,
            transfer / self-swap / controls at map A's selected cell on donor-only facts, the row slice, and test
            transfer at the LP-selected cell -> results/m3x_answer/
  report    Step 5. The "Block K" section of notes/m3x_report.md, paper/data/{direction,direction_surfaces,answer,
            answer_slices}.csv and their README rows, from saved runs only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt import m3, m3x  # noqa: E402
from pkt.evaluate import depth_fraction, layer_grid, load_pair, milestone2_pair_names  # noqa: E402
from pkt.pipeline import model_keys, pair_splits, pairings  # noqa: E402
from pkt.run import git_commit, load_yaml, resolve_model, start_run  # noqa: E402
from pkt.scale import OUTLIER_FACTOR, outlier_keys  # noqa: E402
from pkt.stats import bootstrap_ci, flip_share, spearman  # noqa: E402
from pkt.surfaces import peak_centroid  # noqa: E402

LABEL = "exploratory (after Milestone 3)"
CFG = "configs/m3_sweep.yaml"
SWEEP_A = {"M2": "results/m2x/scale/A_outlier_excluded", "M3": "results/m3_sweep/A_outlier_excluded"}
DIRECTION, ANSWER, DATA, LOGS, NOTES = "results/m3x_direction", "results/m3x_answer", "paper/data", "results/m3x_logs", "notes/m3x_report.md"
EXPECTATION, PRE_K = "notes/m3x_blockk_expectation.md", "55536d6"  # the expectation and the commit that recorded it
ALPHAS = (0.01, 0.1, 1.0)
PRIMARY_ALPHA = 0.1
VARIANTS = ("lp", "lp_alpha_0.01", "lp_alpha_1", "lp_no_exclusion")  # primary first
CAP_SECONDS = int(1.5 * 3600)
RECALL = "results/m3_recall"
KEY_BATCH = 16          # configs/m3_keys.yaml: the batch size of the cached keys
MIN_NOT_STORED = 50     # a pair is evaluable with at least this many not-stored donor-only facts
SCORE_BATCH = 128


def rj(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pair_names(ms: str) -> list[str]:
    return milestone2_pair_names() if ms == "M2" else m3.milestone3_pair_names()


def settings() -> tuple[str, int, int]:
    cfg = load_yaml(CFG)
    return os.path.join(cfg["facts_run"], "facts.parquet"), int(cfg["train_cap"]), int(cfg["seed"])


def cell_value(g: pd.DataFrame, a: int, b: int, col: str = "acc") -> float:
    q = g[(g.layer_A == a) & (g.layer_B == b)]
    if len(q) != 1:
        raise RuntimeError(f"cell ({a}, {b}) not found exactly once")
    return float(q.iloc[0][col])


# =================================================================================================
# Step 2: directional linear predictivity
# =================================================================================================
def cmd_lp(cache_root: str, device: str) -> None:
    import torch

    facts_path, cap, seed = settings()
    run = start_run(DIRECTION, {"step": "m3x_blockk lp", "label": LABEL, "config": CFG, "cache_root": cache_root, "device": device, "alphas": list(ALPHAS),
                                "primary": {"alpha": PRIMARY_ALPHA, "fit": "training facts map A keeps at the cell", "eval": "validation facts with no key above 5 x the "
                                            "median training-key norm of the layer, on either side"},
                                "variants": list(VARIANTS), "outlier_factor": OUTLIER_FACTOR, "sweeps": SWEEP_A, "expectation": EXPECTATION,
                                "expectation_commit": PRE_K}, seed=seed, force=True)
    peaks_csv = pd.read_csv(os.path.join(DATA, "peaks.csv"))
    pairs_csv = pd.read_csv(os.path.join(DATA, "pairs.csv")).set_index("pair")
    frames, per_pair, seconds = [], {}, {}
    for ms, root in SWEEP_A.items():
        for name in pair_names(ms):
            t0 = time.time()
            d, r = name.split("__to__")
            s = rj(os.path.join(root, name, "summary.json"))
            g = pd.read_parquet(os.path.join(root, name, "val_grid.parquet")).sort_values(["layer_A", "layer_B"]).reset_index(drop=True)
            pair = load_pair(cache_root, d, r, facts_path)
            train, val, _ = pair_splits(pair, cap, seed)
            grid_A, grid_B = sorted(int(x) for x in g.layer_A.unique()), sorted(int(x) for x in g.layer_B.unique())
            if grid_A != layer_grid(pair.n_layers_A, 1.0) or grid_B != layer_grid(pair.n_layers_B, 1.0) or len(g) != len(grid_A) * len(grid_B):
                raise RuntimeError(f"{name}: the saved validation grid is not the full-depth grid of the cached keys")
            K = {}   # (side, layer) -> (training keys, validation keys) as float64 tensors on the device
            out, ev = {}, {}
            for side, grid in (("A", grid_A), ("B", grid_B)):
                for l in grid:
                    Ktr, Kva = pair.keys(side, train, l), pair.keys(side, val, l)
                    out[(side, l)] = outlier_keys(Ktr)
                    ev[(side, l)] = m3x.eval_keep_mask(Ktr, Kva)
                    K[(side, l)] = (torch.as_tensor(Ktr, device=device), torch.as_tensor(Kva, device=device))
            rows = []
            for lA in grid_A:
                XA, XAv = K[("A", lA)]
                groups: dict[bytes, list[int]] = {}
                for lB in grid_B:
                    groups.setdefault((~(out[("A", lA)] | out[("B", lB)])).tobytes(), []).append(lB)
                full = None  # the kernel of all training facts (variant without exclusion); shared with a group that drops nothing
                res: dict[int, dict] = {lB: {} for lB in grid_B}
                for key, lBs in groups.items():
                    keep = np.frombuffer(key, dtype=bool)
                    kt = torch.as_tensor(keep.copy(), device=device)
                    kernel = m3x.RidgeKernel(XA[kt], XAv, device)
                    if keep.all():
                        full = kernel
                    for lB in lBs:
                        YB, YBv = K[("B", lB)]
                        sse, sst = kernel.row_errors(YB[kt], YBv, ALPHAS)
                        mask = ev[("A", lA)] & ev[("B", lB)]
                        res[lB] = {"n_fit": int(keep.sum()), "n_eval": int(mask.sum()), "n_eval_left_out": int((~mask).sum()),
                                   **{v: m3x._r2(sse[i][mask], sst[mask]) for v, i in (("lp_alpha_0.01", 0), ("lp", 1), ("lp_alpha_1", 2))}}
                        if keep.all():
                            res[lB]["lp_no_exclusion"] = m3x._r2(sse[1], sst)
                todo = [lB for lB in grid_B if "lp_no_exclusion" not in res[lB]]
                if todo:
                    full = full or m3x.RidgeKernel(XA, XAv, device)
                    for lB in todo:
                        sse, sst = full.row_errors(K[("B", lB)][0], K[("B", lB)][1], [PRIMARY_ALPHA])
                        res[lB]["lp_no_exclusion"] = m3x._r2(sse[0], sst)
                for lB in grid_B:
                    rows.append({"milestone": ms, "pair": name, "layer_A": lA, "layer_B": lB, "depth_A": depth_fraction(lA, pair.n_layers_A),
                                 "depth_B": depth_fraction(lB, pair.n_layers_B), **{v: res[lB][v] for v in VARIANTS}, "n_fit": res[lB]["n_fit"],
                                 "n_eval": res[lB]["n_eval"], "n_eval_left_out": res[lB]["n_eval_left_out"], "n_val": int(len(val))})
            S = pd.DataFrame(rows).merge(g[["layer_A", "layer_B", "acc", "n_train_kept"]], on=["layer_A", "layer_B"], validate="one_to_one")
            if not (S["n_fit"] == S["n_train_kept"]).all():
                raise RuntimeError(f"{name}: the fit sets differ in size from the training facts map A kept in the sweep")
            S = S.drop(columns="n_train_kept").rename(columns={"acc": "val_transfer_A"})
            frames.append(S)
            del K
            torch.cuda.empty_cache() if device != "cpu" else None

            # ---- per-pair summary -------------------------------------------------------------------------------------
            nA, nB = pair.n_layers_A, pair.n_layers_B
            surf = lambda c: S[["layer_A", "layer_B", c]].rename(columns={c: "value"})  # noqa: E731
            t_peak = peak_centroid(surf("val_transfer_A"), nA, nB)
            if not np.isclose(t_peak["depth_A"], s["peak"]["depth_A"]) or not np.isclose(t_peak["depth_B"], s["peak"]["depth_B"]):
                raise RuntimeError(f"{name}: the transfer peak recomputed here differs from the sweep's")
            lp_peak = peak_centroid(surf("lp"), nA, nB)
            q = peaks_csv[((peaks_csv.X == d) & (peaks_csv.Y == r)) | ((peaks_csv.X == r) & (peaks_csv.Y == d))]
            if len(q) != 1:
                raise RuntimeError(f"{name}: unordered pair not found once in paper/data/peaks.csv")
            cA, cB = m3.template_cell(surf("lp"))  # argmax, ties to the lowest layers
            sel = s["selected"]
            pc = pairs_csv.loc[name]
            per_pair[name] = {
                "milestone": ms, "donor": d, "recipient": r, "n_layers_A": nA, "n_layers_B": nB, "n_cells": int(len(S)), "n_train": int(len(train)),
                "n_val": int(len(val)), "n_fit_min": int(S.n_fit.min()), "n_eval_left_out_max": int(S.n_eval_left_out.max()),
                "n_eval_left_out_at_lp_cell": int(cell_value(S, cA, cB, "n_eval_left_out")), "n_cells_with_eval_left_out": int((S.n_eval_left_out > 0).sum()),
                "rho_LP": {v: spearman(S[v], S["val_transfer_A"]) for v in VARIANTS},
                "rho_T": float(pc["rho_T"]), "rho_kNN_raw": float(pc["rho_mknn_raw"]), "rho_CKA_raw": float(pc["rho_cka_raw"]),
                "lp_max": {v: float(S[v].max()) for v in VARIANTS}, "lp_min": {v: float(S[v].min()) for v in VARIANTS},
                "lp_peak": lp_peak, "transfer_peak": t_peak,
                "miss": float(np.hypot(lp_peak["depth_A"] - t_peak["depth_A"], lp_peak["depth_B"] - t_peak["depth_B"])),
                "D": float(q.iloc[0]["D"]), "D_over_2": float(q.iloc[0]["D_over_2"]),
                "lp_cell": {"layer_A": cA, "layer_B": cB, "depth_A": depth_fraction(cA, nA), "depth_B": depth_fraction(cB, nB),
                            "lp": cell_value(S, cA, cB, "lp"), "val_transfer": cell_value(S, cA, cB, "val_transfer_A")},
                "validation_cell": {"layer_A": int(sel["layer_A"]), "layer_B": int(sel["layer_B"]), "val_transfer": float(sel["val_acc"]),
                                    "lp": cell_value(S, int(sel["layer_A"]), int(sel["layer_B"]), "lp")},
                "template_cell": {"layer_A": int(pc["template_layer_A"]), "layer_B": int(pc["template_layer_B"]),
                                  "val_transfer": cell_value(S, int(pc["template_layer_A"]), int(pc["template_layer_B"]), "val_transfer_A")},
                "val_transfer_max": float(S["val_transfer_A"].max())}
            seconds[name] = round(time.time() - t0, 1)
            print(f"{name}: rho_LP {per_pair[name]['rho_LP']['lp']:+.3f}, LP max {per_pair[name]['lp_max']['lp']:.3f}, LP peak "
                  f"({lp_peak['depth_A']:.2f}, {lp_peak['depth_B']:.2f}), transfer peak ({t_peak['depth_A']:.2f}, {t_peak['depth_B']:.2f}), "
                  f"miss {per_pair[name]['miss']:.3f} vs D/2 {per_pair[name]['D_over_2']:.3f}  [{seconds[name]} s]", flush=True)

    # ---- reverse direction on the same plane: LP_{Y->X} at (donor layer of Y, recipient layer of X) --------------------------
    S = pd.concat(frames, ignore_index=True)
    rev = S[["pair", "layer_A", "layer_B", "lp"]].copy()
    rev["pair"] = rev["pair"].map(lambda p: "__to__".join(reversed(p.split("__to__"))))
    rev = rev.rename(columns={"layer_A": "layer_B", "layer_B": "layer_A", "lp": "lp_reverse"})
    S = S.merge(rev, on=["pair", "layer_A", "layer_B"], how="left", validate="one_to_one")
    if S["lp_reverse"].isna().any():
        raise RuntimeError("a cell has no reverse-direction LP")
    S.to_parquet(run.path("surfaces.parquet"), index=False)
    unordered = {}
    for name, x in per_pair.items():
        back = per_pair[f"{x['recipient']}__to__{x['donor']}"]
        # the reverse peak on this pair's axes (donor depth of X, recipient depth of Y)
        x["reverse_lp_peak"] = {"depth_A": back["lp_peak"]["depth_B"], "depth_B": back["lp_peak"]["depth_A"], "undefined": back["lp_peak"]["undefined"]}
        x["distance_between_directional_lp_peaks"] = m3.direction_distance((x["lp_peak"]["depth_A"], x["lp_peak"]["depth_B"]),
                                                                           (back["lp_peak"]["depth_A"], back["lp_peak"]["depth_B"]))
        key = " | ".join(sorted([x["donor"], x["recipient"]]))
        unordered[key] = {"milestone": x["milestone"], "distance_between_directional_lp_peaks": x["distance_between_directional_lp_peaks"], "D": x["D"]}
    names = list(per_pair)
    readings = {v: m3x.q1_reading([per_pair[n]["rho_LP"][v] for n in names], [per_pair[n]["miss"] for n in names], [per_pair[n]["D_over_2"] for n in names])
                for v in ("lp",)}
    by_ms = {ms: m3x.q1_reading([per_pair[n]["rho_LP"]["lp"] for n in names if per_pair[n]["milestone"] == ms],
                                [per_pair[n]["miss"] for n in names if per_pair[n]["milestone"] == ms],
                                [per_pair[n]["D_over_2"] for n in names if per_pair[n]["milestone"] == ms]) for ms in SWEEP_A}
    med = {v: float(np.median([per_pair[n]["rho_LP"][v] for n in names])) for v in VARIANTS}
    summary = {"label": LABEL, "expectation_commit": PRE_K, "question_1": readings["lp"], "question_1_by_milestone_descriptive": by_ms,
               "median_rho_LP_by_variant": med,
               "median_rho": {k: float(np.median([per_pair[n][k] for n in names])) for k in ("rho_T", "rho_kNN_raw", "rho_CKA_raw")},
               "unordered_pairs": unordered, "pairs": per_pair, "seconds_per_pair": seconds, "seconds_total": round(sum(seconds.values()), 1),
               "device": device, "note": "miss here is the distance from the pair's own LP peak to its own transfer peak (one direction), as the expectation fixes"}
    run.finish(summary)
    print(json.dumps({k: summary[k] for k in ("question_1", "question_1_by_milestone_descriptive", "median_rho_LP_by_variant", "median_rho", "seconds_total")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["lp", "answer", "report"])
    ap.add_argument("--cache-root", default="cache/keys")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--recipient", default=None, help="answer: the Milestone 3 recipient model to load")
    ap.add_argument("--slice", default="all", choices=["all", "not_stored", "none"], help="answer: row slice on all validation donor-only facts, "
                    "on not-stored ones only, or not at all (the cap rule's first two drops)")
    ap.add_argument("--no-self-swap-stored", action="store_true", help="answer: skip the self-swap on stored facts (the cap rule's third drop)")
    args = ap.parse_args()
    if args.command == "lp":
        cmd_lp(args.cache_root, args.device)
    elif args.command == "answer":
        if not args.recipient:
            raise SystemExit("answer needs --recipient")
        cmd_answer(args.cache_root, args.recipient, args.slice, not args.no_self_swap_stored)
    else:
        cmd_report()
