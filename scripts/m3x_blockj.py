#!/usr/bin/env python
"""Block J: last checks that need this machine's cached keys. Every table is labelled "exploratory (after
Milestone 3)"; nothing under results/m3_*/ is written.

  dodge           Step 1 (CPU, 24 pairs). On the pair's training facts: donor-side Frobenius inflation at every donor
                  grid layer, recipient-side inflation at every recipient grid layer (pkt.m3x.frobenius_inflation,
                  Block I's definition). Per pair: each side's inflation at map A's and at map F's selected cell, and
                  the smallest inflation of each side over the useful cells (map A validation transfer at least 50%
                  of the pair's maximum). -> results/m3x_dodge/, paper/data/inflation_profiles.csv
  norms           Step 2 (CPU). Norm of every cached key of every model and layer, over the median norm of the
                  model's training keys at the layer -> paper/data/key_norms.parquet. Per model and grid layer: the
                  largest ratio among unflagged training keys, the smallest among flagged ones.
  threshold-cpu   Step 2 (CPU, 24 pairs). At map A's selected cell: the training facts a 3x, 10x and 20x threshold
                  would drop, against 5x; the list of Milestone 3 test runs needed (dropped set differs from 5x's).
  threshold-gpu   Step 2 (GPU, one recipient model). For the Milestone 3 pairs into --recipient where a dropped set
                  differs: map A refitted with that threshold at the same cell and scored on test exactly as
                  scripts/m3_sweep.py does (pkt.evaluate.run_swap, batch 64, same pairing and bootstrap). The 5x run
                  is repeated first and compared with the sweep's saved per-fact outcomes.
  threshold-table Step 2. Joins the two -> results/m3x_threshold/threshold_sensitivity.csv, paper/data/.
  report          Step 3. Writes the "Block J" section of notes/m3x_report.md and the Block J part of
                  paper/data/README.md from the saved runs.

"Flagged" = pkt.scale.outlier_keys: key norm strictly above factor x the median norm of the training keys it is
computed on (factor 5 in map A). A pair's flags use the pair's training facts; a model's use its own.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt import m3, m3x  # noqa: E402
from pkt.evaluate import depth_fraction, layer_grid, load_pair, milestone2_pair_names  # noqa: E402
from pkt.pipeline import model_keys, pair_splits, pairings  # noqa: E402
from pkt.run import git_commit, load_yaml, resolve_model, start_run  # noqa: E402
from pkt.scale import OUTLIER_FACTOR, outlier_keys  # noqa: E402

LABEL = "exploratory (after Milestone 3)"
CFG = "configs/m3_sweep.yaml"
SWEEPS = {"M2": ("milestone_2", "results/m2x/scale/A_outlier_excluded", "results/m2x/span_sweep"),
          "M3": ("milestone_3", "results/m3_sweep/A_outlier_excluded", "results/m3_sweep/F_span_frobenius")}
DODGE, THR, DATA, LOGS, NOTES = "results/m3x_dodge", "results/m3x_threshold", "paper/data", "results/m3x_logs", "notes/m3x_report.md"
FACTORS = (3.0, 5.0, 10.0, 20.0)
USEFUL_SHARE = 0.5
WELL_ABOVE_ONE = 1.5      # my reading of "well above 1" in the step 1 expectation, fixed before the computation
PRE_J = "e73718e"            # commit that recorded the step 1 expectation before the computation (set after that commit)
GPU_CAP_SECONDS = 30 * 60
BOS_CACHE = "cache/keys_m3x_bos"   # Block I step 3: DeepSeek keys with its configured start token


def rj(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_md(path: str, lines: list[str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def positions(cache_root: str, model: str) -> pd.DataFrame:
    d = os.path.join(cache_root, model)
    return pd.concat([pd.read_parquet(os.path.join(d, f))[["fact_id", "position"]]
                      for f in sorted(os.listdir(d)) if f.endswith(".index.parquet")], ignore_index=True)


def models_of(group: str) -> list[str]:
    return [m["short"] for m in load_yaml("configs/models.yaml")[group]]


def pair_names(milestone: str) -> list[str]:
    return milestone2_pair_names() if milestone == "M2" else m3.milestone3_pair_names()


def settings() -> tuple[str, int, int]:
    cfg = load_yaml(CFG)
    return os.path.join(cfg["facts_run"], "facts.parquet"), int(cfg["train_cap"]), int(cfg["seed"])


def fmt(x, nd: int = 2) -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def near(x: float) -> str:
    """A norm ratio with 2 decimals, or 3 when it is within 0.05 of the 5x threshold (so 4.998 and 5.002 can be told apart)."""
    return f"{x:.3f}" if abs(x - OUTLIER_FACTOR) < 0.05 else f"{x:.2f}"


def side_class(n_donor: int, n_recipient: int) -> str:
    return {(False, False): "neither", (True, False): "donor only", (False, True): "recipient only", (True, True): "both"}[(n_donor > 0, n_recipient > 0)]


# =================================================================================================
# Step 1
# =================================================================================================
def cmd_dodge(cache_root: str) -> None:
    facts_path, cap, seed = settings()
    run = start_run(DODGE, {"step": "m3x_blockj dodge", "label": LABEL, "config": CFG, "cache_root": cache_root, "useful_share": USEFUL_SHARE,
                            "well_above_one": WELL_ABOVE_ONE, "sweeps": {k: {"A": v[1], "F": v[2]} for k, v in SWEEPS.items()}}, seed=seed, force=True)
    prof_rows, rows = [], []
    for ms, (_, rootA, rootF) in SWEEPS.items():
        for name in pair_names(ms):
            d, r = name.split("__to__")
            sA, sF = rj(os.path.join(rootA, name, "summary.json")), rj(os.path.join(rootF, name, "summary.json"))
            gA, gF = pd.read_parquet(os.path.join(rootA, name, "val_grid.parquet")), pd.read_parquet(os.path.join(rootF, name, "val_grid.parquet"))
            aA, aB = int(sA["selected"]["layer_A"]), int(sA["selected"]["layer_B"])
            fA, fB = int(sF["selected"]["layer_A"]), int(sF["selected"]["layer_B"])
            pair = load_pair(cache_root, d, r, facts_path)
            train, _, _ = pair_splits(pair, cap, seed)
            grid = {"A": sorted(int(x) for x in gA["layer_A"].unique()), "B": sorted(int(x) for x in gA["layer_B"].unique())}
            if grid["A"] != layer_grid(pair.n_layers_A, 1.0) or grid["B"] != layer_grid(pair.n_layers_B, 1.0):
                raise RuntimeError(f"{name}: the saved validation grid is not the full-depth grid of the cached keys")
            useful = m3x.useful_cells(gA, USEFUL_SHARE)
            u_layers = {"A": set(int(x) for x in useful["layer_A"]), "B": set(int(x) for x in useful["layer_B"])}
            stat: dict[str, dict[int, dict]] = {"A": {}, "B": {}}
            for side, model, nl in (("A", d, pair.n_layers_A), ("B", r, pair.n_layers_B)):
                for l in grid[side]:
                    K = pair.keys(side, train, l)
                    flagged = outlier_keys(K)
                    inf = m3x.frobenius_inflation(K, flagged)["inflation"]
                    stat[side][l] = {"n_flagged": int(flagged.sum()), "inflation": inf, "flagged": flagged}
                    prof_rows.append({"milestone": ms, "pair": name, "side": "donor" if side == "A" else "recipient", "model": model, "layer": l,
                                      "depth": depth_fraction(l, nl), "n_train": int(len(train)), "n_flagged": int(flagged.sum()), "inflation": inf,
                                      "layer_of_A_cell": l == (aA if side == "A" else aB), "layer_of_F_cell": l == (fA if side == "A" else fB),
                                      "in_a_useful_cell": l in u_layers[side],
                                      "best_val_transfer_A_at_layer": 100 * float(gA.loc[gA["layer_A" if side == "A" else "layer_B"] == l, "acc"].max())})
            n_drop = int((stat["A"][aA]["flagged"] | stat["B"][aB]["flagged"]).sum())
            if n_drop != int(sA["map_at_selected"]["n_excluded"]):
                raise RuntimeError(f"{name}: {n_drop} flagged facts recomputed, the sweep dropped {sA['map_at_selected']['n_excluded']}")

            def cell(g: pd.DataFrame, a: int, b: int) -> float:
                q = g[(g.layer_A == a) & (g.layer_B == b)]
                if len(q) != 1:
                    raise RuntimeError(f"{name}: cell ({a}, {b}) not found once")
                return 100 * float(q.iloc[0]["acc"])

            # smallest inflation of each side over the useful cells, and the best useful cell at that layer
            lo = {}
            for side, colname in (("A", "layer_A"), ("B", "layer_B")):
                l_min = min(sorted(u_layers[side]), key=lambda l: (stat[side][l]["inflation"], l))
                lo[side] = {"layer": l_min, "inflation": stat[side][l_min]["inflation"],
                            "best_val": 100 * float(useful.loc[useful[colname] == l_min, "acc"].max())}
            # the useful cell with the smallest product of the two inflations (how clean a cell map F could reach)
            both = min(((stat["A"][int(a)]["inflation"] * stat["B"][int(b)]["inflation"], -float(acc), int(a), int(b))
                        for a, b, acc in zip(useful["layer_A"], useful["layer_B"], useful["acc"])))
            rows.append({"milestone": ms, "pair": name, "donor": d, "recipient": r, "n_train": int(len(train)),
                         "flagged_side_at_A_cell": side_class(stat["A"][aA]["n_flagged"], stat["B"][aB]["n_flagged"]),
                         "donor_flagged_at_any_grid_layer": bool(any(s["n_flagged"] for s in stat["A"].values())),
                         "recipient_flagged_at_any_grid_layer": bool(any(s["n_flagged"] for s in stat["B"].values())),
                         "A_layer_A": aA, "A_layer_B": aB, "F_layer_A": fA, "F_layer_B": fB,
                         "F_donor_layer_is_later": fA > aA, "F_cell_is_useful": bool(((useful.layer_A == fA) & (useful.layer_B == fB)).any()),
                         "val_A_max": 100 * float(gA["acc"].max()), "val_A_at_F_cell": cell(gA, fA, fB), "val_F_at_F_cell": cell(gF, fA, fB),
                         "val_F_at_A_cell": cell(gF, aA, aB),
                         "donor_inflation_at_A_cell": stat["A"][aA]["inflation"], "donor_inflation_at_F_cell": stat["A"][fA]["inflation"],
                         "recipient_inflation_at_A_cell": stat["B"][aB]["inflation"], "recipient_inflation_at_F_cell": stat["B"][fB]["inflation"],
                         "donor_flagged_at_A_cell": stat["A"][aA]["n_flagged"], "donor_flagged_at_F_cell": stat["A"][fA]["n_flagged"],
                         "recipient_flagged_at_A_cell": stat["B"][aB]["n_flagged"], "recipient_flagged_at_F_cell": stat["B"][fB]["n_flagged"],
                         "n_useful_cells": int(len(useful)), "n_cells": int(len(gA)),
                         "donor_min_inflation_useful": lo["A"]["inflation"], "donor_layer_of_min": lo["A"]["layer"], "val_A_best_useful_at_that_donor_layer": lo["A"]["best_val"],
                         "recipient_min_inflation_useful": lo["B"]["inflation"], "recipient_layer_of_min": lo["B"]["layer"],
                         "val_A_best_useful_at_that_recipient_layer": lo["B"]["best_val"],
                         "cleanest_useful_cell_layer_A": both[2], "cleanest_useful_cell_layer_B": both[3],
                         "cleanest_useful_cell_donor_inflation": stat["A"][both[2]]["inflation"],
                         "cleanest_useful_cell_recipient_inflation": stat["B"][both[3]]["inflation"], "cleanest_useful_cell_val_A": -100 * both[1]})
            print(f"{name}: {rows[-1]['flagged_side_at_A_cell']}", flush=True)
    P, T = pd.DataFrame(prof_rows), pd.DataFrame(rows)
    P.to_csv(run.path("inflation_profiles.csv"), index=False)
    T.to_csv(run.path("dodge_by_pair.csv"), index=False)

    # ---- the expectation, evaluated ----------------------------------------------------------------------------------------
    don = T[T.flagged_side_at_A_cell == "donor only"]
    rec = T[T.flagged_side_at_A_cell.isin(["recipient only", "both"])]
    lower = don["donor_inflation_at_F_cell"] < don["donor_inflation_at_A_cell"]
    above = rec["recipient_min_inflation_useful"] >= WELL_ABOVE_ONE
    out = {"label": LABEL, "useful_share": USEFUL_SHARE, "well_above_one": WELL_ABOVE_ONE,
           "donor_only": {"pairs": don["pair"].tolist(), "n": int(len(don)),
                          "n_F_cell_lower_donor_inflation": int(lower.sum()), "pairs_not_lower": don.loc[~lower, "pair"].tolist(),
                          "n_F_donor_layer_later": int(don["F_donor_layer_is_later"].sum()),
                          "n_F_cell_donor_inflation_is_1": int((don["donor_flagged_at_F_cell"] == 0).sum()),
                          "median_donor_inflation_at_A_cell": float(don["donor_inflation_at_A_cell"].median()),
                          "median_donor_inflation_at_F_cell": float(don["donor_inflation_at_F_cell"].median()),
                          "n_with_a_useful_cell_without_flagged_donor_keys": int((don["donor_min_inflation_useful"] == 1.0).sum())},
           "recipient_flagged": {"pairs": rec["pair"].tolist(), "n": int(len(rec)),
                                 "n_min_over_useful_cells_at_least_threshold": int(above.sum()), "pairs_below": rec.loc[~above, "pair"].tolist(),
                                 "smallest_min_over_useful_cells": float(rec["recipient_min_inflation_useful"].min()),
                                 "median_min_over_useful_cells": float(rec["recipient_min_inflation_useful"].median()),
                                 "n_F_cell_lower_recipient_inflation": int((rec["recipient_inflation_at_F_cell"] < rec["recipient_inflation_at_A_cell"]).sum()),
                                 "n_F_cell_recipient_inflation_under_threshold": int((rec["recipient_inflation_at_F_cell"] < WELL_ABOVE_ONE).sum())}}
    run.write_json("dodge.json", out)

    L = [f"# Can map F dodge outliers by choosing another cell? — {LABEL}", "",
         "Inflation = centred Frobenius norm of the pair's training keys at a layer over the same norm without the keys map A's rule flags there "
         f"(1.00 = nothing flagged). Useful cells = cells whose map A validation transfer is at least {100 * USEFUL_SHARE:.0f}% of the pair's maximum. "
         "\"min useful\" = the smallest inflation of that side over the layers of the useful cells (in brackets: the layer, and the best map A "
         "validation transfer among useful cells at that layer).", "",
         "## Donor side", "",
         "| milestone | pair | flagged at A's cell | A cell | F cell | donor inflation at A's cell | at F's cell | min useful (layer; val) |", "|---|---|---|---|---|---|---|---|"]
    for x in rows:
        L.append(f"| {x['milestone']} | {x['pair']} | {x['flagged_side_at_A_cell']} | ({x['A_layer_A']}, {x['A_layer_B']}) | ({x['F_layer_A']}, {x['F_layer_B']}) | "
                 f"{x['donor_inflation_at_A_cell']:.2f} | {x['donor_inflation_at_F_cell']:.2f} | {x['donor_min_inflation_useful']:.2f} "
                 f"({x['donor_layer_of_min']}; {x['val_A_best_useful_at_that_donor_layer']:.1f}) |")
    L += ["", "## Recipient side", "",
          "| milestone | pair | flagged at A's cell | useful cells | recipient inflation at A's cell | at F's cell | min useful (layer; val) | map A val: max / at F's cell | map F val at its cell |",
          "|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        L.append(f"| {x['milestone']} | {x['pair']} | {x['flagged_side_at_A_cell']} | {x['n_useful_cells']} of {x['n_cells']} | {x['recipient_inflation_at_A_cell']:.2f} | "
                 f"{x['recipient_inflation_at_F_cell']:.2f} | {x['recipient_min_inflation_useful']:.2f} ({x['recipient_layer_of_min']}; "
                 f"{x['val_A_best_useful_at_that_recipient_layer']:.1f}) | {x['val_A_max']:.1f} / {x['val_A_at_F_cell']:.1f} | {x['val_F_at_F_cell']:.1f} |")
    write_md(run.path("dodge.md"), L)
    shutil.copyfile(run.path("inflation_profiles.csv"), os.path.join(DATA, "inflation_profiles.csv"))
    run.finish({"label": LABEL, "n_pairs": int(len(T)), **out})
    print("\n".join(L))
    print(json.dumps(out, indent=1))


# =================================================================================================
# Step 2, CPU
# =================================================================================================
def cmd_norms(cache_root: str) -> None:
    facts_path, cap, seed = settings()
    run = start_run(os.path.join(THR, "norms"), {"step": "m3x_blockj norms", "label": LABEL, "config": CFG, "cache_root": cache_root, "bos_cache": BOS_CACHE,
                                                 "factors": list(FACTORS)}, seed=seed, force=True)
    sources = [(ms, m, cache_root) for ms, (group, _, _) in SWEEPS.items() for m in models_of(group)]
    sources.append(("M3x-start-token", "deepseek-7b", BOS_CACHE))
    frames, gap_rows = [], []
    for ms, m, root in sources:
        keys = model_keys(root, m, facts_path)
        table = keys.table
        train, _, _ = pair_splits(keys, cap, seed)
        if len(train) != int((table["split"] == "train").sum()):
            raise RuntimeError(f"{m}: the training cap binds; the 'split' column would not name the training keys")
        is_train = (table["split"] == "train").to_numpy()
        pos = table[["fact_id"]].merge(positions(root, m), on="fact_id", how="left", validate="one_to_one")["position"]
        if pos.isna().any():
            raise RuntimeError(f"{m}: facts without a position in the key index")
        grid = set(layer_grid(keys.n_layers_A, 1.0))
        for l in range(keys.n_layers_A):
            K = keys.keys("A", table, l)
            norms = np.linalg.norm(K, axis=1)
            med = float(np.median(norms[is_train]))
            ratio = norms / med
            frames.append(pd.DataFrame({"milestone": ms, "model": m, "layer": l, "grid_layer": l in grid, "split": table["split"].to_numpy(),
                                        "fact_id": table["fact_id"].to_numpy(), "position": pos.to_numpy(dtype=np.int64), "norm": norms,
                                        "median_train_norm": med, "ratio": ratio}))
            if l in grid:
                flagged = outlier_keys(K[is_train])
                rt = m3x.norm_ratios(K[is_train])
                gap_rows.append({"milestone": ms, "model": m, "layer": l, "depth": depth_fraction(l, keys.n_layers_A), "n_train": int(is_train.sum()),
                                 **m3x.threshold_gap(rt, flagged), **{f"n_above_{f:g}x": int(outlier_keys(K[is_train], f).sum()) for f in FACTORS}})
        print(f"{ms} {m}: {len(table)} facts x {keys.n_layers_A} layers", flush=True)
    N = pd.concat(frames, ignore_index=True)
    for c in ("milestone", "model", "split"):
        N[c] = N[c].astype("category")
    N.to_parquet(os.path.join(DATA, "key_norms.parquet"), index=False, compression="zstd")
    G = pd.DataFrame(gap_rows)
    G.to_csv(run.path("gap_by_model_layer.csv"), index=False)
    per_model = []
    for (ms, m), q in G.groupby(["milestone", "model"], sort=False):
        fl = q[q.n_flagged > 0]
        per_model.append({"milestone": ms, "model": m, "grid_layers": int(len(q)), "n_train": int(q["n_train"].iloc[0]), "layers_with_flagged": int(len(fl)),
                          "max_unflagged_over_layers": float(q["max_unflagged"].max()), "layer_of_max_unflagged": int(q.loc[q["max_unflagged"].idxmax(), "layer"]),
                          "min_flagged_over_layers": float(fl["min_flagged"].min()) if len(fl) else float("nan"),
                          "layer_of_min_flagged": int(fl.loc[fl["min_flagged"].idxmin(), "layer"]) if len(fl) else None,
                          **{f"layers_where_{f:g}x_flags_another_set": int((q[f"n_above_{f:g}x"] != q["n_above_5x"]).sum()) for f in FACTORS if f != OUTLIER_FACTOR},
                          **{f"keys_above_{f:g}x_summed_over_layers": int(q[f"n_above_{f:g}x"].sum()) for f in FACTORS}})
    run.write_json("gap.json", {"label": LABEL, "per_model": per_model, "key_norms_rows": int(len(N)),
                                "key_norms_bytes": int(os.path.getsize(os.path.join(DATA, "key_norms.parquet")))})
    L = [f"# Gap around map A's 5× threshold — {LABEL}", "",
         "Ratio = key norm over the median norm of the model's own training keys at the layer; flagged = ratio above 5 (map A's rule). Over grid layers: "
         "the largest ratio among unflagged training keys and the smallest among flagged ones (with the layer). Counts of keys above a threshold "
         "are summed over grid layers (the counts under one threshold are nested in those under a smaller one, so equal sums mean equal sets at every layer).", "",
         "| milestone | model | grid layers | training keys | layers with a flagged key | largest unflagged ratio (layer) | smallest flagged ratio (layer) | keys above 3× / 5× / 10× / 20× | "
         "layers where 3× / 10× / 20× flags another set than 5× |", "|---|---|---|---|---|---|---|---|---|"]
    for x in per_model:
        L.append(f"| {x['milestone']} | {x['model']} | {x['grid_layers']} | {x['n_train']} | {x['layers_with_flagged']} | {near(x['max_unflagged_over_layers'])} ({x['layer_of_max_unflagged']}) | "
                 + (f"{near(x['min_flagged_over_layers'])} ({x['layer_of_min_flagged']})" if x["layers_with_flagged"] else "–") + " | "
                 + " / ".join(str(x[f"keys_above_{f:g}x_summed_over_layers"]) for f in FACTORS) + " | "
                 + " / ".join(str(x[f"layers_where_{f:g}x_flags_another_set"]) for f in FACTORS if f != OUTLIER_FACTOR) + " |")
    write_md(run.path("gap.md"), L)
    run.finish({"label": LABEL, "per_model": per_model})
    print("\n".join(L))
    print(f"key_norms.parquet: {len(N)} rows, {os.path.getsize(os.path.join(DATA, 'key_norms.parquet')) / 1e6:.1f} MB")


def cmd_threshold_cpu(cache_root: str) -> None:
    facts_path, cap, seed = settings()
    run = start_run(os.path.join(THR, "dropped_sets"), {"step": "m3x_blockj threshold-cpu", "label": LABEL, "config": CFG, "cache_root": cache_root,
                                                        "factors": list(FACTORS)}, seed=seed, force=True)
    rows, fact_rows, plan = [], [], []
    for ms, (_, rootA, _) in SWEEPS.items():
        for name in pair_names(ms):
            d, r = name.split("__to__")
            s = rj(os.path.join(rootA, name, "summary.json"))
            lA, lB = int(s["selected"]["layer_A"]), int(s["selected"]["layer_B"])
            pair = load_pair(cache_root, d, r, facts_path)
            train, _, _ = pair_splits(pair, cap, seed)
            K_A, K_B = pair.keys("A", train, lA), pair.keys("B", train, lB)
            rA, rB = m3x.norm_ratios(K_A), m3x.norm_ratios(K_B)
            ids = train["fact_id"].to_numpy()
            sets = {f: m3x.dropped_rows(K_A, K_B, f) for f in FACTORS}
            if sorted(ids[sets[OUTLIER_FACTOR]].tolist()) != sorted(s["map_at_selected"]["excluded_fact_ids"]):
                raise RuntimeError(f"{name}: the 5x dropped facts recomputed here differ from the sweep's excluded_fact_ids")
            base = set(sets[OUTLIER_FACTOR].tolist())
            for f in FACTORS:
                cur = set(sets[f].tolist())
                rows.append({"milestone": ms, "pair": name, "layer_A": lA, "layer_B": lB, "n_train": int(len(train)), "threshold": f, "n_dropped": len(cur),
                             "same_set_as_5x": cur == base, "n_dropped_not_under_5x": len(cur - base), "n_kept_but_dropped_under_5x": len(base - cur),
                             "dropped_fact_ids": " | ".join(ids[sorted(cur)].tolist()),
                             "differing_fact_ids": " | ".join(ids[sorted(cur ^ base)].tolist())})
                if ms == "M3" and f != OUTLIER_FACTOR and cur != base:
                    plan.append({"pair": name, "donor": d, "recipient": r, "threshold": f, "layer_A": lA, "layer_B": lB, "dropped_rows": sorted(cur)})
            for i in sorted(set(sets[min(FACTORS)].tolist())):  # every fact any threshold drops (the sets are nested)
                fact_rows.append({"milestone": ms, "pair": name, "layer_A": lA, "layer_B": lB, "fact_id": ids[i], "subject": train.iloc[i]["subject"],
                                  "relation": train.iloc[i]["relation"], "norm_ratio_donor": float(rA[i]), "norm_ratio_recipient": float(rB[i]),
                                  **{f"dropped_at_{f:g}x": bool(i in set(sets[f].tolist())) for f in FACTORS}})
            print(f"{name}: dropped " + ", ".join(f"{f:g}x {len(sets[f])}" for f in FACTORS), flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(run.path("dropped_sets.csv"), index=False)
    pd.DataFrame(fact_rows).to_csv(run.path("dropped_facts.csv"), index=False)
    run.write_json("gpu_plan.json", {"label": LABEL, "runs": plan,
                                     "note": "Milestone 3 pairs and thresholds whose dropped set at map A's selected cell differs from 5x's; thresholds of a pair "
                                             "with the same dropped set are one map and are run once"})
    run.finish({"label": LABEL, "n_rows": int(len(R)), "n_gpu_runs_listed": len(plan),
                "recipients_to_load": sorted({p["recipient"] for p in plan})})
    print(f"GPU plan: {len(plan)} (pair, threshold) entries; recipients {sorted({p['recipient'] for p in plan})}")


# =================================================================================================
# Step 2, GPU
# =================================================================================================
def cmd_threshold_gpu(cache_root: str, recipient: str) -> None:
    import torch

    from pkt import scale
    from pkt.evaluate import run_swap
    from pkt.models import load_model_and_tokenizer
    from pkt.stats import bootstrap_ci, flip_share

    cfg = load_yaml(CFG)
    facts_path, cap, seed = settings()
    bs, mnt, n_boot = int(cfg["batch_size"]), int(cfg["max_new_tokens"]), int(cfg["n_boot"])
    if recipient not in m3.milestone3_models():
        raise SystemExit(f"{recipient} is not a Milestone 3 model; Block J loads no other model")
    plan = [p for p in rj(os.path.join(THR, "dropped_sets", "gpu_plan.json"))["runs"] if p["recipient"] == recipient]
    if not plan:
        raise SystemExit(f"nothing to run into {recipient}")
    entry = resolve_model("configs/models.yaml", recipient)
    model, tok = load_model_and_tokenizer(entry["hf_id"], device="cuda", dtype=torch.bfloat16, attn_implementation=entry.get("attn_implementation"))
    for name in sorted({p["pair"] for p in plan}):
        todo = [p for p in plan if p["pair"] == name]
        d, r = name.split("__to__")
        lA, lB = todo[0]["layer_A"], todo[0]["layer_B"]
        run = start_run(os.path.join(THR, "test", name), {"step": "m3x_blockj threshold-gpu", "label": LABEL, "config": CFG, "pair": name, "layer_A": lA, "layer_B": lB,
                                                         "thresholds": [p["threshold"] for p in todo], "batch_size": bs, "max_new_tokens": mnt,
                                                         "recipient_hf_id": entry["hf_id"]}, seed=seed, force=True)
        run.record_runtime(model, tok, batch_size=bs)
        sweep_dir = os.path.join(SWEEPS["M3"][1], name)
        s = rj(os.path.join(sweep_dir, "summary.json"))
        pair = load_pair(cache_root, d, r, facts_path)
        train, val, test = pair_splits(pair, cap, seed)
        _, test_pairs = pairings(val, test, seed)
        test_d = [a for a, _ in test_pairs]
        if len(test_pairs) != int(s["n_test_pairs"]):
            raise RuntimeError(f"{name}: the pairing gives {len(test_pairs)} test pairs, the sweep had {s['n_test_pairs']}")
        K_test = pair.keys("A", test, lA)[test_d]
        ids = train["fact_id"].to_numpy()

        def evaluate(factor: float) -> tuple[dict, dict, object]:
            """Map A with `factor` at (lA, lB) through the sweep's fitter, then the sweep's test run."""
            fitter = scale.VariantFitter(lambda l: pair.keys("A", train, l), lambda l: pair.keys("B", train, l), device="cuda", factor=factor)
            m_, info = fitter.fit("A", lA, lB)
            res = run_swap(model, tok, test, test_pairs, m_.apply(K_test), layer_B=lB, batch_size=bs, max_new_tokens=mnt)
            return res, info, m_

        # 5x again, against the sweep's saved per-fact outcomes
        saved = pd.read_parquet(os.path.join(sweep_dir, "test_outcomes.parquet"))
        base, base_info, base_map = evaluate(OUTLIER_FACTOR)
        if base["donor_fact_id"] != saved["donor_fact_id"].tolist() or base["recipient_fact_id"] != saved["recipient_fact_id"].tolist():
            raise RuntimeError(f"{name}: test pairs are not those of the sweep")
        if sorted(ids[base_info["excluded_rows"]].tolist()) != sorted(s["map_at_selected"]["excluded_fact_ids"]):
            raise RuntimeError(f"{name}: the 5x refit drops other facts than the sweep")
        repro = {**flip_share(saved["success"].to_numpy(), base["successes"]), "acc_saved": float(saved["success"].mean()), "acc_rerun": base["acc"],
                 "s_saved": float(s["map_at_selected"]["s"]), "s_rerun": float(base_map.s)}
        pd.DataFrame({"donor_fact_id": base["donor_fact_id"], "recipient_fact_id": base["recipient_fact_id"], "continuation": base["continuations"],
                      "success": base["successes"]}).to_parquet(run.path("test_outcomes_5x_rerun.parquet"), index=False)
        print(f"{name}: 5x rerun acc {base['acc']:.4f}, saved {repro['acc_saved']:.4f}, outcomes changed {repro['n_flipped']}", flush=True)

        done: dict[tuple, dict] = {}
        results = []
        for p in sorted(todo, key=lambda x: x["threshold"]):
            key = tuple(p["dropped_rows"])
            if key not in done:
                res, info, m_ = evaluate(p["threshold"])
                if info["excluded_rows"] != p["dropped_rows"]:
                    raise RuntimeError(f"{name} {p['threshold']:g}x: the fit drops other rows than the CPU step listed")
                fn = f"test_outcomes_{p['threshold']:g}x.parquet"
                pd.DataFrame({"donor_fact_id": res["donor_fact_id"], "recipient_fact_id": res["recipient_fact_id"], "continuation": res["continuations"],
                              "success": res["successes"]}).to_parquet(run.path(fn), index=False)
                diff = res["successes"].astype(np.float64) - base["successes"].astype(np.float64)
                done[key] = {"run_at_threshold": p["threshold"], "outcomes_file": fn, "test": bootstrap_ci(res["successes"], n_boot=n_boot, seed=seed),
                             "s": float(m_.s), "n_excluded": int(info["n_excluded"]), "n_train_kept": int(info["n_train_kept"]),
                             "diff_vs_5x_rerun": bootstrap_ci(diff, n_boot=n_boot, seed=seed),
                             "n_outcomes_changed_vs_5x_rerun": int((res["successes"] != base["successes"]).sum()),
                             "n_outcomes_changed_vs_5x_saved": int((res["successes"] != saved["success"].to_numpy()).sum())}
            results.append({"threshold": p["threshold"], "same_map_as_threshold": done[key]["run_at_threshold"], **done[key]})
            print(f"{name}: {p['threshold']:g}x test {done[key]['test']['mean']:.4f} [{done[key]['test']['lo']:.4f}, {done[key]['test']['hi']:.4f}] "
                  f"s {done[key]['s']:.4g} (5x: s {base_map.s:.4g})", flush=True)
        run.finish({"label": LABEL, "pair": name, "layer_A": lA, "layer_B": lB, "n_test_pairs": len(test_pairs), "batch_size": bs,
                    "test_5x_saved": s["selected"]["test"], "test_5x_rerun": bootstrap_ci(base["successes"], n_boot=n_boot, seed=seed),
                    "rerun_of_5x_against_saved": repro, "thresholds": results})


def cmd_threshold_table() -> None:
    R = pd.read_csv(os.path.join(THR, "dropped_sets", "dropped_sets.csv"))
    rows = []
    for x in R.to_dict("records"):
        ms, name, f = x["milestone"], x["pair"], float(x["threshold"])
        s = rj(os.path.join(SWEEPS[ms][1], name, "summary.json"))
        t5 = s["selected"]["test"]
        row = {k: x[k] for k in ("milestone", "pair", "layer_A", "layer_B", "n_train", "threshold", "n_dropped", "same_set_as_5x",
                                 "n_dropped_not_under_5x", "n_kept_but_dropped_under_5x", "differing_fact_ids")}
        row.update({"status": "", "test_transfer": np.nan, "test_lo": np.nan, "test_hi": np.nan, "n_test_pairs": int(t5["n"]),
                    "test_transfer_5x": 100 * t5["mean"], "test_lo_5x": 100 * t5["lo"], "test_hi_5x": 100 * t5["hi"],
                    "diff_vs_5x": np.nan, "diff_lo": np.nan, "diff_hi": np.nan, "n_outcomes_changed_vs_5x": np.nan, "scale_s": np.nan,
                    "source": os.path.join(SWEEPS[ms][1], name, "summary.json")})
        if f == OUTLIER_FACTOR:
            row.update({"status": "saved sweep (map A as run)", "test_transfer": 100 * t5["mean"], "test_lo": 100 * t5["lo"], "test_hi": 100 * t5["hi"],
                        "diff_vs_5x": 0.0, "n_outcomes_changed_vs_5x": 0, "scale_s": float(s["map_at_selected"]["s"])})
        elif x["same_set_as_5x"]:
            row.update({"status": "same dropped set as 5x: identical map by construction, not run", "test_transfer": 100 * t5["mean"], "test_lo": 100 * t5["lo"],
                        "test_hi": 100 * t5["hi"], "diff_vs_5x": 0.0, "n_outcomes_changed_vs_5x": 0, "scale_s": float(s["map_at_selected"]["s"])})
        elif ms == "M2":
            row["status"] = "dropped set differs; not run (Milestone 2: CPU part only)"
        else:
            g = rj(os.path.join(THR, "test", name, "summary.json"))
            hit = [t for t in g["thresholds"] if float(t["threshold"]) == f]
            if len(hit) != 1:
                raise RuntimeError(f"{name} {f:g}x: expected one saved test run, found {len(hit)}")
            t = hit[0]
            row.update({"status": "run (test, batch 64)" + ("" if float(t["same_map_as_threshold"]) == f else f"; same dropped set as {t['same_map_as_threshold']:g}x, one run"),
                        "test_transfer": 100 * t["test"]["mean"], "test_lo": 100 * t["test"]["lo"], "test_hi": 100 * t["test"]["hi"],
                        "diff_vs_5x": 100 * t["diff_vs_5x_rerun"]["mean"], "diff_lo": 100 * t["diff_vs_5x_rerun"]["lo"], "diff_hi": 100 * t["diff_vs_5x_rerun"]["hi"],
                        "n_outcomes_changed_vs_5x": t["n_outcomes_changed_vs_5x_rerun"], "scale_s": t["s"],
                        "source": os.path.join(THR, "test", name, "summary.json")})
        rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(THR, "threshold_sensitivity.csv"), index=False)
    shutil.copyfile(os.path.join(THR, "threshold_sensitivity.csv"), os.path.join(DATA, "threshold_sensitivity.csv"))
    print(T[["milestone", "pair", "threshold", "n_dropped", "status", "test_transfer", "test_lo", "test_hi", "diff_vs_5x"]].to_string())


# =================================================================================================
# Step 3: report
# =================================================================================================
def committed_expectation() -> list[str]:
    if PRE_J is None:
        raise RuntimeError("PRE_J is not set: commit the step 1 expectation first and record its commit here")
    text = subprocess.check_output(["git", "show", f"{PRE_J}:{NOTES}"], text=True)
    m = re.search(r"^## Block J.*?\n(.*?)(?=^## |\Z)", text, flags=re.S | re.M)
    if not m:
        raise RuntimeError(f"no Block J section in {NOTES} at commit {PRE_J}")
    return ["> " + l if l else ">" for l in m.group(1).strip("\n").split("\n")]


def md_body(path: str) -> list[str]:
    """A run's markdown without its title, headings two levels down (they sit under a ### step heading)."""
    with open(path, encoding="utf-8") as f:
        lines = f.read().rstrip("\n").split("\n")
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    return [("##" + l if l.startswith("#") else l) for l in lines]


def commit_of(run_dir: str) -> str:
    g = rj(os.path.join(run_dir, "meta.json"))["git"]
    return g["commit"][:7] + (" (dirty)" if g["dirty"] else "")


def gpu_times() -> list[tuple[str, int, int]]:
    out = []
    with open(os.path.join(LOGS, "gpu_time.log"), encoding="utf-8") as f:
        for line in f:
            m = re.match(r"END (J\S+) rc=(\d+) seconds=(\d+)", line)
            if m:
                out.append((m.group(1), int(m.group(2)), int(m.group(3))))
    return out


def section() -> list[str]:
    """The "Block J" section of notes/m3x_report.md, from saved runs only."""
    dj = rj(os.path.join(DODGE, "dodge.json"))
    D = pd.read_csv(os.path.join(DODGE, "dodge_by_pair.csv"))
    gap = rj(os.path.join(THR, "norms", "gap.json"))
    S = pd.read_csv(os.path.join(THR, "threshold_sensitivity.csv"))
    do, re_ = dj["donor_only"], dj["recipient_flagged"]
    don = D[D.flagged_side_at_A_cell == "donor only"]
    rec = D[D.flagged_side_at_A_cell.isin(["recipient only", "both"])]
    arrow = lambda p: p.replace("__to__", "→")  # noqa: E731
    L = [f"## Block J — last checks that need this machine's cached keys ({LABEL})", "",
         "Two checks on the cached key arrays, which are not in git. Nothing under `results/m3_*/` or any confirmatory file was changed; the only models loaded "
         f"were Milestone 3 models. Every table is **{LABEL}**. Generated by `scripts/m3x_blockj.py report`.", "",
         "### Step 1 — can map F dodge outliers by choosing another cell?", "",
         f"Expectation, as committed before the computation (commit {PRE_J}):", ""]
    L += committed_expectation()
    L += ["", f"Run: `{DODGE}/` (commit {commit_of(DODGE)}; CPU, 24 pairs). Per-layer profiles: `paper/data/inflation_profiles.csv`.", ""]
    L += md_body(os.path.join(DODGE, "dodge.md"))
    a_met = do["n_F_cell_lower_donor_inflation"] == do["n"]
    b_met = re_["n_min_over_useful_cells_at_least_threshold"] == re_["n"]
    L += ["", "Plain statements:", "",
          f"- **Donor side (pairs where only the donor has flagged keys at A's cell, {do['n']} pairs): map F's cell has lower donor-side inflation than map A's in "
          f"{do['n_F_cell_lower_donor_inflation']} of {do['n']}** (expectation {'met' if a_met else 'not met in every pair'}); F's donor layer is later in "
          f"{do['n_F_donor_layer_later']} of {do['n']}. Median donor-side inflation {do['median_donor_inflation_at_A_cell']:.2f} at A's cell, "
          f"{do['median_donor_inflation_at_F_cell']:.2f} at F's; at F's cell no donor key is flagged in {do['n_F_cell_donor_inflation_is_1']} of {do['n']}."
          + (f" Not lower: {', '.join(arrow(p) for p in do['pairs_not_lower'])}." if do["pairs_not_lower"] else ""),
          "- Per donor-only pair (donor-side inflation at A's cell → at F's cell; smallest over useful cells): "
          + "; ".join(f"{arrow(x.pair)} {x.donor_inflation_at_A_cell:.2f} → {x.donor_inflation_at_F_cell:.2f}; {x.donor_min_inflation_useful:.2f}" for x in don.itertuples()) + ". "
          f"A useful cell with no flagged donor key exists in {do['n_with_a_useful_cell_without_flagged_donor_keys']} of {do['n']} of these pairs.",
          f"- **Recipient side (pairs where the recipient has flagged keys at A's cell, {re_['n']} pairs): the smallest recipient-side inflation over the useful cells is at least "
          f"{WELL_ABOVE_ONE} in {re_['n_min_over_useful_cells_at_least_threshold']} of {re_['n']}** (expectation {'met' if b_met else 'not met in every pair'}; "
          f"median of these minima {re_['median_min_over_useful_cells']:.2f}, smallest {re_['smallest_min_over_useful_cells']:.2f})."
          + (f" Below {WELL_ABOVE_ONE}: " + ", ".join(f"{arrow(x.pair)} ({x.recipient_min_inflation_useful:.2f} at layer {int(x.recipient_layer_of_min)}, best useful validation transfer there "
                                                      f"{x.val_A_best_useful_at_that_recipient_layer:.1f} against a maximum of {x.val_A_max:.1f})"
                                                      for x in rec[rec.recipient_min_inflation_useful < WELL_ABOVE_ONE].itertuples()) + "." if re_["pairs_below"] else ""),
          f"- In those {re_['n']} pairs, map F's own cell has lower recipient-side inflation than map A's cell in {re_['n_F_cell_lower_recipient_inflation']} and "
          f"recipient-side inflation under {WELL_ABOVE_ONE} in {re_['n_F_cell_recipient_inflation_under_threshold']}.",
          f"- The threshold {WELL_ABOVE_ONE} for \"well above 1\" is my reading, fixed in the committed expectation; the minima themselves are in the table.", ""]

    # ---- step 2 --------------------------------------------------------------------------------------------------------
    n_dir = os.path.join(THR, "norms")
    L += ["### Step 2 — sensitivity to map A's 5× threshold", "",
          f"Runs: `{n_dir}/` (commit {commit_of(n_dir)}; CPU), `{THR}/dropped_sets/` (commit {commit_of(os.path.join(THR, 'dropped_sets'))}; CPU), "
          f"`{THR}/test/<pair>/` (GPU). `paper/data/key_norms.parquet` holds {gap['key_norms_rows']} rows ({gap['key_norms_bytes'] / 1e6:.1f} MB): "
          "the norm of every cached key (all layers, all splits) of the eight models and of DeepSeek with its start token, with the ratio to the layer's median training-key norm.", ""]
    L += md_body(os.path.join(n_dir, "gap.md"))
    L += ["", "#### Dropped training facts at map A's selected cell under 3×, 5×, 10× and 20×", "",
          "| milestone | pair | cell | training facts | dropped at 3× / 5× / 10× / 20× | thresholds with another set than 5× |", "|---|---|---|---|---|---|"]
    for (ms, name), q in S.groupby(["milestone", "pair"], sort=False):
        q = q.set_index("threshold")
        diff = [f"{f:g}×" for f in FACTORS if f != OUTLIER_FACTOR and not q.loc[f, "same_set_as_5x"]]
        L.append(f"| {ms} | {name} | ({int(q.iloc[0]['layer_A'])}, {int(q.iloc[0]['layer_B'])}) | {int(q.iloc[0]['n_train'])} | "
                 + " / ".join(str(int(q.loc[f, "n_dropped"])) for f in FACTORS) + f" | {', '.join(diff) or 'none'} |")
    ran = S[S.status.str.startswith("run")]
    L += ["", "#### Test transfer where the dropped set differs (Milestone 3; same cell, batch 64, 95% bootstrap CI over test facts)", "",
          "| pair | cell | threshold | dropped | facts in one dropped set and not in the other (against 5×) | test transfer [95% CI] | 5× (saved sweep) | difference to 5× [95% CI, paired] | outcomes changed |", "|---|---|---|---|---|---|---|---|---|"]
    for x in ran.itertuples():
        L.append(f"| {x.pair} | ({x.layer_A}, {x.layer_B}) | {x.threshold:g}× | {x.n_dropped} | {x.differing_fact_ids.replace(' | ', '; ')} | {x.test_transfer:.1f} [{x.test_lo:.1f}, {x.test_hi:.1f}] | "
                 f"{x.test_transfer_5x:.1f} [{x.test_lo_5x:.1f}, {x.test_hi_5x:.1f}] | {x.diff_vs_5x:+.1f} [{x.diff_lo:+.1f}, {x.diff_hi:+.1f}] | {int(x.n_outcomes_changed_vs_5x)} of {x.n_test_pairs} |")
    if ran.empty:
        L.append("| – | – | – | – | – | – | – | – | – |")
    m3s, m2s = S[(S.milestone == "M3") & (S.threshold != OUTLIER_FACTOR)], S[(S.milestone == "M2") & (S.threshold != OUTLIER_FACTOR)]
    same3 = m3s[m3s.same_set_as_5x]
    reruns = [rj(os.path.join(THR, "test", p, "summary.json")) for p in sorted(ran["pair"].unique())]
    L += ["", "Plain statements:", "",
          "- Gap around 5× per model (largest unflagged ratio / smallest flagged ratio over grid layers, own training keys): "
          + "; ".join(f"{x['model']}" + (" (start token)" if x["milestone"] == "M3x-start-token" else "") + f" {near(x['max_unflagged_over_layers'])} / "
                      + (f"{near(x['min_flagged_over_layers'])}" if x["layers_with_flagged"] else "none flagged") for x in gap["per_model"]) + ".",
          "- Pairs whose dropped set at map A's selected cell equals the 5× set: "
          + "; ".join(f"{f:g}× " + ", ".join(f"{int(S[(S.milestone == ms) & (S.threshold == f)]['same_set_as_5x'].sum())} of {int(((S.milestone == ms) & (S.threshold == f)).sum())} ({lab})"
                                              for ms, lab in (("M3", "Milestone 3"), ("M2", "Milestone 2"))) for f in FACTORS if f != OUTLIER_FACTOR) + ".",
          f"- Milestone 3, at map A's selected cells: {len(same3)} of the {len(m3s)} (pair, threshold) combinations drop exactly the 5× set; there the map and its test transfer are "
          f"identical to the saved 5× result by construction and were not run. The other {len(m3s) - len(same3)} were run: "
          + ("; ".join(f"{arrow(x.pair)} at {x.threshold:g}× {x.test_transfer:.1f} [{x.test_lo:.1f}, {x.test_hi:.1f}] against {x.test_transfer_5x:.1f} at 5× "
                       f"(difference {x.diff_vs_5x:+.1f} [{x.diff_lo:+.1f}, {x.diff_hi:+.1f}])" for x in ran.itertuples()) or "none") + ".",
          "- Check of the procedure: the 5× map was refitted and re-run on test for each of these pairs before the other thresholds; against the sweep's saved per-fact outcomes, "
          + ("; ".join(f"{arrow(g['pair'])}: {g['rerun_of_5x_against_saved']['n_flipped']} of {g['n_test_pairs']} outcomes changed" for g in reruns) or "no pair was run")
          + ". The differences to 5× above are paired against this re-run.",
          f"- Milestone 2 (CPU part only): {int(m2s['same_set_as_5x'].sum())} of the {len(m2s)} (pair, threshold) combinations drop exactly the 5× set; the others were not run"
          + (": " + "; ".join(f"{arrow(x.pair)} {x.threshold:g}× ({x.n_dropped} dropped against {int(S[(S.pair == x.pair) & (S.threshold == OUTLIER_FACTOR)]['n_dropped'].iloc[0])})"
                              for x in m2s[~m2s.same_set_as_5x].itertuples()) if (~m2s.same_set_as_5x).any() else "") + ".", ""]

    times = gpu_times()
    total = sum(t for _, _, t in times)
    L += ["### GPU time (Block J)", "", f"From `{LOGS}/gpu_time.log` (wall-clock, including model loading); entries named `J…`.", "", "| run | seconds |", "|---|---|"]
    L += [f"| {n} | {t} |" for n, _, t in times]
    L += [f"| **total** | **{total}** ({total / 60:.1f} min of the {GPU_CAP_SECONDS // 60} min cap) |", "",
          "Step 1 and the CPU parts of step 2 used no GPU. Code: `scripts/m3x_blockj.py`, helpers in `src/pkt/m3x.py` (tests in `tests/test_m3x.py`)."]
    return L


README_J = """
## Block J files (exploratory, after Milestone 3)

Written by `scripts/m3x_blockj.py` at commit {commit} from this machine's cached keys and the saved sweeps.

| file | content | source |
|---|---|---|
| inflation_profiles.csv | per directed pair of both milestones, side (donor / recipient) and grid layer: flagged keys and Frobenius inflation on the pair's training facts (Block I's definition); `layer_of_A_cell`, `layer_of_F_cell` mark the layers of map A's and map F's selected cells; `in_a_useful_cell` marks layers that occur in a cell whose map A validation transfer is at least 50% of the pair's maximum; `best_val_transfer_A_at_layer` is the best map A validation transfer (points) over cells at that layer | `results/m3x_dodge/inflation_profiles.csv` |
| key_norms.parquet | one row per cached key ({n_norm_rows} rows): `milestone` (M2, M3, or `M3x-start-token` = DeepSeek with its configured start token, Block I step 3), `model`, `layer` (every layer; `grid_layer` marks the sweep grid), `split` (train / val / test of the facts the model recalls, primary relations), `fact_id`, `position` (token index of the last subject token), `norm` (L2 norm of the float16 cached key, computed in float64), `median_train_norm` (median norm of the model's own training keys at the layer), `ratio` = norm / median_train_norm | cached keys (`cache/keys`, `cache/keys_m3x_bos`; not in git) |
| threshold_sensitivity.csv | per directed pair of both milestones and threshold (3, 5, 10, 20) at map A's selected cell: training facts dropped, whether the set equals 5×'s, the facts that differ, `status` (saved sweep / identical by construction, not run / run / not run for Milestone 2), test transfer with 95% bootstrap CI (points), the saved 5× result, the paired difference to the 5× re-run with CI, outcomes changed, the map's scale | `results/m3x_threshold/threshold_sensitivity.csv` |

Map A's rule is applied to a **pair's** training facts (the facts both models recall), so its median differs slightly from `median_train_norm`, which uses
the model's own training facts. To reproduce a pair's flags from `key_norms.parquet`: take the rows of the two models with `split == "train"` whose `fact_id`
is in both, and compare each `norm` with 5 × the median `norm` of those rows at the layer.
"""


def cmd_report() -> None:
    sec = section()
    with open(NOTES, encoding="utf-8") as f:
        text = f.read()
    head = re.split(r"^## Block J", text, maxsplit=1, flags=re.M)[0].rstrip("\n")
    write_md(NOTES, head.split("\n") + [""] + sec)
    rp = os.path.join(DATA, "README.md")
    with open(rp, encoding="utf-8") as f:
        readme = f.read()
    readme = re.split(r"^## Block J files", readme, maxsplit=1, flags=re.M)[0].rstrip("\n") + "\n"
    n_rows = rj(os.path.join(THR, "norms", "gap.json"))["key_norms_rows"]
    with open(rp, "w", encoding="utf-8") as f:
        f.write(readme + README_J.format(commit=git_commit()["commit"], n_norm_rows=n_rows))
    print(f"{NOTES}: Block J section, {len(sec)} lines; {rp} updated")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["dodge", "norms", "threshold-cpu", "threshold-gpu", "threshold-table", "report"])
    ap.add_argument("--cache-root", default="cache/keys")
    ap.add_argument("--recipient", default=None, help="threshold-gpu: the Milestone 3 recipient model to load")
    args = ap.parse_args()
    if args.command == "dodge":
        cmd_dodge(args.cache_root)
    elif args.command == "norms":
        cmd_norms(args.cache_root)
    elif args.command == "threshold-cpu":
        cmd_threshold_cpu(args.cache_root)
    elif args.command == "threshold-gpu":
        if not args.recipient:
            raise SystemExit("threshold-gpu needs --recipient")
        cmd_threshold_gpu(args.cache_root, args.recipient)
    elif args.command == "threshold-table":
        cmd_threshold_table()
    else:
        cmd_report()
