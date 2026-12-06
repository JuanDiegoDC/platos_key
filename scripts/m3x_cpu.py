#!/usr/bin/env python
"""Block I: exploratory CPU analyses after Milestone 3, from saved runs and cached keys only. Every table is
labelled "exploratory (after Milestone 3)"; nothing under results/m3_*/ is read for writing.

  position0  Step 1. Per Milestone 3 model and grid layer: position-0 facts per split and the norm of every
             position-0 training key over the median norm of the model's training keys. Per pair: the training
             facts map A drops at its selected cell and why. -> results/m3x_position0/
  inflation  Step 1b. Per model and grid layer (both milestones): keys flagged by map A's rule, how many sit at
             position 0, Frobenius inflation. Per directed pair with maps A and F: gain of A over F against the
             donor-side and recipient-side inflation at map A's selected cell. -> results/m3x_inflation/
  checks     Step 4. Test facts the seeded pairing left without a recipient prompt; what the noise-floor runs
             stored. -> results/m3x_checks/

"Flagged" = pkt.scale.outlier_keys: key norm above 5 x the median norm of the training keys it is computed on.
Position = index of the last subject token in the model's unpadded sequence (key index written by step 03).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt import m3, m3x  # noqa: E402
from pkt.evaluate import depth_fraction, layer_grid, load_pair, milestone2_pair_names  # noqa: E402
from pkt.pipeline import model_keys, pair_splits, pairings  # noqa: E402
from pkt.run import load_yaml, start_run  # noqa: E402
from pkt.scale import outlier_keys  # noqa: E402
from pkt.stats import spearman  # noqa: E402

LABEL = "exploratory (after Milestone 3)"
CFG = "configs/m3_sweep.yaml"
# milestone -> (models group in configs/models.yaml, map A sweep root, map F sweep root)
SWEEPS = {"M2": ("milestone_2", "results/m2x/scale/A_outlier_excluded", "results/m2x/span_sweep"),
          "M3": ("milestone_3", "results/m3_sweep/A_outlier_excluded", "results/m3_sweep/F_span_frobenius")}


def rj(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_md(run, name: str, lines: list[str]) -> None:
    with open(run.path(name), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def positions(cache_root: str, model: str) -> pd.DataFrame:
    d = os.path.join(cache_root, model)
    return pd.concat([pd.read_parquet(os.path.join(d, f))[["fact_id", "position"]]
                      for f in sorted(os.listdir(d)) if f.endswith(".index.parquet")], ignore_index=True)


def position_of(facts: pd.DataFrame, pos: pd.DataFrame) -> np.ndarray:
    """Token position of each fact's last subject token, aligned to the rows of `facts`."""
    p = facts[["fact_id"]].merge(pos, on="fact_id", how="left", validate="one_to_one")["position"]
    if p.isna().any():
        raise RuntimeError("facts without a position in the key index")
    return p.to_numpy(dtype=np.int64)


def models_of(group: str) -> list[str]:
    return [m["short"] for m in load_yaml("configs/models.yaml")[group]]


def pair_names(milestone: str) -> list[str]:
    return milestone2_pair_names() if milestone == "M2" else m3.milestone3_pair_names()


def fmt(x, nd: int = 1) -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


# =================================================================================================
# Step 1
# =================================================================================================
def cmd_position0(cache_root: str, out: str) -> None:
    cfg = load_yaml(CFG)
    facts_path = os.path.join(cfg["facts_run"], "facts.parquet")
    cap, seed = int(cfg["train_cap"]), int(cfg["seed"])
    run = start_run(out, {"step": "m3x_cpu position0", "label": LABEL, "config": CFG, "cache_root": cache_root}, seed=seed, force=True)
    models = models_of("milestone_3")
    pos = {m: positions(cache_root, m) for m in models}
    per_model, layer_rows, key_rows = {}, [], []
    for m in models:
        keys = model_keys(cache_root, m, facts_path)
        table = keys.table
        p_all = position_of(table, pos[m])
        by_split = {s: {"n": int((table["split"] == s).sum()), "n_position_0": int(((table["split"] == s) & (p_all == 0)).sum())}
                    for s in ("train", "val", "test")}
        train, _, _ = pair_splits(keys, cap, seed)
        p0 = position_of(train, pos[m]) == 0
        per_model[m] = {"n_recalled_primary": int(len(table)), "by_split": by_split, "n_train": int(len(train)),
                        "position_0_training_facts": train.loc[p0, ["fact_id", "relation", "subject"]].to_dict("records")}
        for l in layer_grid(keys.n_layers_A, 1.0):
            r = m3x.norm_ratios(keys.keys("A", train, l))
            row = {"model": m, "layer": l, "depth": depth_fraction(l, keys.n_layers_A), "n_train": int(len(train)),
                   "n_position_0_train": int(p0.sum()), "n_position_0_val": by_split["val"]["n_position_0"],
                   "n_position_0_test": by_split["test"]["n_position_0"],
                   "ratio_min": float(r[p0].min()) if p0.any() else float("nan"),
                   "ratio_median": float(np.median(r[p0])) if p0.any() else float("nan"),
                   "ratio_max": float(r[p0].max()) if p0.any() else float("nan"),
                   "n_position_0_train_above_5x": int((r[p0] > 5).sum()), "n_position_0_train_ge_10x": int((r[p0] >= 10).sum())}
            layer_rows.append(row)
            for i in np.flatnonzero(p0):
                key_rows.append({"model": m, "layer": l, "depth": row["depth"], "fact_id": train.iloc[i]["fact_id"],
                                 "relation": train.iloc[i]["relation"], "subject": train.iloc[i]["subject"], "norm_ratio": float(r[i])})
    layers = pd.DataFrame(layer_rows)
    layers.to_csv(run.path("position0_by_layer.csv"), index=False)
    pd.DataFrame(key_rows).to_csv(run.path("position0_keys.csv"), index=False)

    # ---- per pair: training facts map A drops at its selected cell ----------------------------------------------
    drop_rows, pair_rows = [], []
    for name in m3.milestone3_pair_names():
        d, r = name.split("__to__")
        s = rj(os.path.join(SWEEPS["M3"][1], name, "summary.json"))
        lA, lB = int(s["selected"]["layer_A"]), int(s["selected"]["layer_B"])
        pair = load_pair(cache_root, d, r, facts_path)
        train, _, _ = pair_splits(pair, cap, seed)
        rA, rB = m3x.norm_ratios(pair.keys("A", train, lA)), m3x.norm_ratios(pair.keys("B", train, lB))
        fA, fB = outlier_keys(pair.keys("A", train, lA)), outlier_keys(pair.keys("B", train, lB))
        pA, pB = position_of(train, pos[d]), position_of(train, pos[r])
        dropped = np.flatnonzero(fA | fB)
        saved = s["map_at_selected"]["excluded_fact_ids"]
        if sorted(train["fact_id"].to_numpy()[dropped].tolist()) != sorted(saved):
            raise RuntimeError(f"{name}: recomputed dropped facts differ from the sweep's excluded_fact_ids")
        n_p0 = 0
        for i in dropped:
            trig = "both" if fA[i] and fB[i] else ("donor" if fA[i] else "recipient")
            trig_p0 = bool((fA[i] and pA[i] == 0) or (fB[i] and pB[i] == 0))
            n_p0 += trig_p0
            drop_rows.append({"pair": name, "layer_A": lA, "layer_B": lB, "fact_id": train.iloc[i]["fact_id"], "subject": train.iloc[i]["subject"],
                              "relation": train.iloc[i]["relation"], "triggered_by": trig,
                              "triggering_model": {"donor": d, "recipient": r, "both": f"{d} and {r}"}[trig],
                              "position_donor": int(pA[i]), "position_recipient": int(pB[i]),
                              "norm_ratio_donor": float(rA[i]), "norm_ratio_recipient": float(rB[i]),
                              "triggering_key_at_position_0": trig_p0})
        pair_rows.append({"pair": name, "layer_A": lA, "layer_B": lB, "n_train": int(len(train)), "n_dropped": int(len(dropped)),
                          "n_dropped_donor_side": int(fA.sum()), "n_dropped_recipient_side": int(fB.sum()),
                          "n_dropped_position_0": int(n_p0),
                          "n_position_0_train_donor": int((pA == 0).sum()), "n_position_0_train_recipient": int((pB == 0).sum())})
    drops = pd.DataFrame(drop_rows)
    pairs = pd.DataFrame(pair_rows)
    drops.to_csv(run.path("dropped_at_selected_cell.csv"), index=False)
    pairs.to_csv(run.path("dropped_by_pair.csv"), index=False)
    run.write_json("position0.json", {"label": LABEL, "per_model": per_model, "per_pair": pair_rows})

    L = [f"# Position-0 keys in the four Milestone 3 models — {LABEL}", "",
         "Position 0 = the last subject token is the first token of the model's sequence. Ratio = key norm over the median norm of the "
         "model's training keys at the layer. Source: cached keys of Block H (`results/m3_keys`), sweeps `results/m3_sweep`.", "",
         "## Position-0 facts per model (recalled primary facts)", "",
         "| model | train | val | test | position-0 training subjects |", "|---|---|---|---|---|"]
    for m, r in per_model.items():
        b = r["by_split"]
        L.append(f"| {m} | " + " | ".join(f"{b[s]['n_position_0']} of {b[s]['n']}" for s in ("train", "val", "test"))
                 + f" | {', '.join(x['subject'] + ' (' + x['relation'] + ')' for x in r['position_0_training_facts']) or '–'} |")
    L += ["", "## Norm ratio of position-0 training keys per grid layer (min / median / max)", "",
          "| layer | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    all_layers = sorted(layers["layer"].unique())
    for l in all_layers:
        cells = []
        for m in models:
            q = layers[(layers.model == m) & (layers.layer == l)]
            cells.append("" if q.empty else ("–" if np.isnan(q.iloc[0]["ratio_min"]) else
                         f"{q.iloc[0]['ratio_min']:.1f} / {q.iloc[0]['ratio_median']:.1f} / {q.iloc[0]['ratio_max']:.1f}"))
        L.append(f"| {l} | " + " | ".join(cells) + " |")
    L += ["", "Summary over grid layers:", "", "| model | position-0 training keys | grid layers | layers where every position-0 key > 5× | "
          "layers where every position-0 key ≥ 10× | median over layers of the median ratio |", "|---|---|---|---|---|---|"]
    for m in models:
        q = layers[layers.model == m]
        n0 = int(q["n_position_0_train"].iloc[0])
        if n0 == 0:
            L.append(f"| {m} | 0 | {len(q)} | – | – | – |")
        else:
            L.append(f"| {m} | {n0} | {len(q)} | {int((q['n_position_0_train_above_5x'] == n0).sum())} | "
                     f"{int((q['n_position_0_train_ge_10x'] == n0).sum())} | {q['ratio_median'].median():.1f} |")
    L += ["", "## Training facts map A drops at its selected cell", "",
          "| pair | cell | training facts | dropped | flagged on donor side | flagged on recipient side | dropped whose triggering key is at position 0 |",
          "|---|---|---|---|---|---|---|"]
    for r in pair_rows:
        L.append(f"| {r['pair']} | ({r['layer_A']}, {r['layer_B']}) | {r['n_train']} | {r['n_dropped']} | {r['n_dropped_donor_side']} | "
                 f"{r['n_dropped_recipient_side']} | {r['n_dropped_position_0']} |")
    L += ["", "| pair | fact | relation | triggered by | position (donor / recipient) | norm ratio (donor / recipient) |", "|---|---|---|---|---|---|"]
    for r in drop_rows:
        L.append(f"| {r['pair']} | {r['subject']} | {r['relation']} | {r['triggering_model']} | {r['position_donor']} / {r['position_recipient']} | "
                 f"{r['norm_ratio_donor']:.1f} / {r['norm_ratio_recipient']:.1f} |")
    write_md(run, "position0.md", L)
    run.finish({"label": LABEL, "n_dropped_total": int(len(drops)), "n_dropped_position_0": int(drops["triggering_key_at_position_0"].sum()) if len(drops) else 0})
    print("\n".join(L))


# =================================================================================================
# Step 1b
# =================================================================================================
def side_stats(K: np.ndarray, pos: np.ndarray) -> dict:
    flagged = outlier_keys(K)
    inf = m3x.frobenius_inflation(K, flagged)
    r = m3x.norm_ratios(K)
    return {"n_flagged": int(flagged.sum()), "n_flagged_position_0": int((flagged & (pos == 0)).sum()), "inflation": inf["inflation"],
            "max_ratio_flagged": float(r[flagged].max()) if flagged.any() else float("nan"), "flagged": flagged}


def cmd_inflation(cache_root: str, out: str) -> None:
    cfg = load_yaml(CFG)
    facts_path = os.path.join(cfg["facts_run"], "facts.parquet")
    cap, seed = int(cfg["train_cap"]), int(cfg["seed"])
    run = start_run(out, {"step": "m3x_cpu inflation", "label": LABEL, "config": CFG, "cache_root": cache_root,
                          "sweeps": {k: {"A": v[1], "F": v[2]} for k, v in SWEEPS.items()}}, seed=seed, force=True)
    pos, layer_rows = {}, []
    for ms, (group, _, _) in SWEEPS.items():
        for m in models_of(group):
            pos[m] = positions(cache_root, m)
            keys = model_keys(cache_root, m, facts_path)
            train, _, _ = pair_splits(keys, cap, seed)
            p = position_of(train, pos[m])
            for l in layer_grid(keys.n_layers_A, 1.0):
                st = side_stats(keys.keys("A", train, l), p)
                layer_rows.append({"milestone": ms, "model": m, "layer": l, "depth": depth_fraction(l, keys.n_layers_A), "n_train": int(len(train)),
                                   "n_position_0_train": int((p == 0).sum()), "n_flagged": st["n_flagged"],
                                   "n_flagged_position_0": st["n_flagged_position_0"], "frobenius_inflation": st["inflation"]})
            print(f"{m}: done", flush=True)
    layers = pd.DataFrame(layer_rows)
    layers.to_csv(run.path("inflation_by_model_layer.csv"), index=False)

    rows, missing = [], []
    for ms, (_, rootA, rootF) in SWEEPS.items():
        for name in pair_names(ms):
            pa, pf = os.path.join(rootA, name), os.path.join(rootF, name)
            if not (os.path.exists(os.path.join(pa, "summary.json")) and os.path.exists(os.path.join(pf, "summary.json"))):
                missing.append({"milestone": ms, "pair": name})
                continue
            d, r = name.split("__to__")
            sA, sF = rj(os.path.join(pa, "summary.json")), rj(os.path.join(pf, "summary.json"))
            lA, lB = int(sA["selected"]["layer_A"]), int(sA["selected"]["layer_B"])
            fA_, fB_ = int(sF["selected"]["layer_A"]), int(sF["selected"]["layer_B"])
            gA, gF = pd.read_parquet(os.path.join(pa, "val_grid.parquet")), pd.read_parquet(os.path.join(pf, "val_grid.parquet"))
            cellA = gA[(gA.layer_A == lA) & (gA.layer_B == lB)]
            cellF = gF[(gF.layer_A == lA) & (gF.layer_B == lB)]
            if len(cellA) != 1 or len(cellF) != 1:
                raise RuntimeError(f"{name}: cell ({lA}, {lB}) not found once in both validation grids")
            pair = load_pair(cache_root, d, r, facts_path)
            train, _, _ = pair_splits(pair, cap, seed)
            pA, pB = position_of(train, pos[d]), position_of(train, pos[r])
            don, rec = side_stats(pair.keys("A", train, lA), pA), side_stats(pair.keys("B", train, lB), pB)
            n_drop = int((don["flagged"] | rec["flagged"]).sum())
            if n_drop != int(sA["map_at_selected"]["n_excluded"]):
                raise RuntimeError(f"{name}: {n_drop} flagged facts recomputed, the sweep dropped {sA['map_at_selected']['n_excluded']}")
            donF, recF = side_stats(pair.keys("A", train, fA_), pA), side_stats(pair.keys("B", train, fB_), pB)
            rows.append({"milestone": ms, "pair": name, "donor": d, "recipient": r, "n_train": int(len(train)),
                         "A_layer_A": lA, "A_layer_B": lB, "F_layer_A": fA_, "F_layer_B": fB_,
                         "val_A_at_A_cell": 100 * float(cellA.iloc[0]["acc"]), "val_F_at_A_cell": 100 * float(cellF.iloc[0]["acc"]),
                         "val_gain_at_A_cell": 100 * (float(cellA.iloc[0]["acc"]) - float(cellF.iloc[0]["acc"])),
                         "test_A_own_cell": 100 * float(sA["selected"]["test"]["mean"]), "test_F_own_cell": 100 * float(sF["selected"]["test"]["mean"]),
                         "test_gain_own_cells": 100 * (float(sA["selected"]["test"]["mean"]) - float(sF["selected"]["test"]["mean"])),
                         "n_dropped_by_A": n_drop,
                         "donor_n_flagged": don["n_flagged"], "donor_n_flagged_position_0": don["n_flagged_position_0"], "donor_inflation": don["inflation"],
                         "recipient_n_flagged": rec["n_flagged"], "recipient_n_flagged_position_0": rec["n_flagged_position_0"],
                         "recipient_inflation": rec["inflation"],
                         "donor_n_flagged_at_F_cell": donF["n_flagged"], "recipient_n_flagged_at_F_cell": recF["n_flagged"],
                         "donor_inflation_at_F_cell": donF["inflation"], "recipient_inflation_at_F_cell": recF["inflation"]})
            print(f"{name}: gain val {rows[-1]['val_gain_at_A_cell']:+.1f} test {rows[-1]['test_gain_own_cells']:+.1f}", flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(run.path("inflation_by_pair.csv"), index=False)

    # ---- Spearman across pairs ------------------------------------------------------------------------------------
    rho = {}
    for scope, sub in (("both milestones", T), ("M2", T[T.milestone == "M2"]), ("M3", T[T.milestone == "M3"])):
        rho[scope] = {"n_pairs": int(len(sub)),
                      **{f"{g}__{side}": spearman(sub[g], sub[f"{side}_inflation"])
                         for g in ("val_gain_at_A_cell", "test_gain_own_cells") for side in ("recipient", "donor")}}
    # ---- H5(b), H5(c) with "affected" measured at map A's selected cell -----------------------------------------------
    h5 = {}
    for scope, sub in (("M3", T[T.milestone == "M3"]), ("M2", T[T.milestone == "M2"]), ("both milestones", T)):
        gains = dict(zip(sub["pair"], sub["test_gain_own_cells"]))
        h5[scope] = {"at_A_cell": m3x.measured_h5(gains, {p: (int(a), int(b)) for p, a, b in zip(sub["pair"], sub["donor_n_flagged"], sub["recipient_n_flagged"])}),
                     "at_A_cell_and_F_cell": m3x.measured_h5(gains, {p: (int(a + c), int(b + e)) for p, a, b, c, e in zip(
                         sub["pair"], sub["donor_n_flagged"], sub["recipient_n_flagged"], sub["donor_n_flagged_at_F_cell"], sub["recipient_n_flagged_at_F_cell"])}),
                     "val_gain_at_A_cell__nothing_flagged": {p: float(g) for p, g, a, b in zip(sub["pair"], sub["val_gain_at_A_cell"], sub["donor_n_flagged"], sub["recipient_n_flagged"]) if a == 0 and b == 0}}
    run.write_json("inflation.json", {"label": LABEL, "pairs_left_out_no_map_F": missing, "spearman": rho, "measured_h5": h5,
                                      "note": "gain in percentage points; inflation on the pair's own training facts at map A's selected cell; "
                                              "Milestone 2 validation grids under A used stacked batches (notes/m2x_scale_report.md)"})
    figure(T, run.path("gain_vs_recipient_inflation.png"))

    L = [f"# Measured outliers against the gain of map A over map F — {LABEL}", "",
         f"Pairs: {len(T)} ({(T.milestone == 'M2').sum()} Milestone 2, {(T.milestone == 'M3').sum()} Milestone 3); left out for lack of a map F sweep: "
         f"{', '.join(x['pair'] for x in missing) or 'none'}.", "",
         "Gain in percentage points. Inflation = centred Frobenius norm of the pair's training keys over the same norm without the keys map A's rule "
         "flags, at map A's selected cell (donor at ℓA, recipient at ℓB).", "",
         "| milestone | pair | A cell | val gain at A's cell | test gain (own cells) | F cell | donor: flagged (at pos. 0), inflation | recipient: flagged (at pos. 0), inflation |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['milestone']} | {r['pair']} | ({r['A_layer_A']}, {r['A_layer_B']}) | {r['val_gain_at_A_cell']:+.1f} | {r['test_gain_own_cells']:+.1f} | "
                 f"({r['F_layer_A']}, {r['F_layer_B']}) | {r['donor_n_flagged']} ({r['donor_n_flagged_position_0']}), {r['donor_inflation']:.2f} | "
                 f"{r['recipient_n_flagged']} ({r['recipient_n_flagged_position_0']}), {r['recipient_inflation']:.2f} |")
    L += ["", "## Spearman ρ across pairs", "", "| pairs | n | val gain vs recipient inflation | val gain vs donor inflation | test gain vs recipient inflation | test gain vs donor inflation |",
          "|---|---|---|---|---|---|"]
    for scope, r in rho.items():
        L.append(f"| {scope} | {r['n_pairs']} | {fmt(r['val_gain_at_A_cell__recipient'], 2)} | {fmt(r['val_gain_at_A_cell__donor'], 2)} | "
                 f"{fmt(r['test_gain_own_cells__recipient'], 2)} | {fmt(r['test_gain_own_cells__donor'], 2)} |")
    L += ["", "## H5(b) and H5(c) with \"affected\" measured (a side is affected if map A's rule flags at least one of the pair's training keys at A's selected cell)", "",
          "(b) is close to circular under this definition: where nothing is flagged, A and F are the same map at that cell. (c) is the informative part.", "",
          "| pairs | (b) pairs with a flagged side | (b) median test gain (≥ 5) | (c) pairs with nothing flagged | (c) median abs test gain (≤ 2) | (c) with nothing flagged at F's cell either: pairs, median abs gain |",
          "|---|---|---|---|---|---|"]
    for scope, r in h5.items():
        a, s = r["at_A_cell"], r["at_A_cell_and_F_cell"]
        L.append(f"| {scope} | {len(a['b_pairs'])} | {fmt(a['b_median_gain'])} | {len(a['c_pairs'])} | {fmt(a['c_median_abs_gain'])} | "
                 f"{len(s['c_pairs'])}, {fmt(s['c_median_abs_gain'])} |")
    L += ["", "## Per model and grid layer (the model's own training facts)", "",
          "| milestone | model | grid layers | training keys | at position 0 | layers with a flagged key | max flagged at a layer | flagged keys at position 0 (share over layers) | max inflation | median inflation |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for (ms, m), q in layers.groupby(["milestone", "model"], sort=False):
        tot = int(q["n_flagged"].sum())
        L.append(f"| {ms} | {m} | {len(q)} | {int(q['n_train'].iloc[0])} | {int(q['n_position_0_train'].iloc[0])} | {int((q['n_flagged'] > 0).sum())} | "
                 f"{int(q['n_flagged'].max())} | {int(q['n_flagged_position_0'].sum())} of {tot} | {q['frobenius_inflation'].max():.2f} | {q['frobenius_inflation'].median():.2f} |")
    write_md(run, "inflation.md", L)
    run.finish({"label": LABEL, "n_pairs": int(len(T)), "pairs_left_out": missing, "spearman": rho})
    print("\n".join(L))


def figure(T: pd.DataFrame, path: str) -> None:
    """Gain of A over F against recipient-side inflation (log x); marker = milestone, colour = donor-side inflation
    (one blue ramp, log scale). Two panels because the two gains are defined on different cells."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    ink, ink2 = "#191919", "#666666"
    cmap = LinearSegmentedColormap.from_list("blue_ramp", ["#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
    norm = LogNorm(vmin=1.0, vmax=max(1.01, float(T["donor_inflation"].max())))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True, constrained_layout=True)
    panels = (("val_gain_at_A_cell", "validation gain at map A's selected cell"), ("test_gain_own_cells", "test gain, each map at its own cell"))
    for ax, (col, title) in zip(axes, panels):
        for ms, marker in (("M2", "o"), ("M3", "s")):
            q = T[T.milestone == ms]
            sc = ax.scatter(q["recipient_inflation"], q[col], c=q["donor_inflation"], cmap=cmap, norm=norm, marker=marker, s=64,
                            edgecolors="white", linewidths=1.2, zorder=3)
        ax.axhline(0, color=ink2, lw=0.8, zorder=1)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=10, color=ink, loc="left")
        ax.set_xlabel("recipient-side Frobenius inflation at map A's cell (log; 1 = nothing flagged)", fontsize=8, color=ink2)
        ax.set_ylabel("gain of map A over map F (points)", fontsize=9, color=ink2)
        ax.grid(True, color="#e6e6e6", lw=0.6, zorder=0)
        ax.tick_params(colors=ink2, labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#cccccc")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=mk, ls="", color="#338ced", markeredgecolor="white", markersize=8, label=lb)
               for mk, lb in (("o", "Milestone 2 (exploratory)"), ("s", "Milestone 3"))]
    fig.legend(handles=handles, frameon=False, fontsize=8, loc="lower left", ncol=2, bbox_to_anchor=(0.0, -0.07))
    cb = fig.colorbar(sc, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("donor-side inflation (log scale)", fontsize=9, color=ink2)
    cb.ax.tick_params(colors=ink2, labelsize=8)
    fig.suptitle(f"Gain of map A over map F against measured inflation — {LABEL}", fontsize=11, color=ink, x=0.01, ha="left")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =================================================================================================
# Step 4
# =================================================================================================
def cmd_checks(cache_root: str, out: str) -> None:
    cfg = load_yaml(CFG)
    facts_path = os.path.join(cfg["facts_run"], "facts.parquet")
    cap, seed = int(cfg["train_cap"]), int(cfg["seed"])
    run = start_run(out, {"step": "m3x_cpu checks", "label": LABEL, "config": CFG, "cache_root": cache_root}, seed=seed, force=True)
    rows, per_pair = [], []
    for name in m3.milestone3_pair_names():
        d, r = name.split("__to__")
        s = rj(os.path.join(SWEEPS["M3"][1], name, "summary.json"))
        pair = load_pair(cache_root, d, r, facts_path)
        _, val, test = pair_splits(pair, cap, seed)
        val_pairs, test_pairs = pairings(val, test, seed)
        if len(test_pairs) != int(s["n_test_pairs"]) or len(val_pairs) != int(s["n_val_pairs"]):
            raise RuntimeError(f"{name}: pairing does not reproduce the sweep's pair counts")
        for split, facts, pp in (("val", val, val_pairs), ("test", test, test_pairs)):
            u = m3x.unpaired_facts(facts, pp)
            rows.extend({"pair": name, "split": split, **x} for x in u.to_dict("records"))
            per_pair.append({"pair": name, "split": split, "n_facts": int(len(facts)), "n_pairs": int(len(pp)), "n_unpaired": int(len(u))})
    U = pd.DataFrame(rows)
    U.to_csv(run.path("unpaired_facts.csv"), index=False)
    pd.DataFrame(per_pair).to_csv(run.path("unpaired_by_pair.csv"), index=False)

    # ---- noise floor: what the batch-1 runs stored ---------------------------------------------------------------------
    nf_dir = os.path.join(SWEEPS["M3"][1], "llama-3.1-8b__to__qwen3-8b")
    nf = rj(os.path.join(nf_dir, "noise_floor.json"))
    files = sorted(os.listdir(nf_dir))
    test_cols = pd.read_parquet(os.path.join(nf_dir, "test_outcomes.parquet")).columns.tolist()
    per_fact_alt = [f for f in files if "noise" in f and f.endswith(".parquet")]
    noise = {"pair": "llama-3.1-8b__to__qwen3-8b", "noise_floor_json": nf, "files_in_run_directory": files,
             "test_outcomes_columns": test_cols, "per_fact_batch_1_outcomes_saved": bool(per_fact_alt),
             "logits_or_margins_saved": any(c in test_cols for c in ("logit", "logits", "margin")),
             "statement": "The sweep saved the batch-64 test outcomes per fact (test_outcomes.parquet) and, for the batch-1 run, only the counts "
                          "in noise_floor.json. The batch-1 per-fact outcomes, logits and margins were not stored, so the 8 facts whose outcome "
                          "changed cannot be named from saved runs. Not re-run."}
    run.write_json("noise_floor_check.json", noise)

    L = [f"# Two small checks — {LABEL}", "", "## Facts the seeded pairing left without a recipient prompt (Milestone 3 pairs)", "",
         "`pkt.evaluate.make_pairing` gives each donor fact a recipient fact of the same relation and split with a different answer; a fact with no "
         "such candidate among the pair's shared facts of that split is skipped.", "",
         "| pair | split | facts | pairs | unpaired | unpaired facts (relation: subject → answer; same-relation facts in the split) |", "|---|---|---|---|---|---|"]
    for r in per_pair:
        q = U[(U.pair == r["pair"]) & (U.split == r["split"])] if len(U) else U
        desc = "; ".join(f"{x.relation}: {x.subject} → {x.object} ({x.n_same_relation_in_split})" for x in q.itertuples())
        L.append(f"| {r['pair']} | {r['split']} | {r['n_facts']} | {r['n_pairs']} | {r['n_unpaired']} | {desc or '–'} |")
    if len(U):
        L += ["", "Reasons: " + "; ".join(f"{k}: {v}" for k, v in U["reason"].value_counts().items()) + "."]
    L += ["", "## Noise floor, llama-3.1-8b → qwen3-8b", "",
          f"`noise_floor.json`: {nf['n_flipped']} of {nf['n']} outcomes changed between batch {nf['batch_size_main']} and batch {nf['batch_size_alt']}; "
          f"accuracy {100 * nf['acc_main']:.1f}% and {100 * nf['acc_alt']:.1f}%.", "", noise["statement"]]
    write_md(run, "checks.md", L)
    run.finish({"label": LABEL, "n_unpaired_rows": int(len(U)), "noise_per_fact_saved": noise["per_fact_batch_1_outcomes_saved"]})
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["position0", "inflation", "checks"])
    ap.add_argument("--cache-root", default="cache/keys")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or {"position0": "results/m3x_position0", "inflation": "results/m3x_inflation", "checks": "results/m3x_checks"}[args.command]
    {"position0": cmd_position0, "inflation": cmd_inflation, "checks": cmd_checks}[args.command](args.cache_root, out)
