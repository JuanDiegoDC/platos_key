#!/usr/bin/env python
"""Milestone 3 (Registration 3): CPU analyses from saved runs only.

  position0   per model: recalled primary facts whose last subject token is at sequence position 0, by split; for
              models with such training facts, the norm of those keys against the layer's median training-key norm
              at every grid layer (H5 a). -> results/m3_position0/
  gate        Gate 1c (at least 6 of 12 pairs meet the per-pair criteria under map A) and the included pairs.
              Refuses an incomplete set and refuses to run twice. -> results/m3_gate1c/
  similarity  per pair: mutual kNN (k = 10, cosine) and linear CKA on raw and z-scored keys (training statistics),
              all validation facts, every grid cell. -> results/m3_similarity/<pair>/
  decisions   H1-H5 against their thresholds. -> results/m3_decisions/decisions.{json,md}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt import m3  # noqa: E402
from pkt.evaluate import gate1b_outcome, included_pairs, layer_grid, load_pair  # noqa: E402
from pkt.metrics import KeyStats, LayerSimilarityFactors, similarity_from_factors, transform_keys  # noqa: E402
from pkt.pipeline import model_keys, pair_splits, peak_distance, transfer_surface  # noqa: E402
from pkt.run import load_yaml, start_run  # noqa: E402
from pkt.stats import spearman  # noqa: E402
from pkt.surfaces import p5_decision, peak_centroid  # noqa: E402

CFG = "configs/m3_sweep.yaml"
SWEEP = {v: os.path.join("results/m3_sweep", d) for v, d in m3.MAP_DIRS.items()}
GATE, P0, SIM, DEC, START = "results/m3_gate1c", "results/m3_position0", "results/m3_similarity", "results/m3_decisions", "results/m3_start_tokens"
VERSIONS, MEASURES = ("raw", "zscore"), ("mknn", "cka")


def rj(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_md(run, name: str, lines: list[str]) -> None:
    with open(run.path(name), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def label() -> str:
    """confirmatory if Gate 1c passed, exploratory if it failed (results/m3_gate1c/gate1c.json)."""
    return "confirmatory (Registration 3; Gate 1c passed)" if rj(os.path.join(GATE, "gate1c.json"))["gate1c"]["pass"] \
        else "exploratory (Gate 1c failed)"


def summary(pair: str, v: str = "A") -> dict:
    return rj(os.path.join(SWEEP[v], pair, "summary.json"))


def positions(cache_root: str, model: str) -> pd.DataFrame:
    d = os.path.join(cache_root, model)
    return pd.concat([pd.read_parquet(os.path.join(d, f))[["fact_id", "position"]]
                      for f in sorted(os.listdir(d)) if f.endswith(".index.parquet")], ignore_index=True)


# =================================================================================================
def cmd_position0() -> None:
    cfg = load_yaml(CFG)
    run = start_run(P0, {"step": "m3_cpu position0", "config": CFG}, seed=0, force=True)
    start = rj(os.path.join(START, "start_tokens.json"))
    out, rows = {}, []
    for m in m3.milestone3_models():
        keys = model_keys(cfg["cache_root"], m, os.path.join(cfg["facts_run"], "facts.parquet"))
        t = keys.table[["fact_id", "relation", "split", "subject"]].merge(positions(cfg["cache_root"], m), on="fact_id", how="left", validate="one_to_one")
        if t["position"].isna().any():
            raise RuntimeError(f"{m}: facts without a position in the key index")
        t["p0"] = t["position"] == 0
        by_split = {s: {"n": int((t.split == s).sum()), "n_position_0": int(t.loc[t.split == s, "p0"].sum())} for s in ("train", "val", "test")}
        train, _, _ = pair_splits(keys, int(cfg["train_cap"]), int(cfg["seed"]))
        first = train[["fact_id"]].merge(t[["fact_id", "p0"]], on="fact_id", how="left", validate="one_to_one")["p0"].to_numpy(dtype=bool)
        if int(first.sum()) != by_split["train"]["n_position_0"]:
            raise RuntimeError(f"{m}: training position-0 counts disagree")
        rec = {"adds_start_token": bool(start[m]["adds_start_token"]), "n_recalled_primary": int(len(t)), "n_position_0": int(t["p0"].sum()),
               "by_split": by_split, "n_train": int(len(train)), "n_position_0_train": int(first.sum()),
               "subjects_position_0": sorted(t.loc[t["p0"], "subject"].tolist())}
        if first.any():
            grid = layer_grid(keys.n_layers_A, 1.0)
            per_layer = []
            for l in grid:
                r = m3.position0_norm_ratios(np.linalg.norm(keys.keys("A", train, l), axis=1), first)
                per_layer.append({"layer": l, **r})
                rows.append({"model": m, "layer": l, "depth": (l + 1) / keys.n_layers_A, **r})
            mins, meds = np.array([r["min_ratio"] for r in per_layer]), np.array([r["median_ratio"] for r in per_layer])
            rec["norms"] = {"n_grid_layers": len(grid), "n_layers_every_key_ge_10x": int((mins >= 10).sum()),
                            "share_layers_every_key_ge_10x": float((mins >= 10).mean()),
                            "n_layers_median_key_ge_10x": int((meds >= 10).sum()), "share_layers_median_key_ge_10x": float((meds >= 10).mean()),
                            "median_over_layers_of_median_ratio": float(np.median(meds)), "median_over_layers_of_min_ratio": float(np.median(mins)),
                            "per_layer": per_layer}
        out[m] = rec
    aff = m3.affected_models({m: r["adds_start_token"] for m, r in out.items()}, {m: r["n_position_0_train"] for m, r in out.items()})
    run.write_json("position0.json", {"definition": "position 0 = the last subject token is the first token of the model's unpadded sequence "
                   "(key index of step 03); facts = primary facts the model recalls; training facts = those in the train split",
                   "affected_models": aff, "per_model": out})
    if rows:
        pd.DataFrame(rows).to_parquet(run.path("position0_norms.parquet"), index=False)
    L = ["# Position-0 facts per model (recalled primary facts)", "",
         "| model | start token | recalled | position 0 | train | val | test | affected (no start token, ≥ 5 in train) |", "|---|---|---|---|---|---|---|---|"]
    for m, r in out.items():
        b = r["by_split"]
        L.append(f"| {m} | {'yes' if r['adds_start_token'] else 'no'} | {r['n_recalled_primary']} | {r['n_position_0']} | "
                 + " | ".join(f"{b[s]['n_position_0']} of {b[s]['n']}" for s in ("train", "val", "test")) + f" | {'yes' if m in aff else 'no'} |")
    L += ["", "## H5 (a): position-0 training-key norms against the layer's median training-key norm", "",
          "| model | grid layers | layers where every position-0 key ≥ 10× median | layers where the median position-0 key ≥ 10× median | "
          "median over layers: smallest key / median | median over layers: median key / median |", "|---|---|---|---|---|---|"]
    for m, r in out.items():
        if "norms" in r:
            n = r["norms"]
            L.append(f"| {m} | {n['n_grid_layers']} | {n['n_layers_every_key_ge_10x']} | {n['n_layers_median_key_ge_10x']} | "
                     f"{n['median_over_layers_of_min_ratio']:.1f} | {n['median_over_layers_of_median_ratio']:.1f} |")
    write_md(run, "position0.md", L)
    run.finish({"affected_models": aff, "per_model": {m: {k: r[k] for k in ("adds_start_token", "n_position_0", "n_position_0_train", "by_split")} for m, r in out.items()}})
    print("\n".join(L))


# =================================================================================================
def cmd_gate() -> None:
    if os.path.exists(os.path.join(GATE, "gate1c.json")):
        raise SystemExit("Gate 1c has already been evaluated (results/m3_gate1c/gate1c.json); it is evaluated once")
    names = m3.milestone3_pair_names()
    missing = [p for p in names if not os.path.exists(os.path.join(SWEEP["A"], p, "summary.json"))]
    if missing:
        raise SystemExit(f"Gate 1c needs the complete set of 12 sweeps; missing: {missing}")
    S = {p: summary(p) for p in names}
    stops = {p: s["STOP"] for p, s in S.items() if "STOP" in s}
    if stops:
        raise SystemExit(f"sweeps with a stop flag: {stops}")
    run = start_run(GATE, {"step": "m3_cpu gate", "sweep_root": SWEEP["A"], "map": "A"}, seed=0, force=True)  # guarded above: gate1c.json does not exist
    gate = gate1b_outcome(S, min_pairs=6, expected_pairs=12)  # the same count rule as Gate 1b, on map A's summaries
    for p, s in S.items():
        if gate["per_pair"][p] != s["criteria"]:
            raise RuntimeError(f"{p}: recomputed criteria differ from the saved ones")
    inc = included_pairs(S, min_test=200)
    lab = "confirmatory (Registration 3; Gate 1c passed)" if gate["pass"] else "exploratory (Gate 1c failed)"
    run.write_json("gate1c.json", {"registration": "Registration 3, Section 3", "map": "A", "gate1c": gate, "included": inc,
                                   "label_for_H1_H5": lab, "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    L = [f"# Gate 1c (Registration 3): {'PASS' if gate['pass'] else 'FAIL'}: {gate['n_pass']} of {gate['n_pairs']} pairs meet the per-pair criteria under map A (needed: 6)", "",
         f"H1-H5 are reported as **{lab}**.", "",
         "| pair | test transfer % | best control % | self-swap % | > 0 | ≥ 10× control | ≥ 0.5× self-swap | criteria | test facts | included |", "|---|---|---|---|---|---|---|---|---|---|"]
    yn = lambda b: "yes" if b else "no"  # noqa: E731
    for p, s in S.items():
        c = gate["per_pair"][p]
        L.append(f"| {p} | {100 * s['selected']['test']['mean']:.1f} | {100 * s['best_control_acc']:.1f} | {100 * s['self_swap_reference_test']:.1f} | "
                 f"{yn(c['transfer_gt_0'])} | {yn(c['transfer_ge_10x_best_control'])} | {yn(c['transfer_ge_half_self_swap'])} | "
                 f"{'pass' if c['pass'] else 'FAIL'} | {s['shared_facts']['test']} | {'yes' if p in inc['included'] else 'no: ' + ', '.join(inc['excluded'][p])} |")
    L += ["", f"Included pairs (criteria met and at least 200 test facts): {len(inc['included'])} of 12."]
    write_md(run, "gate1c.md", L)
    run.finish({"pass": gate["pass"], "n_pass": gate["n_pass"], "n_included": len(inc["included"]), "label": lab})
    print("\n".join(L))


# =================================================================================================
def cmd_similarity(pair_name: str, k: int = 10) -> None:
    cfg = load_yaml(CFG)
    donor, recipient = pair_name.split("__to__")
    s = summary(pair_name)
    run = start_run(os.path.join(SIM, pair_name), {**cfg, "step": "m3_cpu similarity", "donor": donor, "recipient": recipient, "k": k,
                                                   "versions": list(VERSIONS), "measures": list(MEASURES), "label": label()}, seed=int(cfg["seed"]), force=True)
    pair = load_pair(cfg["cache_root"], donor, recipient, os.path.join(cfg["facts_run"], "facts.parquet"))
    train, val, _ = pair_splits(pair, int(cfg["train_cap"]), int(cfg["seed"]))
    t0 = time.time()

    def factors(side: str, layer: int) -> dict:
        st = KeyStats.fit(pair.keys(side, train, layer))
        V = pair.keys(side, val, layer)
        return {v: LayerSimilarityFactors.build(transform_keys(V, st, v), k=k) for v in VERSIONS}

    fac_A = {l: factors("A", l) for l in s["grid_A"]}
    rows = []
    for lB in s["grid_B"]:
        fB = factors("B", lB)
        for lA in s["grid_A"]:
            for v in VERSIONS:
                sim = similarity_from_factors(fac_A[lA][v], fB[v])
                rows += [{"layer_A": lA, "layer_B": lB, "version": v, "measure": m, "value": sim[m]} for m in MEASURES]
    sims = pd.DataFrame(rows)
    sims.to_parquet(run.path("similarity_surfaces.parquet"), index=False)
    T = transfer_surface(pd.read_parquet(os.path.join(SWEEP["A"], pair_name, "val_grid.parquet")))
    nA, nB = pair.n_layers_A, pair.n_layers_B
    res = {}
    for (m, v), g in sims.groupby(["measure", "version"]):
        g = g[["layer_A", "layer_B", "value"]].sort_values(["layer_A", "layer_B"]).reset_index(drop=True)
        mg = g.merge(T, on=["layer_A", "layer_B"], suffixes=("_sim", "_transfer"))
        if len(mg) != len(T):
            raise ValueError("similarity and transfer surfaces cover different cells")
        res[f"{m}/{v}"] = {"peak": peak_centroid(g, nA, nB), "spearman_with_transfer": spearman(mg["value_sim"], mg["value_transfer"])}
    run.finish({"donor": donor, "recipient": recipient, "label": label(), "n_val_facts": len(val), "n_train": len(train), "n_cells": len(T),
                "per_measure_version": res, "seconds": round(time.time() - t0, 1)})
    print(pair_name, {k_: round(v["spearman_with_transfer"], 3) for k_, v in res.items()}, f"{time.time() - t0:.0f}s", flush=True)


# =================================================================================================
def cmd_decisions() -> None:
    lab = label()
    gate = rj(os.path.join(GATE, "gate1c.json"))
    inc = gate["included"]["included"]
    names = m3.milestone3_pair_names()
    run = start_run(DEC, {"step": "m3_cpu decisions", "label": lab, "included": inc}, seed=0, force=True)
    T = m3.load_template()
    SA, SF = {p: summary(p, "A") for p in names}, {p: summary(p, "F") for p in names}
    p0 = rj(os.path.join(P0, "position0.json"))
    pct = lambda x: f"{100 * x:.1f}"  # noqa: E731

    # ---- H1 ------------------------------------------------------------------------------------------------------
    h1_pairs = {p: {**{k: SA[p]["delta"][k] for k in ("delta", "lo", "hi", "donor_peak_depth", "recipient_peak_depth", "n_boot_undefined")},
                    "included": p in inc} for p in names}
    h1 = p5_decision([h1_pairs[p]["delta"] for p in inc]) if inc else None

    # ---- H2 ------------------------------------------------------------------------------------------------------
    h2_pairs = {}
    for p in names:
        s = SA[p]
        Tp = transfer_surface(pd.read_parquet(os.path.join(SWEEP["A"], p, "val_grid.parquet")))
        tmpl = m3.template_surface(T, s["n_layers_A"], s["n_layers_B"], s["grid_A"], s["grid_B"])
        mg = tmpl.merge(Tp, on=["layer_A", "layer_B"], suffixes=("_t", "_s"))
        if len(mg) != len(Tp):
            raise RuntimeError(f"{p}: template and surface cover different cells")
        sim = rj(os.path.join(SIM, p, "summary.json"))["per_measure_version"]
        h2_pairs[p] = {"rho_T": spearman(mg["value_t"], mg["value_s"]), "rho_kNN": sim["mknn/raw"]["spearman_with_transfer"],
                       "rho_kNN_zscore": sim["mknn/zscore"]["spearman_with_transfer"], "rho_CKA": sim["cka/raw"]["spearman_with_transfer"],
                       "rho_CKA_zscore": sim["cka/zscore"]["spearman_with_transfer"], "included": p in inc}
        h2_pairs[p]["gap"] = h2_pairs[p]["rho_T"] - h2_pairs[p]["rho_kNN"]
    h2 = m3.h2_decision([h2_pairs[p]["rho_T"] for p in inc], [h2_pairs[p]["rho_kNN"] for p in inc]) if inc else None
    if h2:
        h2["medians_alongside"] = {k: float(np.nanmedian([h2_pairs[p][k] for p in inc])) for k in ("rho_kNN_zscore", "rho_CKA", "rho_CKA_zscore")}

    # ---- H3 ------------------------------------------------------------------------------------------------------
    h3_pairs = {}
    for p in names:
        s, tc = SA[p], SA[p]["template_cell"]
        if tc["template_sha256"] != m3.template_sha256(T):
            raise RuntimeError(f"{p}: the sweep used another template")
        h3_pairs[p] = {"template_cell": [tc["layer_A"], tc["layer_B"]], "template_depths": [tc["depth_A"], tc["depth_B"]],
                       "template_test": tc["test"]["mean"], "template_lo": tc["test"]["lo"], "template_hi": tc["test"]["hi"],
                       "val_cell": [s["selected"]["layer_A"], s["selected"]["layer_B"]], "val_test": s["selected"]["test"]["mean"],
                       "difference_points": 100 * (tc["test"]["mean"] - s["selected"]["test"]["mean"]),
                       "ratio": tc["test"]["mean"] / s["selected"]["test"]["mean"] if s["selected"]["test"]["mean"] > 0 else None,
                       "included": p in inc}
    h3 = m3.h3_decision([h3_pairs[p]["template_test"] for p in inc], [h3_pairs[p]["val_test"] for p in inc]) if inc else None

    # ---- H4 ------------------------------------------------------------------------------------------------------
    models = m3.milestone3_models()
    h4_pairs = {}
    for i, x in enumerate(models):
        for y in models[i + 1:]:
            xy, yx = f"{x}__to__{y}", f"{y}__to__{x}"
            pk = lambda p: (SA[p]["peak"]["depth_A"], SA[p]["peak"]["depth_B"])  # noqa: E731
            D = m3.direction_distance(pk(xy), pk(yx))
            rec = {"both_included": xy in inc and yx in inc, "peak_xy_on_plane": list(pk(xy)), "peak_yx_on_plane": [pk(yx)[1], pk(yx)[0]],
                   "D": D, "floor_D_over_2": D / 2, "misses": {}}
            sim, sim_rev = rj(os.path.join(SIM, xy, "summary.json"))["per_measure_version"], rj(os.path.join(SIM, yx, "summary.json"))["per_measure_version"]
            for key in ("mknn/raw", "mknn/zscore", "cka/raw", "cka/zscore"):
                sp, sr = sim[key]["peak"], sim_rev[key]["peak"]
                if abs(sp["depth_A"] - sr["depth_B"]) > 1e-9 or abs(sp["depth_B"] - sr["depth_A"]) > 1e-9:
                    raise RuntimeError(f"{xy} {key}: the two directions' similarity peaks are not transposes of each other")
                rec["misses"][key] = {"score_peak": [sp["depth_A"], sp["depth_B"]], "mean_miss": m3.symmetric_miss((sp["depth_A"], sp["depth_B"]), pk(xy), pk(yx)),
                                      "miss_to_xy": peak_distance(sp, SA[xy]["peak"]),
                                      "miss_to_yx": float(np.hypot(sp["depth_A"] - pk(yx)[1], sp["depth_B"] - pk(yx)[0]))}
            h4_pairs[f"{x}|{y}"] = rec
    h4 = m3.h4_decision([r["D"] for r in h4_pairs.values() if r["both_included"]])

    # ---- H5 ------------------------------------------------------------------------------------------------------
    bos = {m: p0["per_model"][m]["adds_start_token"] for m in models}
    aff = m3.affected_models(bos, {m: p0["per_model"][m]["n_position_0_train"] for m in models})
    if aff != p0["affected_models"]:
        raise RuntimeError("affected models disagree with results/m3_position0")
    shares = {m: p0["per_model"][m]["norms"]["share_layers_every_key_ge_10x"] for m in aff}
    h5_pairs = {p: {"A_cell": [SA[p]["selected"]["layer_A"], SA[p]["selected"]["layer_B"]], "A_test": SA[p]["selected"]["test"]["mean"],
                    "F_cell": [SF[p]["selected"]["layer_A"], SF[p]["selected"]["layer_B"]], "F_test": SF[p]["selected"]["test"]["mean"],
                    "gain_points": 100 * (SA[p]["selected"]["test"]["mean"] - SF[p]["selected"]["test"]["mean"]),
                    "involves_affected_model": any(m in aff for m in p.split("__to__")),
                    "both_start_token": all(bos[m] for m in p.split("__to__")), "included": p in inc} for p in names}
    pm = {p: tuple(p.split("__to__")) for p in names}
    h5 = m3.h5_decision(aff, shares, {p: h5_pairs[p]["gain_points"] for p in inc}, pm, bos)
    h5_all = m3.h5_decision(aff, shares, {p: h5_pairs[p]["gain_points"] for p in names}, pm, bos)
    h5["alongside_all_12_pairs"] = {k: h5_all[k] for k in ("b_median_gain", "b_pairs", "c_median_abs_gain", "c_pairs")}
    h5["start_token"] = bos
    h5["position0_train_counts"] = {m: p0["per_model"][m]["n_position_0_train"] for m in models}
    h5["a_per_model"] = {m: {k: p0["per_model"][m]["norms"][k] for k in ("n_grid_layers", "n_layers_every_key_ge_10x", "share_layers_every_key_ge_10x",
                                                                         "n_layers_median_key_ge_10x", "median_over_layers_of_median_ratio",
                                                                         "median_over_layers_of_min_ratio")} for m in aff}

    out = {"label": lab, "registration": "Registration 3 (https://osf.io/d37us), Section 3", "template_sha256": m3.template_sha256(T),
           "gate1c": {k: gate["gate1c"][k] for k in ("pass", "n_pass", "n_pairs", "passing")}, "included": inc,
           "excluded": gate["included"]["excluded"],
           "H1": {"decision": h1, "per_pair": h1_pairs}, "H2": {"decision": h2, "per_pair": h2_pairs},
           "H3": {"decision": h3, "per_pair": h3_pairs}, "H4": {"decision": h4, "per_unordered_pair": h4_pairs},
           "H5": {"decision": h5, "per_pair": h5_pairs}}
    run.write_json("decisions.json", out)

    def verdict(d, key="support") -> str:
        if d is None or d.get(key) is None:
            return "untestable"
        return "SUPPORTED" if d[key] else "NOT SUPPORTED"

    yn = lambda b: "untestable" if b is None else ("met" if b else "not met")  # noqa: E731
    star = lambda p: "" if p in inc else " (not included)"  # noqa: E731
    L = [f"# Milestone 3 decisions (Registration 3) — {lab}", "",
         f"Gate 1c: {'PASS' if gate['gate1c']['pass'] else 'FAIL'} ({gate['gate1c']['n_pass']} of 12 pairs meet the per-pair criteria under map A). "
         f"Included pairs: {len(inc)} of 12" + (f"; left out: {', '.join(f'{p} ({chr(44).join(r)})' for p, r in gate['included']['excluded'].items())}." if gate["included"]["excluded"] else "."),
         f"Template T sha256 `{m3.template_sha256(T)}`. Thresholds are inclusive. Decisions use included pairs only; other pairs are listed and marked.", "",
         "| hypothesis | verdict | criteria |", "|---|---|---|"]
    if h1:
        L.append(f"| H1 read late, write early | **{verdict(h1)}** | median Δ {h1['median_delta']:+.3f} (≥ 0.15: {yn(h1['a_median_ge_0.15'])}); "
                 f"Δ > 0 in {100 * h1['share_positive']:.0f}% of {h1['n_pairs']} pairs (≥ 75%: {yn(h1['b_share_positive_ge_0.75'])}) |")
        L.append(f"| H2 relative depth predicts transfer | **{verdict(h2)}** | (a) median ρ_T {h2['median_rho_T']:.3f} (≥ 0.70: {yn(h2['a_median_rho_T_ge_0.70'])}); "
                 f"(b) ρ_T − ρ_kNN ≥ 0.30 in {h2['n_gap_ge_0.30']} of {h2['n_pairs']} pairs (≥ 75%: {yn(h2['b_gap_ge_0.30_in_75pct'])}); median ρ_kNN {h2['median_rho_kNN']:.3f} |")
        L.append(f"| H3 good layers without a search | **{verdict(h3)}** | (a) within 5 points in {h3['n_within_5_points']} of {h3['n_pairs']} pairs (≥ 50%: {yn(h3['a_within_5_points_in_50pct'])}); "
                 f"(b) median ratio {h3['median_ratio']:.3f} (≥ 0.80: {yn(h3['b_median_ratio_ge_0.80'])}) |")
    else:
        L += ["| H1 | untestable | no included pair |", "| H2 | untestable | no included pair |", "| H3 | untestable | no included pair |"]
    L.append(f"| H4 the two directions peak far apart | **{verdict(h4)}** | " + (f"D ≥ 0.30 in {h4['n_D_ge_0.30']} of {h4['n_unordered_pairs']} unordered pairs (≥ 75%); D from {h4['min_D']:.2f} to {h4['max_D']:.2f} |"
             if h4["testable"] else f"{h4['n_unordered_pairs']} unordered pair(s) with both directions included; at least two are needed |"))
    L.append(f"| H5 missing start tokens distort map F | **{verdict(h5)}**" + (f" on the testable parts; part(s) {', '.join(h5['untestable_parts'])} untestable" if h5["untestable_parts"] else "")
             + f" | affected models: {', '.join(aff) or 'none'}; (a) {yn(h5['a_position0_norms_ge_10x_at_majority_of_layers'])}; "
             f"(b) median gain {'–' if h5['b_median_gain'] is None else format(h5['b_median_gain'], '+.1f')} points over {len(h5['b_pairs'])} pairs (≥ 5: {yn(h5['b_median_gain_ge_5_points'])}); "
             f"(c) median abs gain {'–' if h5['c_median_abs_gain'] is None else format(h5['c_median_abs_gain'], '.1f')} over {len(h5['c_pairs'])} pairs (≤ 2: {yn(h5['c_median_abs_gain_le_2_points'])}) |")
    L += ["", "## H1: transfer peaks and Δ (map A, validation; 95% bootstrap CI over validation facts)", "",
          "| pair | donor peak depth | recipient peak depth | Δ | 95% CI |", "|---|---|---|---|---|"]
    L += [f"| {p}{star(p)} | {r['donor_peak_depth']:.3f} | {r['recipient_peak_depth']:.3f} | {r['delta']:+.3f} | [{r['lo']:+.3f}, {r['hi']:+.3f}] |" for p, r in h1_pairs.items()]
    L += ["", "## H2: Spearman ρ with the validation transfer surface (map A) across grid cells", "",
          "| pair | ρ_T (template) | ρ_kNN (raw mutual kNN) | ρ_T − ρ_kNN | mutual kNN z-scored | CKA raw | CKA z-scored |", "|---|---|---|---|---|---|---|"]
    L += [f"| {p}{star(p)} | {r['rho_T']:.3f} | {r['rho_kNN']:.3f} | {r['gap']:+.3f} | {r['rho_kNN_zscore']:.3f} | {r['rho_CKA']:.3f} | {r['rho_CKA_zscore']:.3f} |" for p, r in h2_pairs.items()]
    if h2:
        ma = h2["medians_alongside"]
        L.append(f"| **median, included pairs** | {h2['median_rho_T']:.3f} | {h2['median_rho_kNN']:.3f} | | {ma['rho_kNN_zscore']:.3f} | {ma['rho_CKA']:.3f} | {ma['rho_CKA_zscore']:.3f} |")
    L += ["", "## H3: test transfer under map A at the template-selected cell and at the validation-selected cell", "",
          "| pair | template cell (ℓA, ℓB) | depths | test % [95% CI] | validation cell | test % | difference (points) | ratio |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {p}{star(p)} | ({r['template_cell'][0]}, {r['template_cell'][1]}) | ({r['template_depths'][0]:.2f}, {r['template_depths'][1]:.2f}) | "
          f"{pct(r['template_test'])} [{pct(r['template_lo'])}, {pct(r['template_hi'])}] | ({r['val_cell'][0]}, {r['val_cell'][1]}) | {pct(r['val_test'])} | "
          f"{r['difference_points']:+.1f} | {'–' if r['ratio'] is None else format(r['ratio'], '.2f')} |" for p, r in h3_pairs.items()]
    if h3:
        L.append(f"| **median, included pairs** | | | {pct(h3['median_template'])} | | {pct(h3['median_validation'])} | | {h3['median_ratio']:.2f} |")
    L += ["", "## H4: distance D between the two directions' transfer peaks on the (X depth, Y depth) plane", "",
          "Misses (descriptive): mean distance from a score's peak-region centroid to the two transfer peaks; any score that is the same for both directions misses by at least D/2.", "",
          "| X, Y | both included | X→Y peak | Y→X peak | D | D/2 | mutual kNN raw | mutual kNN z | CKA raw | CKA z |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k_, r in h4_pairs.items():
        ms = r["misses"]
        L.append(f"| {k_.replace('|', ', ')} | {'yes' if r['both_included'] else 'no'} | ({r['peak_xy_on_plane'][0]:.2f}, {r['peak_xy_on_plane'][1]:.2f}) | "
                 f"({r['peak_yx_on_plane'][0]:.2f}, {r['peak_yx_on_plane'][1]:.2f}) | {r['D']:.3f} | {r['floor_D_over_2']:.3f} | "
                 + " | ".join(f"{ms[key]['mean_miss']:.3f}" for key in ("mknn/raw", "mknn/zscore", "cka/raw", "cka/zscore")) + " |")
    L += ["", "## H5: start tokens, position-0 keys and the gain of map A over map F", "",
          "| model | adds a start token | position-0 training facts | affected | grid layers where every position-0 key ≥ 10× median (median key) | median ratio over layers (smallest key; median key) |", "|---|---|---|---|---|---|"]
    for m in models:
        a = h5["a_per_model"].get(m)
        L.append(f"| {m} | {'yes' if bos[m] else 'no'} | {h5['position0_train_counts'][m]} | {'yes' if m in aff else 'no'} | "
                 + (f"{a['n_layers_every_key_ge_10x']} of {a['n_grid_layers']} ({a['n_layers_median_key_ge_10x']}) | {a['median_over_layers_of_min_ratio']:.1f}; {a['median_over_layers_of_median_ratio']:.1f} |" if a else "– | – |"))
    L += ["", "| pair | map A cell | A test % | map F cell | F test % | gain (points) | involves an affected model | both add a start token |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {p}{star(p)} | ({r['A_cell'][0]}, {r['A_cell'][1]}) | {pct(r['A_test'])} | ({r['F_cell'][0]}, {r['F_cell'][1]}) | {pct(r['F_test'])} | {r['gain_points']:+.1f} | "
          f"{'yes' if r['involves_affected_model'] else 'no'} | {'yes' if r['both_start_token'] else 'no'} |" for p, r in h5_pairs.items()]
    al = h5["alongside_all_12_pairs"]
    L += ["", f"Alongside, over all 12 pairs: median gain {'–' if al['b_median_gain'] is None else format(al['b_median_gain'], '+.1f')} points over {len(al['b_pairs'])} pairs with an affected model; "
          f"median absolute gain {'–' if al['c_median_abs_gain'] is None else format(al['c_median_abs_gain'], '.1f')} over {len(al['c_pairs'])} pairs between two start-token models."]
    write_md(run, "decisions.md", L)
    run.finish({"label": lab, "H1": verdict(h1) if h1 else "untestable", "H2": verdict(h2) if h2 else "untestable", "H3": verdict(h3) if h3 else "untestable",
                "H4": verdict(h4), "H5": verdict(h5), "H5_untestable_parts": h5["untestable_parts"]})
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["position0", "gate", "similarity", "decisions"])
    ap.add_argument("--pair", default=None)
    a = ap.parse_args()
    if a.command == "position0":
        cmd_position0()
    elif a.command == "gate":
        cmd_gate()
    elif a.command == "similarity":
        for p in ([a.pair] if a.pair else m3.milestone3_pair_names()):
            cmd_similarity(p)
    else:
        cmd_decisions()
