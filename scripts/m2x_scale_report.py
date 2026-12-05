#!/usr/bin/env python
"""Block G (exploratory, after Milestone 2): assemble notes/m2x_scale_report.md from saved runs under
results/m2x/scale/ (and the Block F / Milestone 2 runs they are compared with). Every number is read from a saved
run. Also draws one figure (validation surfaces of the pairs into Qwen under each map) and writes
results/m2x/scale/report/gpu_time.json. An optional hand-written summary (--header) is placed at the top.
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
from pkt.evaluate import milestone2_pair_names  # noqa: E402
from pkt.run import start_run  # noqa: E402

LABEL = "exploratory (after Milestone 2)"
R = "results/m2x/scale"
MODELS = ["qwen2.5-7b", "mistral-7b-v0.3", "gemma-2-9b", "falcon3-7b"]
SHORT = {"qwen2.5-7b": "qwen", "mistral-7b-v0.3": "mistral", "gemma-2-9b": "gemma", "falcon3-7b": "falcon"}
NAMES = ["primary", "span", "A", "B"]


def rj(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def short(pair):
    d, r = pair.split("__to__")
    return f"{SHORT[d]}→{SHORT[r]}"


def pct(x, nd=1):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{nd}f}"


def md_body(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        lines = f.read().rstrip().split("\n")
    return [("##" + l if l.startswith("#") else l) for l in lines]


def gpu_time() -> tuple[list[str], dict]:
    """Per-step wall seconds from gpu_time.log and the wall-clock time the GPU was busy (union of the intervals)."""
    from datetime import datetime, timedelta

    starts, rows, intervals = {}, [], []
    for line in open(os.path.join(R, "logs", "gpu_time.log"), encoding="utf-8"):
        m = re.match(r"START (\S+) (\S+)", line)
        if m:
            starts[m.group(1)] = datetime.fromisoformat(m.group(2))
        m = re.match(r"END (\S+) rc=(\d+) seconds=(\d+)", line)
        if m and m.group(1) in starts:
            rows.append((m.group(1), int(m.group(3)), int(m.group(2))))
            intervals.append((starts[m.group(1)], starts[m.group(1)] + timedelta(seconds=int(m.group(3)))))
    groups: dict[str, int] = {}
    for name, sec, _ in rows:
        key = "smoke" if name.startswith("smoke") else re.match(r"(\d)_", name).group(1)
        groups[key] = groups.get(key, 0) + sec
    intervals.sort()
    union, cur = 0.0, None
    for a, b in intervals:
        if cur is None or a > cur[1]:
            if cur:
                union += (cur[1] - cur[0]).total_seconds()
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur:
        union += (cur[1] - cur[0]).total_seconds()
    span = (max(b for _, b in intervals) - min(a for a, _ in intervals)).total_seconds()
    names = {"0": "0 reproduction check (mistral→gemma, with random-map controls)", "smoke": "smoke and timing runs of the sweep script (incl. the stacked-batch check)",
             "2": "2 sweeps of the 12 pairs under A and B (grid, test, controls)", "3": "3 selection test at the template cells"}
    L = ["| step | wall seconds (sum over its jobs) |", "|---|---|"] + [f"| {names.get(k, k)} | {groups[k]} |" for k in sorted(groups)]
    info = {"per_step_seconds": groups, "sum_seconds": int(sum(groups.values())), "gpu_busy_wall_seconds": union,
            "first_start_to_last_end_seconds": span, "failed_steps": [n for n, _, rc in rows if rc != 0]}
    L += ["", f"Sum of job durations: {info['sum_seconds']} s = {info['sum_seconds'] / 3600:.2f} h (two sweep jobs shared the GPU, so this counts "
          f"shared time twice). Wall-clock time with at least one GPU job running: {union:.0f} s = **{union / 3600:.2f} h**, against the cap of 6 h. "
          f"From the first GPU step to the end of the last: {span / 3600:.2f} h."]
    return L, info


def figure(tables: dict) -> str | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    roots = {"span": "results/m2x/span_sweep", "A": os.path.join(R, "A_outlier_excluded"), "B": os.path.join(R, "B_median_scale")}
    pairs = [p for p in milestone2_pair_names() if p.endswith("__to__qwen2.5-7b")]
    if not all(os.path.exists(os.path.join(roots[k], p, "val_grid.parquet")) for k in roots for p in pairs):
        return None
    fig, axes = plt.subplots(len(pairs), 3, figsize=(15, 4.2 * len(pairs)), squeeze=False)
    for i, p in enumerate(pairs):
        s = rj(os.path.join("results/m2_sweep", p, "summary.json"))
        nA, nB = s["n_layers_A"], s["n_layers_B"]
        grids = {k: pd.read_parquet(os.path.join(roots[k], p, "val_grid.parquet")).pivot(index="layer_B", columns="layer_A", values="acc") for k in roots}
        vmax = 100 * max(g.to_numpy().max() for g in grids.values())
        for j, (k, M) in enumerate(grids.items()):
            ax = axes[i][j]
            im = ax.pcolormesh((np.array(M.columns) + 1) / nA, (np.array(M.index) + 1) / nB, 100 * M.to_numpy(), shading="nearest", cmap="viridis", vmin=0, vmax=vmax)
            fig.colorbar(im, ax=ax, label="validation transfer (%)")
            r = tables["per_map"][k][p]
            ax.plot(r["depth_A"], r["depth_B"], marker="o", ms=11, mfc="none", mec="white", mew=2, ls="none")
            ax.plot(r["peak"]["depth_A"], r["peak"]["depth_B"], marker="+", ms=13, mec="orange", mew=2.5, ls="none")
            title = {"span": "span-restricted, Frobenius scale", "A": "A: outlier keys excluded", "B": "B: median scale"}[k]
            ax.set_title(f"{short(p)} — {title}\ntest at selected cell (circle) {pct(r['test'])}%; + = peak centroid", fontsize=9)
            ax.set_xlabel(f"{SHORT[p.split('__to__')[0]]} depth (donor)")
            ax.set_ylabel("qwen depth (recipient)")
    fig.suptitle(f"Transfer into Qwen2.5-7B under each scale — {LABEL}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    os.makedirs(os.path.join(R, "report"), exist_ok=True)
    out = os.path.join(R, "report", "into_qwen_surfaces.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--header", default=None, help="markdown file with the hand-written summary placed at the top")
    ap.add_argument("--out", default="notes/m2x_scale_report.md")
    args = ap.parse_args()
    run = start_run(os.path.join(R, "report"), {"step": "m2x_scale_report", "label": LABEL}, seed=0, force=True)
    T = rj(os.path.join(R, "tables", "tables.json"))
    pm, meet = T["per_map"], T["pairs_meeting_criteria"]
    all_pairs = milestone2_pair_names()
    L = ["# Block G report: the scale of the map", "",
         f"**Every table and figure in this file is {LABEL}.** Nothing here changes a confirmatory number of Registration 2. "
         "All numbers come from saved runs under `results/m2x/scale/` (and the Milestone 2 and Block F runs they are compared with); "
         "the tables below the summary are generated by `scripts/m2x_scale_report.py`.", ""]
    if args.header:
        with open(args.header, encoding="utf-8") as f:
            L += [f.read().rstrip(), ""]

    # ---- 0 --------------------------------------------------------------------------------------------
    rp = rj(os.path.join(R, "repro", "summary.json"))["per_pair"]["mistral-7b-v0.3__to__gemma-2-9b"]
    sc = rj(os.path.join(R, "stack_check", "summary", "summary.json"))["per_variant"]
    L += ["## 0. Setup and reproduction (results/m2x/scale/repro, stack_check)", "",
          f"- mistral→gemma at the Milestone 2 cell {tuple(rp['selected'])}, {rp['n_test']} test facts: span-restricted {pct(rp['this_machine']['span_restricted'])}% "
          f"(saved {pct(rp['saved_m2']['span_restricted'])}%), primary {pct(rp['this_machine']['primary'])}% (saved {pct(rp['saved_m2']['primary'])}%); "
          f"primary per-fact agreement with the saved outcomes {pct(rp['primary_per_fact_agreement_with_saved'])}%; random-map control max "
          f"{pct(rp['random_rotation']['max'])}% (saved {pct(rp['random_rotation']['saved_m2_max'])}%).",
          "- Stacked batches (validation grid only; test and controls use the standard batch of 64): on 56 cells of falcon→mistral run both ways, "
          + "; ".join(f"variant {v}: {x['n_differing']} of {x['n_outcomes_in_run_cells']} per-fact outcomes differ ({pct(x['agreement'], 2)}% agree), "
                      f"largest cell-accuracy difference {pct(x['max_abs_cell_accuracy_difference'])} points" for v, x in sc.items()) + ".", ""]
    chk = [(p, n, pm[n][p]["validation_check"]) for n in ("A", "B") for p in pm.get(n, {})]
    if chk:
        worst = min(c["per_fact_agreement"] for _, _, c in chk)
        nfull = sum(c["per_fact_agreement"] == 1.0 for _, _, c in chk)
        L += [f"- At each selected cell the validation run was repeated with the standard batch: identical per-fact outcomes in {nfull} of {len(chk)} "
              f"(pair, variant) runs; lowest agreement {pct(worst, 2)}%.", ""]

    # ---- 1 --------------------------------------------------------------------------------------------
    L += ["## 1. The outliers (results/m2x/scale/position0)", ""] + md_body(os.path.join(R, "position0", "position0.md"))[1:] + [""]

    # ---- 2, 3 -----------------------------------------------------------------------------------------
    L += ["## 2–3. Per pair under each map; criteria; P5 (results/m2x/scale/tables)", ""] + md_body(os.path.join(R, "tables", "tables.md"))[1:] + [""]

    names = [n for n in NAMES if n in pm]
    # ---- into Qwen ------------------------------------------------------------------------------------
    L += ["## 4a. Transfer into Qwen", "",
          "Test transfer % [95% CI] at each map's own selected cell (p = meets the criteria, F = fails), the scale s of the map there, and how large "
          "the mapped test keys arrive: median norm of the mapped keys over the median norm of Qwen's training keys at the write layer "
          "(1 = the size of an ordinary Qwen key).", "",
          "| pair | 0.5× self-swap (%) | " + " | ".join(names) + " | arrival size under A (span-restricted map at A's cell) | arrival size under B (span-restricted map at B's cell) |",
          "|---|---|" + "---|" * len(names) + "---|---|"]
    for p in [q for q in all_pairs if q.endswith("__to__qwen2.5-7b")]:
        cells = []
        for n in names:
            r = pm[n].get(p)
            cells.append("not run" if r is None else f"{pct(r['test'])} [{pct(r['test_lo'])}, {pct(r['test_hi'])}] {'p' if r['criteria']['pass'] else 'F'}"
                         + (f"; s {r['map_at_selected']['s']:.3g}" if "map_at_selected" in r else ""))
        arr = []
        for n in ("A", "B"):
            r = pm.get(n, {}).get(p)
            if r is None:
                arr.append("not run")
                continue
            ms = r["map_at_selected"]
            arr.append(f"{ms['arrival_this_variant']['median_norm_over_recipient_median_norm']:.2f} "
                       f"({ms['arrival_span_restricted']['median_norm_over_recipient_median_norm']:.2f})")
        half = pm[names[0]][p]["self_swap_reference_test"] * 0.5
        L.append(f"| {short(p)} | {pct(half)} | " + " | ".join(cells) + " | " + " | ".join(arr) + " |")
    L.append("")

    # ---- arrival for all pairs ------------------------------------------------------------------------
    if "A" in pm and "B" in pm:
        L += ["## 4b. Scale and arrival size at the selected cell, all pairs", "",
              "s = the variant's scale; in brackets the span-restricted (Frobenius) scale at the same cell. Arrival = median norm of mapped test keys over "
              "the recipient's median training-key norm at the write layer; ‖μ_B‖ = norm of the map's recipient mean in the same unit.", "",
              "| pair | A: s (Frobenius s) | A: arrival (span-restricted map) | A: ‖μ_B‖ | B: s (Frobenius s) | B: arrival (span-restricted map) | B: ‖μ_B‖ |", "|---|---|---|---|---|---|---|"]
        for p in all_pairs:
            cells = []
            for n in ("A", "B"):
                r = pm[n].get(p)
                if r is None:
                    cells += ["not run"] * 3
                    continue
                ms = r["map_at_selected"]
                a, b = ms["arrival_this_variant"], ms["arrival_span_restricted"]
                cells += [f"{ms['s']:.3g} ({ms['s_span_restricted_frobenius']:.3g})",
                          f"{a['median_norm_over_recipient_median_norm']:.2f} ({b['median_norm_over_recipient_median_norm']:.2f})",
                          f"{a['mu_B_norm_over_recipient_median_norm']:.2f}"]
            L.append(f"| {short(p)} | " + " | ".join(cells) + " |")
        L.append("")

    # ---- donor peaks of Qwen and Falcon ---------------------------------------------------------------
    L += ["## 4c. Donor peak depth by donor model", "",
          "Donor peak depth of the validation surface (Registration 2 peak definition) for every pair, grouped by donor. * = the pair meets the criteria under that map.", "",
          "| donor | pair | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for m in MODELS:
        for p in [q for q in all_pairs if q.startswith(m + "__to__")]:
            L.append(f"| {SHORT[m]} | {short(p)} | " + " | ".join(
                "not run" if p not in pm[n] else f"{pm[n][p]['peak']['depth_A']:.2f}{'*' if p in meet[n]['meeting'] else ''}" for n in names) + " |")
        vals = []
        for n in names:
            x = T["role_depths_pairs_meeting_criteria"][n].get(m)
            vals.append("–" if x is None or x["mean_donor_depth"] is None else f"**{x['mean_donor_depth']:.2f}** (n={x['n_as_donor']})")
        L.append(f"| {SHORT[m]} | **mean, pairs meeting the criteria** | " + " | ".join(vals) + " |")
    L.append("")

    # ---- symmetry -------------------------------------------------------------------------------------
    sym = {"primary": "results/m2x/symmetry/symmetry.json", "span": "results/m2x/symmetry_span/symmetry.json",
           "A": os.path.join(R, "symmetry_A", "symmetry.json"), "B": os.path.join(R, "symmetry_B", "symmetry.json")}
    sym = {k: rj(v)["pairs"] for k, v in sym.items() if os.path.exists(v)}
    if sym:
        ks = list(sym)
        L += ["## 5. Symmetry of the two directions (Block F 1c) under each map", "",
              "Per unordered pair X|Y: distance between the two directions' transfer peaks on the (X depth, Y depth) plane; c = Spearman ρ between the two "
              "directions' validation surfaces; bound = sqrt((1 + c)/2), the most a symmetric score's mean ρ over the two directions can be. "
              "Full tables with the mutual kNN and CKA rows, and one figure per pair: `results/m2x/scale/symmetry_A`, `symmetry_B`.", "",
              "| pair | " + " | ".join(f"{k}: distance; c; bound" for k in ks) + " |", "|---|" + "---|" * len(ks)]
        for u in sym[ks[0]]:
            a, b = u.split("|")
            L.append(f"| {SHORT[a]}\\|{SHORT[b]} | " + " | ".join(
                f"{sym[k][u]['distance_between_peaks']:.2f}; {sym[k][u]['spearman_between_directions']:+.2f}; {sym[k][u]['bound_mean_rho']:.2f}" for k in ks) + " |")
        rng = lambda k, f: f"{min(x[f] for x in sym[k].values()):+.2f} to {max(x[f] for x in sym[k].values()):+.2f}"  # noqa: E731
        L.append("| **range** | " + " | ".join(f"{rng(k, 'distance_between_peaks')}; {rng(k, 'spearman_between_directions')}; {rng(k, 'bound_mean_rho')}" for k in ks) + " |")
        L.append("")
        for k in ("A", "B"):
            if k in sym:
                rows = []
                for u, x in sym[k].items():
                    rows.append((u, max(s["mean_rho"] for s in x["scores"].values()), min(s["mean_peak_distance"] for s in x["scores"].values()) - x["half_distance_bound"]))
                L.append(f"Under {k}: the best symmetric score's mean ρ (mutual kNN or CKA, raw or z-scored) is at most {max(r[1] for r in rows):.2f} over the six pairs; "
                         f"the smallest mean peak distance sits {min(r[2] for r in rows):.2f} to {max(r[2] for r in rows):.2f} above the half-distance bound.")
        L.append("")

    # ---- templates ------------------------------------------------------------------------------------
    tp = {"primary": "results/m2x/templates/templates.json", "span": "results/m2x/templates_span/templates.json",
          "A": os.path.join(R, "templates_A", "templates.json"), "B": os.path.join(R, "templates_B", "templates.json")}
    tp = {k: rj(v) for k, v in tp.items() if os.path.exists(v)}
    if tp:
        ks = list(tp)
        cols = list(tp[ks[0]]["medians_included"])
        L += ["## 6. Depth templates (Block F 1d) under each map", "",
              "Median over the pairs the templates were fitted on (primary, span: the nine included pairs of Milestone 2; A, B: the pairs meeting the criteria under "
              "that variant) of the Spearman ρ between each predictor and the pair's validation surface.", "",
              "| map | pairs | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
        for k in ks:
            n_inc = sum(1 for x in tp[k]["per_pair"].values() if x["included"])
            L.append(f"| {k} | {n_inc} | " + " | ".join(f"{tp[k]['medians_included'][c]:.2f}" for c in cols) + " |")
        L.append("")
        for k in ("A", "B"):
            f = os.path.join(R, f"templates_{k}", "templates.md")
            if os.path.exists(f):
                body = md_body(f)[1:]
                cut = next((i for i, l in enumerate(body) if l.startswith("#### Milestone 1 pairs")), len(body))
                L += [f"### Variant {k}: per pair (results/m2x/scale/templates_{k}; the Milestone 1 rows are in templates.md there)", ""] + body[:cut] + [""]

    # ---- selection ------------------------------------------------------------------------------------
    f = os.path.join(R, "selection", "cells.parquet")
    if os.path.exists(f):
        c = pd.read_parquet(f)
        S = rj(os.path.join(R, "selection", "summary.json"))
        order = ["val_selected", "template_ii_lomo_donor_out", "template_ii_lomo_recipient_out"]
        head = ["validation-selected", "rank-1 template, donor's model held out", "rank-1 template, recipient's model held out"]
        L += ["## 7. Selection test with the rank-1 template (Block F 2a) under each variant (results/m2x/scale/selection)", "",
              "Test transfer (%) with the variant's map at the cell each rule selects, with the cell (ℓA, ℓB). Templates are fitted on the variant's validation "
              "surfaces of the pairs meeting the criteria, with one model held out. (F) = the pair does not meet the criteria under that variant.", ""]
        for v in ("A", "B"):
            L += [f"### Variant {v}", "", "| pair | " + " | ".join(head) + " |", "|---|" + "---|" * len(head)]
            for p in all_pairs:
                g = c[(c.pair == p) & (c.variant == v)].set_index("cell")
                if g.empty:
                    continue
                L.append(f"| {short(p)}{'' if g['meets_criteria'].iloc[0] else ' (F)'} | "
                         + " | ".join(f"{pct(g.loc[k, 'acc'])} ({g.loc[k, 'layer_A']}, {g.loc[k, 'layer_B']})" for k in order) + " |")
            sv = S["per_variant"][v]
            L.append(f"| **median, {sv['n_pairs_meeting_criteria']} pairs meeting the criteria** | " + " | ".join(f"**{pct(sv['median_test'][k])}**" for k in order) + " |")
            L += ["", "Within 5 points of the validation-selected cell: " + "; ".join(
                f"{h} {sv['n_within_5_points_of_val_selected'][k]} of {sv['n_pairs_meeting_criteria']}" for h, k in zip(head[1:], order[1:])) + ".", ""]
        bf = "results/m2x/selection/cells.parquet"
        if os.path.exists(bf):
            b = pd.read_parquet(bf)
            inc = rj("results/m2_gate1b/gate1b.json")["included"]["included"]
            b = b[b.pair.isin(inc)]
            med = lambda cell, mp: pct(float(b[(b.cell == cell) & (b["map"] == mp)]["acc"].median()))  # noqa: E731
            L += ["Block F 2a for comparison (templates fitted on the primary surfaces; median over the nine included pairs, primary / span-restricted map): "
                  + "; ".join(f"{h} {med(k, 'primary')} / {med(k, 'span_restricted')}" for h, k in zip(head, order)) + ".", ""]

    fig = figure(T)
    if fig:
        L += ["## Figure", "", f"`{fig}`: validation surfaces of the three pairs into Qwen under the span-restricted map, A and B ({LABEL}).", ""]

    gl, ginfo = gpu_time()
    L += ["## GPU time (results/m2x/scale/logs/gpu_time.log)", ""] + gl + [""]
    run.write_json("gpu_time.json", ginfo)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(L).replace("**nan**", "**n/a**").replace("| nan |", "| n/a |") + "\n")
    run.finish({"label": LABEL, "report": args.out, "gpu_time": ginfo})
    print(f"wrote {args.out} ({len(L)} lines)")


if __name__ == "__main__":
    main()
