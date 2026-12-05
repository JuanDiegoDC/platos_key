#!/usr/bin/env python
"""Block F step 5 (exploratory, after Milestone 2): assemble notes/m2x_report.md from saved runs under results/m2x/.

Every number is read from a saved run. Also draws the figures that belong to GPU steps (within-model grids,
knockout and probe curves) from their saved outputs, and writes results/m2x/mechanism/ (step 2e comparison).
An optional hand-written summary (--header) is placed at the top; the tables below it are generated.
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
R = "results/m2x"
MODELS = ["qwen2.5-7b", "mistral-7b-v0.3", "gemma-2-9b", "falcon3-7b"]
SHORT = {"qwen2.5-7b": "qwen", "mistral-7b-v0.3": "mistral", "gemma-2-9b": "gemma", "falcon3-7b": "falcon"}


def rj(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def short(pair):
    d, r = pair.split("__to__")
    return f"{SHORT[d]}→{SHORT[r]}"


def pct(x, nd=1):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{nd}f}"


def md_body(path: str, demote: bool = True) -> list[str]:
    """A generated markdown file, with its headings pushed down two levels so it nests under the report's sections."""
    with open(path, encoding="utf-8") as f:
        lines = f.read().rstrip().split("\n")
    return [("##" + l if l.startswith("#") and demote else l) for l in lines]


def figures() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for m in MODELS:  # 2b: one figure per model
        d = os.path.join(R, "within", m)
        if not os.path.exists(os.path.join(d, "summary.json")):
            continue
        s, g = rj(os.path.join(d, "summary.json")), pd.read_parquet(os.path.join(d, "val_grid.parquet"))
        n = s["n_layers"]
        M = g.pivot(index="layer_B", columns="layer_A", values="acc")
        fig, ax = plt.subplots(figsize=(6.2, 5))
        dx = (np.array(M.columns) + 1) / n
        im = ax.pcolormesh(dx, (np.array(M.index) + 1) / n, 100 * M.to_numpy(), shading="nearest", cmap="viridis")
        fig.colorbar(im, ax=ax, label="validation transfer (%)")
        ax.plot([0, 1], [0, 1], color="white", lw=0.8, ls=":")
        b, bd = s["best_cell"], s["best_diagonal_cell"]
        ax.plot(b["read_depth"], b["write_depth"], marker="o", ms=11, mfc="none", mec="white", mew=2, ls="none", label="best cell")
        ax.plot(bd["read_depth"], bd["write_depth"], marker="s", ms=10, mfc="none", mec="red", mew=2, ls="none", label="best diagonal cell")
        ax.plot(s["peak"]["depth_A"], s["peak"]["depth_B"], marker="+", ms=13, mec="orange", mew=2.5, ls="none", label="peak centroid")
        ax.set_xlabel("read depth (layer the key is taken from)")
        ax.set_ylabel("write depth (layer it is written at)")
        ax.set_title(f"{SHORT[m]}: within-model swap, identity plus scale\nΔ = {s['delta']['delta']:+.2f} — {LABEL}", fontsize=9)
        ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(d, "within_grid.png"), dpi=130)
        plt.close(fig)
    comp_path = os.path.join(R, "completion", "completion.json")
    if os.path.exists(comp_path) and all(os.path.exists(os.path.join(R, "knockout", m, "summary.json")) for m in MODELS):
        comp = rj(comp_path)["models"]
        fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), sharey=True)
        for ax, m in zip(axes, MODELS):
            s, c = rj(os.path.join(R, "knockout", m, "summary.json")), pd.read_parquet(os.path.join(R, "knockout", m, "curves.parquet"))
            n = s["n_layers"]
            for which, col in (("last", "C0"), ("all", "C1")):
                cc = c[c.target == which]
                ax.plot(cc["depth"], cc["recall"] / s["normal_recall_eager"], color=col, marker=".",
                        label=f"recall kept, block {'last subject token' if which == 'last' else 'all subject tokens'} from ℓ up")
                if s["reading_finished"][which]["layer"] is not None:
                    ax.axvline(s["reading_finished"][which]["depth"], color=col, ls="--", lw=1)
            pr = comp[m]
            ax.plot((np.array(pr["layers"]) + 1) / n, np.array(pr["probe_acc"]) / pr["max"], color="C2", marker=".", label="probe accuracy / max")
            ax.axvline(pr["completion_depth"], color="C2", ls="--", lw=1)
            ax.axhline(0.9, color="grey", lw=0.6, ls=":")
            ax.set_title(SHORT[m], fontsize=10)
            ax.set_xlabel("depth of ℓ")
        axes[0].set_ylabel("fraction of normal recall / of max probe accuracy")
        axes[0].legend(fontsize=6.5, loc="lower right")
        fig.suptitle(f"Attention knockout and answer-probe curves; dashed = reading-finished and completion layers — {LABEL}", fontsize=10)
        fig.tight_layout()
        os.makedirs(os.path.join(R, "mechanism"), exist_ok=True)
        fig.savefig(os.path.join(R, "mechanism", "knockout_probe_curves.png"), dpi=130)
        plt.close(fig)


def gpu_time() -> tuple[list[str], dict]:
    """Per-step wall seconds from gpu_time.log, and the wall-clock span covered by GPU steps (union of intervals)."""
    from datetime import datetime, timedelta

    starts, rows, intervals = {}, [], []
    for line in open(os.path.join(R, "logs", "gpu_time.log"), encoding="utf-8"):
        m = re.match(r"START (\S+) (\S+)", line)
        if m:
            starts[m.group(1)] = datetime.fromisoformat(m.group(2))
        m = re.match(r"END (\S+) rc=(\d+) seconds=(\d+)", line)
        if m and m.group(1) in starts:
            name, sec = m.group(1), int(m.group(3))
            rows.append((name, sec, int(m.group(2))))
            if not name.startswith(("0c_tests_nongpu", "0d_unembed", "1_", "cpu_")):
                intervals.append((starts[name], starts[name] + timedelta(seconds=sec)))
    groups: dict[str, int] = {}
    for name, sec, _ in rows:
        key = re.match(r"(\d[a-z]?)_", name).group(1) if re.match(r"(\d[a-z]?)_", name) else name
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
    L = ["| step | wall seconds (sum over its jobs) |", "|---|---|"]
    names = {"0c": "0c tests (non-GPU suite, real-model identity-patch checks)", "0d": "0d keys and unembeddings", "0e": "0e reproduction check",
             "2a": "2a selection test", "2b": "2b within-model grids", "2c": "2c z-scored Procrustes sweeps (Qwen recipient)",
             "2d": "2d span-restricted full grids", "2e": "2e attention knockout", "3": "3 toy transformers"}
    for k in sorted(groups):
        L.append(f"| {names.get(k, k)} | {groups[k]:,} |")
    total = sum(groups.values())
    L.append(f"| **sum of job seconds** | **{total:,} ({total / 3600:.2f} h)** |")
    L.append(f"| **wall-clock time with at least one GPU job running** | **{union:,.0f} ({union / 3600:.2f} h)** |")
    return L, {"per_step_seconds": groups, "sum_seconds": total, "gpu_busy_wall_seconds": union}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--header", default=None)
    ap.add_argument("--out", default="notes/m2x_report.md")
    args = ap.parse_args()
    figures()
    inc = rj("results/m2_gate1b/gate1b.json")["included"]["included"]
    m2 = {p: rj(f"results/m2_sweep/{p}/summary.json") for p in milestone2_pair_names()}
    L: list[str] = []
    if args.header:
        L += open(args.header, encoding="utf-8").read().rstrip().split("\n") + [""]
    L += [f"# Block F tables — {LABEL}", "",
          "Generated by scripts/m2x_report.py from saved runs under results/m2x/ (run directories named in each section). "
          "Nothing here changes a confirmatory number of Milestone 2 (tag m2-confirmatory, commit f4754a8).", ""]

    # ---- 0e ---------------------------------------------------------------------------------------
    p = os.path.join(R, "repro", "summary.json")
    if os.path.exists(p):
        s = rj(p)["per_pair"]
        L += ["## 0e. Reproduction check on this machine (results/m2x/repro)", "",
              "Test transfer (%) at the validation-selected cell, recomputed here from regenerated keys, against results/m2_report/report.md.", "",
              "| pair | cell | span-restricted: Milestone 2 | here | diff (points) | primary: Milestone 2 | here | diff (points) | per-fact agreement of primary outcomes | random rotation max of 5: Milestone 2 / here |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k, r in s.items():
            rr = r.get("random_rotation")
            L.append(f"| {short(k)} | ({r['selected'][0]}, {r['selected'][1]}) | {pct(r['saved_m2']['span_restricted'])} | {pct(r['this_machine']['span_restricted'])} | "
                     f"{r['diff_points']['span_restricted']:+.1f} | {pct(r['saved_m2']['primary'])} | {pct(r['this_machine']['primary'])} | "
                     f"{r['diff_points']['primary']:+.1f} | {pct(r['primary_per_fact_agreement_with_saved'])}% of {r['n_test']} | "
                     + (f"{pct(rr['saved_m2_max'])} / {pct(rr['max'])} |" if rr else "– |"))
        L.append("")

    # ---- step 1 -------------------------------------------------------------------------------------
    for title, f in (("1a. Robustness of the per-pair criteria (results/m2x/criteria)", "criteria/criteria.md"),
                     ("1b. Chance rate (results/m2x/chance)", "chance/chance.md"),
                     ("1c. Symmetry (results/m2x/symmetry; one figure per unordered pair there)", "symmetry/symmetry.md"),
                     ("1d. Depth templates (results/m2x/templates)", "templates/templates.md"),
                     ("1e. P5 by relation (results/m2x/p5_relation)", "p5_relation/p5_relation.md"),
                     ("1f. Raw mutual kNN's highest cell (results/m2x/mknn_peak)", "mknn_peak/mknn_peak.md")):
        if os.path.exists(os.path.join(R, f)):
            L += [f"## {title}", ""] + md_body(os.path.join(R, f))[1:] + [""]

    # ---- 2a -------------------------------------------------------------------------------------------
    p = os.path.join(R, "selection", "cells.parquet")
    if os.path.exists(p):
        c = pd.read_parquet(p)
        order = ["val_selected", "mknn_raw", "mknn_zscore", "cka_raw", "template_ii_lomo_donor_out", "template_ii_lomo_recipient_out"]
        head = ["validation-selected", "mkNN raw", "mkNN z-scored", "CKA raw", "template (ii), LOMO donor out", "template (ii), LOMO recipient out"]
        L += ["## 2a. Selection test (results/m2x/selection)", "",
              "Test transfer (%) at the cell each rule selects, maps fitted on this machine: primary / span-restricted, with the cell (ℓA, ℓB). "
              "Template (ii) = rank-1 depth template fitted on included pairs with one model held out (both folds shown). (excl.) = not an included pair.", "",
              "| pair | " + " | ".join(head) + " |", "|---|" + "---|" * len(head)]
        med = {k: {"primary": [], "span_restricted": []} for k in order}
        for pair in milestone2_pair_names():
            cells = []
            for k in order:
                g = c[(c.pair == pair) & (c.cell == k)]
                if g.empty:
                    cells.append("–")
                    continue
                a = {r["map"]: r for r in g.to_dict("records")}
                cells.append(f"{pct(a['primary']['acc'])} / {pct(a['span_restricted']['acc'])} ({a['primary']['layer_A']}, {a['primary']['layer_B']})")
                if pair in inc:
                    for mname in ("primary", "span_restricted"):
                        med[k][mname].append(a[mname]["acc"])
            L.append(f"| {short(pair)}{'' if pair in inc else ' (excl.)'} | " + " | ".join(cells) + " |")
        L.append("| **median, included pairs** | " + " | ".join(
            f"**{pct(float(np.median(med[k]['primary'])))} / {pct(float(np.median(med[k]['span_restricted'])))}**" if med[k]["primary"] else "–" for k in order) + " |")
        gaps = {k: [] for k in order[1:]}
        for pair in inc:
            base = c[(c.pair == pair) & (c.cell == "val_selected") & (c["map"] == "primary")]["acc"].iloc[0]
            for k in order[1:]:
                g = c[(c.pair == pair) & (c.cell == k) & (c["map"] == "primary")]
                if not g.empty:
                    gaps[k].append(abs(g["acc"].iloc[0] - base) <= 0.05)
        L += ["", "Included pairs whose primary-map test transfer at the rule's cell is within 5 points of the validation-selected cell: "
              + "; ".join(f"{h} {sum(gaps[k])} of {len(gaps[k])}" for h, k in zip(head[1:], order[1:])) + ".", ""]

    # ---- 2b -------------------------------------------------------------------------------------------
    if any(os.path.exists(os.path.join(R, "within", m, "summary.json")) for m in MODELS):
        L += ["## 2b. Within-model cross-layer grids (results/m2x/within/<model>; figure within_grid.png in each)", "",
              "The model's own key for s, read at layer i and written at layer j into its own prompt for s' (identity plus one scale). "
              "Test transfer in % with 95% bootstrap CI. Δ = read peak depth − write peak depth (Registration 2 peak definition, validation). "
              "Cross-model columns: Milestone 2 pairs with this model as recipient (saved values).", "",
              "| model | diagonal check (3 layers) | val/test pairs | peak (read, write) | Δ [95% CI] | best cell (read, write): test | best diagonal cell: test | best off-diagonal cell: test | cross-model into this model: write depth of selected cell; test transfer | self-swap reference in those pairs |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for m in MODELS:
            f = os.path.join(R, "within", m, "summary.json")
            if not os.path.exists(f):
                continue
            s = rj(f)
            cell = lambda b: f"({b['read_layer']}, {b['write_layer']}) depth ({b['read_depth']:.2f}, {b['write_depth']:.2f}): {pct(b['test']['mean'])} [{pct(b['test']['lo'])}, {pct(b['test']['hi'])}]"  # noqa: E731
            into = [q for q in m2 if q.endswith("__to__" + m)]
            ok = all(c["identical_continuations"] for c in s["diag_check"].values())
            L.append(f"| {SHORT[m]} | {'identical' if ok else 'DIFFERENT'} (layers {', '.join(s['diag_check'])}) | {s['n_val_pairs']} / {s['n_test_pairs']} | "
                     f"({s['peak']['depth_A']:.2f}, {s['peak']['depth_B']:.2f}) | {s['delta']['delta']:+.2f} [{s['delta']['lo']:+.2f}, {s['delta']['hi']:+.2f}] | "
                     f"{cell(s['best_cell'])} | {cell(s['best_diagonal_cell'])} | {cell(s['best_off_diagonal_cell'])} | "
                     + "; ".join(f"{SHORT[q.split('__to__')[0]]}: {m2[q]['selected']['depth_B']:.2f}; {pct(m2[q]['selected']['test']['mean'])}" for q in into)
                     + " | " + ", ".join(pct(m2[q]["self_swap_reference_test"]) for q in into) + " |")
        L.append("")

    # ---- 2c -------------------------------------------------------------------------------------------
    zs = [q for q in m2 if os.path.exists(os.path.join(R, "zscore_sweep", q, "summary.json"))]
    if zs:
        L += ["## 2c. Qwen2.5-7B as recipient (results/m2x/zscore_sweep, results/m2x/keystats)", "",
              "(i) Procrustes on per-dimension z-scored keys, full validation grid, test at the cell that surface selects (%). "
              "Raw = Milestone 2 primary map (saved). Criteria use this map's own controls and the saved self-swap reference.", "",
              "| pair | raw: cell, val, test | z-scored: cell, val, test [95% CI] | change in test (points) | random rotation max of 5 | best control | 0.5× self-swap | criteria with z-scored map | z-scored peak (donor, recipient), Δ |",
              "|---|---|---|---|---|---|---|---|---|"]
        for q in zs:
            s = rj(os.path.join(R, "zscore_sweep", q, "summary.json"))
            a, b, c = s["m2_primary"], s["selected"], s["controls"]
            L.append(f"| {short(q)} | ({a['selected'][0]}, {a['selected'][1]}), {pct(a['val_acc'])}, {pct(a['test'])} | "
                     f"({b['layer_A']}, {b['layer_B']}), {pct(b['val_acc'])}, {pct(b['test']['mean'])} [{pct(b['test']['lo'])}, {pct(b['test']['hi'])}] | "
                     f"{100 * (b['test']['mean'] - a['test']):+.1f} | {pct(c['random_rotation_max'])} | {pct(c['best_control_acc'])} | "
                     f"{pct(0.5 * a['self_swap_reference_test'])} | {'pass' if s['criteria_reg2_form']['pass'] else 'fail'} | "
                     f"({s['peak']['depth_A']:.2f}, {s['peak']['depth_B']:.2f}), {s['delta']['delta']:+.2f} |")
        L.append("")
    ks = os.path.join(R, "keystats", "key_stats.parquet")
    if os.path.exists(ks):
        k = pd.read_parquet(ks)
        zcol = [c for c in k.columns if c.startswith("n_dims_absz_gt")][0]
        L += ["(ii) Key statistics on each model's own training keys, at five depths and as ranges over all layers "
              "(full table: results/m2x/keystats/key_stats.parquet).", "",
              "| model | d | layer (depth) | mean key norm | variance share top 1 / 8 / 64 PCs (%) | dimensions with some \\|z\\| > 10 | largest \\|z\\| |", "|---|---|---|---|---|---|---|"]
        for m in MODELS:
            g = k[k.model == m].sort_values("layer")
            n = len(g)
            for l in sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1}):
                r = g.iloc[l]
                L.append(f"| {SHORT[m]} | {r['d']} | {l} ({r['depth']:.2f}) | {r['mean_norm']:.1f} | {pct(r['var_share_top1'])} / {pct(r['var_share_top8'])} / "
                         f"{pct(r['var_share_top64'])} | {int(r[zcol])} | {r['max_abs_z']:.1f} |")
        L += ["", "| model | mean key norm, min–max over layers | top-1 PC share (%), min–max | median over layers | dimensions with \\|z\\| > 10, min–max | median | constant dimensions (max over layers) | training keys at sequence position 0 | median over layers of mean norm: position 0 / other positions | outlier keys (norm > 5× median), median count over layers | their norm / median norm (median over layers) | inflation of ‖Z‖_F by outlier keys (median over layers; max) | median top-1 PC share without outlier keys (%) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in MODELS:
            g = k[k.model == m]
            L.append(f"| {SHORT[m]} | {g['mean_norm'].min():.1f}–{g['mean_norm'].max():.1f} | {pct(g['var_share_top1'].min())}–{pct(g['var_share_top1'].max())} | "
                     f"{pct(float(g['var_share_top1'].median()))} | {int(g[zcol].min())}–{int(g[zcol].max())} | {int(g[zcol].median())} | {int(g['n_constant_dims'].max())} | "
                     f"{int(g['n_keys_at_position_0'].iloc[0])} of {int(g['n'].iloc[0])} | {g['mean_norm_position_0'].median():.1f} / {g['mean_norm_other_positions'].median():.1f} | "
                     f"{int(g['n_outlier_keys'].median())} | {g['outlier_norm_over_median'].median():.0f}× | {g['frobenius_inflation'].median():.1f}× ; {g['frobenius_inflation'].max():.1f}× | "
                     f"{pct(float(g['var_share_top1_without_outliers'].median()))} |")
        L.append("")

    # ---- 2d -------------------------------------------------------------------------------------------
    sp = [q for q in m2 if os.path.exists(os.path.join(R, "span_sweep", q, "summary.json"))]
    if sp:
        L += ["## 2d. Span-restricted map over the full grid (results/m2x/span_sweep)", "",
              f"{len(sp)} of 12 pairs run. Validation surface with the span-restricted map; test at the cell it selects (%).", "",
              "| pair | primary: cell, test (saved) | span-restricted at the primary cell (saved) | span-restricted surface: cell, val, test [95% CI] | peak (donor, recipient) | Δ [95% CI] |",
              "|---|---|---|---|---|---|"]
        for q in sp:
            s = rj(os.path.join(R, "span_sweep", q, "summary.json"))
            a, b = s["m2_primary"], s["selected"]
            L.append(f"| {short(q)}{'' if q in inc else ' (excl.)'} | ({a['selected'][0]}, {a['selected'][1]}), {pct(a['test'])} | {pct(a['span_restricted_test_at_m2_cell'])} | "
                     f"({b['layer_A']}, {b['layer_B']}), {pct(b['val_acc'])}, {pct(b['test']['mean'])} [{pct(b['test']['lo'])}, {pct(b['test']['hi'])}] | "
                     f"({s['peak']['depth_A']:.2f}, {s['peak']['depth_B']:.2f}) | {s['delta']['delta']:+.2f} [{s['delta']['lo']:+.2f}, {s['delta']['hi']:+.2f}] |")
        L.append("")
        for title, f in (("1c again on the span-restricted surfaces (results/m2x/symmetry_span)", "symmetry_span/symmetry.md"),
                         ("1d again on the span-restricted surfaces (results/m2x/templates_span)", "templates_span/templates.md")):
            if os.path.exists(os.path.join(R, f)):
                L += [f"### {title}", ""] + md_body(os.path.join(R, f))[1:] + [""]
    else:
        L += ["## 2d. Span-restricted map over the full grid", "", "Not run (see the summary).", ""]

    # ---- 2e -------------------------------------------------------------------------------------------
    comp_p = os.path.join(R, "completion", "completion.json")
    ko = {m: rj(os.path.join(R, "knockout", m, "summary.json")) for m in MODELS if os.path.exists(os.path.join(R, "knockout", m, "summary.json"))}
    if os.path.exists(comp_p) and len(ko) == len(MODELS):
        comp = rj(comp_p)["models"]
        run = start_run(os.path.join(R, "mechanism"), {"step": "m2x_report mechanism", "label": LABEL}, seed=0, force=True)
        L += ["## 2e. Mechanism check (results/m2x/completion, results/m2x/knockout/<model>, results/m2x/mechanism)", "",
              "Completion layer: first layer whose answer-probe accuracy (step 07 probes, own validation facts) reaches 90% of its maximum. "
              "Reading-finished layer: lowest ℓ for which blocking attention to the subject from ℓ upward keeps ≥ 90% of normal recall "
              "(eager attention, validation facts, Registration 2 recall rule). Mistral and Gemma are probed and knocked out on every second layer.", "",
              "| model | val facts | normal recall, eager (%) | completion layer (depth) | reading finished, last subject token blocked: layer (depth) | reading finished, all subject tokens blocked: layer (depth) |",
              "|---|---|---|---|---|---|"]
        fin = lambda x: "none on grid" if x["layer"] is None else f"{x['layer']} ({x['depth']:.2f})"  # noqa: E731
        for m in MODELS:
            s = ko[m]
            L.append(f"| {SHORT[m]} | {s['n_val_facts']} | {pct(s['normal_recall_eager'])} | {comp[m]['completion_layer']} ({comp[m]['completion_depth']:.2f}) | "
                     f"{fin(s['reading_finished']['last'])} | {fin(s['reading_finished']['all'])} |")
        L += ["", "Recall kept (% of normal) when attention to the last subject token / to all subject tokens is blocked from layer ℓ upward:", ""]
        for m in MODELS:
            c = pd.read_parquet(os.path.join(R, "knockout", m, "curves.parquet"))
            a, b = c[c.target == "last"], c[c.target == "all"]
            L += [f"- {SHORT[m]} — ℓ: " + " ".join(str(int(x)) for x in a["from_layer"]),
                  "  - last: " + " ".join(f"{100 * x / ko[m]['normal_recall_eager']:.0f}" for x in a["recall"]),
                  "  - all: " + " ".join(f"{100 * x / ko[m]['normal_recall_eager']:.0f}" for x in b["recall"])]
        L += ["", "Per included pair (peaks are the Milestone 2 validation transfer peaks, results/m2_analysis/p5):", "",
              "| pair | recipient write peak (depth) | recipient reading finished, last token (depth) | write peak ≤ reading finished? | all tokens (depth) | ≤ ? | donor read peak (depth) | donor completion (depth) | read peak ≥ completion? |",
              "|---|---|---|---|---|---|---|---|---|"]
        rows = []
        for q in inc:
            d, r = q.split("__to__")
            p5 = rj(f"results/m2_analysis/p5/{q}/summary.json")["p5"]
            wl, wa = ko[r]["reading_finished"]["last"]["depth"], ko[r]["reading_finished"]["all"]["depth"]
            row = {"pair": q, "write_peak": p5["recipient_peak_depth"], "reading_finished_last": wl, "reading_finished_all": wa,
                   "write_le_reading_last": None if wl is None else bool(p5["recipient_peak_depth"] <= wl),
                   "write_le_reading_all": None if wa is None else bool(p5["recipient_peak_depth"] <= wa),
                   "read_peak": p5["donor_peak_depth"], "completion": comp[d]["completion_depth"],
                   "read_ge_completion": bool(p5["donor_peak_depth"] >= comp[d]["completion_depth"])}
            rows.append(row)
            yn = lambda b: "–" if b is None else ("yes" if b else "no")  # noqa: E731
            f2 = lambda x: "–" if x is None else f"{x:.2f}"  # noqa: E731
            L.append(f"| {short(q)} | {row['write_peak']:.2f} | {f2(wl)} | {yn(row['write_le_reading_last'])} | {f2(wa)} | {yn(row['write_le_reading_all'])} | "
                     f"{row['read_peak']:.2f} | {row['completion']:.2f} | {yn(row['read_ge_completion'])} |")
        cnt = lambda k: f"{sum(bool(x[k]) for x in rows if x[k] is not None)} of {sum(x[k] is not None for x in rows)}"  # noqa: E731
        L += ["", f"Write peak at or before reading-finished (last token): {cnt('write_le_reading_last')}; (all tokens): {cnt('write_le_reading_all')}. "
              f"Read peak at or after completion: {cnt('read_ge_completion')}.", ""]
        run.write_json("mechanism.json", {"label": LABEL, "pairs": rows})
        run.finish({"label": LABEL, "write_le_reading_last": cnt("write_le_reading_last"), "write_le_reading_all": cnt("write_le_reading_all"),
                    "read_ge_completion": cnt("read_ge_completion")})

    # ---- 3 --------------------------------------------------------------------------------------------
    p = os.path.join(R, "toy", "report.md")
    if os.path.exists(p):
        L += ["## 3. Toy transformers (results/m2x/toy)", ""] + [l.replace("(surfaces.png)", "(../results/m2x/toy/surfaces.png)") for l in md_body(p)[1:]] + [""]

    # ---- GPU time -------------------------------------------------------------------------------------
    t, tj = gpu_time()
    L += ["## GPU time (results/m2x/logs/gpu_time.log)", ""] + t + [""]
    os.makedirs(os.path.join(R, "report"), exist_ok=True)
    with open(os.path.join(R, "report", "gpu_time.json"), "w", encoding="utf-8") as f:
        json.dump(tj, f, indent=2)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {args.out} ({len(L)} lines)")


if __name__ == "__main__":
    main()
