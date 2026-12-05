#!/usr/bin/env python
"""Block F (exploratory, after Milestone 2), step 1 and step 2e(i): CPU analyses from saved Milestone 2 runs.

Nothing here changes a confirmatory number; every output is labelled "exploratory (after Milestone 2)" and goes to
results/m2x/<analysis>/ (config.yaml, meta.json, a JSON with every number, a markdown table, figures).

  criteria    1a  per-pair criteria and Gate 1b under the primary map, completion seeds 1-5 and the span-restricted map
  chance      1b  pair-count chance rate with and without replacement, against the controls table
  symmetry    1c  the two directions of each unordered pair on one plane; bounds for symmetric scores
  templates   1d  depth templates, leave-one-pair-out and leave-one-model-out; cells for step 2a
  p5relation  1e  transfer peak and Δ per relation (>= 30 validation facts)
  mknnpeak    1f  where raw mutual kNN is highest
  completion  2e(i) answer-probe accuracy per layer and the completion layer of each model
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt import m2x  # noqa: E402
from pkt.evaluate import milestone2_pair_names, replication_criteria, same_relation_chance_rate  # noqa: E402
from pkt.pipeline import peak_distance, transfer_surface  # noqa: E402
from pkt.run import start_run  # noqa: E402
from pkt.stats import spearman  # noqa: E402
from pkt.surfaces import p5_delta, peak_centroid  # noqa: E402

LABEL = "exploratory (after Milestone 2)"
SWEEP, P1, P2, GATE = "results/m2_sweep", "results/m2_analysis/p1", "results/m2_analysis/p2", "results/m2_gate1b/gate1b.json"
M1X = "results/m1_exploratory"
MODELS = ["qwen2.5-7b", "mistral-7b-v0.3", "gemma-2-9b", "falcon3-7b"]
SHORT = {"qwen2.5-7b": "qwen", "mistral-7b-v0.3": "mistral", "gemma-2-9b": "gemma", "falcon3-7b": "falcon",
         "qwen2.5-1.5b": "qwen1.5", "granite-3.1-2b": "granite", "llama-3.2-3b": "llama"}
SCORES = [("mknn", "raw"), ("mknn", "zscore"), ("cka", "raw"), ("cka", "zscore")]


def rj(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def short(pair: str) -> str:
    d, r = pair.split("__to__")
    return f"{SHORT[d]}→{SHORT[r]}"


def pairs() -> list[str]:
    return milestone2_pair_names()


INCLUDED_OVERRIDE: list[str] | None = None  # Block G: pairs meeting the criteria under another map


def included() -> list[str]:
    """Included pairs of Milestone 2 (Gate 1b file), unless another list was set (--included-json, Block G)."""
    if INCLUDED_OVERRIDE is not None:
        return list(INCLUDED_OVERRIDE)
    return rj(GATE)["included"]["included"]


def summary(pair: str, root: str = SWEEP) -> dict:
    return rj(os.path.join(root, pair, "summary.json"))


def transfer(pair: str, root: str = SWEEP) -> pd.DataFrame:
    return transfer_surface(pd.read_parquet(os.path.join(root, pair, "val_grid.parquet")))


def similarity(pair: str, measure: str, version: str, root: str = P1) -> pd.DataFrame:
    """Similarity surface of a directed pair on its own (donor, recipient) axes. Step 06 ran on included pairs only;
    for the others the reverse direction's surface is transposed (same shared facts, same per-model training
    statistics, and the measures are symmetric in the two models)."""
    d, r = pair.split("__to__")
    p = os.path.join(root, pair, "similarity_surfaces.parquet")
    if os.path.exists(p):
        s = pd.read_parquet(p)
        flip = False
    else:
        s = pd.read_parquet(os.path.join(root, f"{r}__to__{d}", "similarity_surfaces.parquet"))
        flip = True
    s = s[(s.measure == measure) & (s.version == version)][["layer_A", "layer_B", "value"]]
    s = m2x.transpose_surface(s) if flip else s.sort_values(["layer_A", "layer_B"]).reset_index(drop=True)
    return s


def argmax_cell(surface: pd.DataFrame) -> tuple[int, int]:
    """Highest cell; ties go to the lowest (layer_A, layer_B), as pkt.evaluate.select_best_cell."""
    g = surface.sort_values(["layer_A", "layer_B"]).reset_index(drop=True)
    row = g[g["value"] == g["value"].max()].iloc[0]
    return int(row["layer_A"]), int(row["layer_B"])


def rho(a: pd.DataFrame, b: pd.DataFrame) -> float:
    m = a.merge(b, on=["layer_A", "layer_B"], suffixes=("_a", "_b"))
    if len(m) != len(a) or len(m) != len(b):
        raise ValueError("surfaces cover different cells")
    return spearman(m["value_a"], m["value_b"])


def write_md(run, name: str, lines: list[str]) -> None:
    with open(run.path(name), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def new_run(out_root: str, name: str, extra: dict | None = None):
    return start_run(os.path.join(out_root, name), {"step": f"m2x_cpu {name}", "label": LABEL, **(extra or {})}, seed=0, force=True)


def fmt(x, nd=3, pct=False) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{100 * x:.1f}" if pct else f"{x:.{nd}f}"


# =================================================================================================
# 1a. Robustness of the per-pair criteria
# =================================================================================================


def cmd_criteria(out_root: str) -> None:
    run = new_run(out_root, "criteria")
    variants = ["primary (seed 0)"] + [f"completion seed {s}" for s in range(1, 6)] + ["span-restricted"]
    per_pair, passes = {}, {v: [] for v in variants}
    for p in pairs():
        s = summary(p)
        band = rj(os.path.join(SWEEP, p, "completion_band.json"))
        acc = {"primary (seed 0)": s["selected"]["test"]["mean"], "span-restricted": s["exploratory_span_restricted_test_acc"],
               **{f"completion seed {k}": band["per_seed"][str(k)] for k in range(1, 6)}}
        crit = {v: replication_criteria(acc[v], s["best_control_acc"], s["self_swap_reference_test"]) for v in variants}
        if crit["primary (seed 0)"] != s["replication_reg2"]:
            raise RuntimeError(f"{p}: recomputed primary criteria differ from the saved ones")
        for v in variants:
            if crit[v]["pass"]:
                passes[v].append(p)
        per_pair[p] = {"transfer": acc, "criteria": crit, "self_swap_reference_test": s["self_swap_reference_test"],
                       "half_self_swap": 0.5 * s["self_swap_reference_test"], "best_control_acc": s["best_control_acc"],
                       "ten_x_best_control": 10 * s["best_control_acc"],
                       "changes_vs_primary": [v for v in variants if crit[v]["pass"] != crit["primary (seed 0)"]["pass"]]}
    gate = {v: {"n_pass": len(passes[v]), "pass": len(passes[v]) >= 6, "passing": passes[v]} for v in variants}
    changed = {p: r["changes_vs_primary"] for p, r in per_pair.items() if r["changes_vs_primary"]}
    run.write_json("criteria.json", {"label": LABEL, "note": "controls and the self-swap reference are the saved Milestone 2 "
                   "values (they do not depend on the completion); only the transfer value changes with the map",
                   "per_pair": per_pair, "gate1b": gate, "pairs_that_change": changed})
    L = [f"# 1a. Per-pair criteria under each map — {LABEL}", "",
         "Test transfer at the validation-selected cell (%), saved Milestone 2 runs. Criteria: > 0, ≥ 10× best control, "
         "≥ 0.5× self-swap reference. p = pass, F = fail.", "",
         "| pair | 10× control | 0.5× self-swap | " + " | ".join(variants) + " | changes |", "|---|---|---|" + "---|" * len(variants) + "---|"]
    for p, r in per_pair.items():
        cells = [f"{100 * r['transfer'][v]:.1f} {'p' if r['criteria'][v]['pass'] else 'F'}" for v in variants]
        L.append(f"| {short(p)} | {100 * r['ten_x_best_control']:.1f} | {100 * r['half_self_swap']:.1f} | " + " | ".join(cells)
                 + f" | {', '.join(r['changes_vs_primary']) or '–'} |")
    L += ["", "| | " + " | ".join(variants) + " |", "|---|" + "---|" * len(variants),
          "| pairs passing (of 12) | " + " | ".join(str(gate[v]["n_pass"]) for v in variants) + " |",
          "| Gate 1b (≥ 6) | " + " | ".join("pass" if gate[v]["pass"] else "fail" for v in variants) + " |"]
    write_md(run, "criteria.md", L)
    run.finish({"label": LABEL, "gate1b": gate, "pairs_that_change": changed})
    print("\n".join(L))


# =================================================================================================
# 1b. Chance rate
# =================================================================================================


def cmd_chance(out_root: str) -> None:
    run = new_run(out_root, "chance")
    facts = pd.read_parquet("results/m1_facts_v2/facts.parquet")
    facts = facts[facts["primary"]]
    recalled = {m: set(pd.read_parquet(f"results/m2_recall/{m}/recall.parquet").query("recalled")["fact_id"]) for m in MODELS}
    saved = rj("results/m2_recall/pair_counts.json")["pairs"]
    out = {}
    for key, s in saved.items():
        a, b = key.split("|")
        shared = facts[facts["fact_id"].isin(recalled[a] & recalled[b])]
        test = shared[shared["split"] == "test"]
        w = m2x.chance_within_relation(test["relation"], test["object"], replacement=True)
        wo = m2x.chance_within_relation(test["relation"], test["object"], replacement=False)
        ctl = same_relation_chance_rate(shared)  # the controls-table definition: all splits pooled, test-weighted
        saved_ctl = {d: rj(os.path.join(SWEEP, d, "controls.json"))["same_relation_chance_rate"]["rate"]
                     for d in (f"{a}__to__{b}", f"{b}__to__{a}")}
        if abs(w["rate"] - s["test_chance_hit_rate_within_relation"]) > 1e-12:
            raise RuntimeError(f"{key}: the with-replacement rate does not reproduce pair_counts.json")
        out[key] = {"n_test": int(len(test)), "with_replacement_saved_column": w["rate"],
                    "without_replacement_test_facts": wo["rate"], "n_test_in_singleton_relations": wo["n_excluded_singleton"],
                    "controls_definition_recomputed": ctl["rate"], "controls_table_saved": saved_ctl,
                    "controls_recomputed_matches_saved": bool(all(abs(v - ctl["rate"]) < 1e-12 for v in saved_ctl.values())),
                    "diff_new_minus_controls_points": 100 * (wo["rate"] - ctl["rate"])}
    run.write_json("chance.json", {"label": LABEL, "definitions": {
        "with replacement": "sum over answers of p^2 within each relation of the pair's test facts, weighted by test facts (a fact can match itself; a relation with one test fact contributes 1)",
        "without replacement": "sum over answers of c(c-1)/(n(n-1)) within each relation of the pair's test facts, weighted by test facts; relations with one test fact are left out",
        "controls table": "pkt.evaluate.same_relation_chance_rate: the same without-replacement rate with answer counts pooled over the pair's shared facts of all splits, weighted by test facts"},
        "pairs": out})
    L = [f"# 1b. Chance rate (within relation) — {LABEL}", "",
         "| pair | test facts | with replacement (old column) | without replacement (test facts) | controls table (all splits pooled) | new − controls (points) |",
         "|---|---|---|---|---|---|"]
    for k, r in out.items():
        a, b = k.split("|")
        L.append(f"| {SHORT[a]}\\|{SHORT[b]} | {r['n_test']} | {100 * r['with_replacement_saved_column']:.2f} | "
                 f"{100 * r['without_replacement_test_facts']:.2f} | {100 * r['controls_definition_recomputed']:.2f} | "
                 f"{r['diff_new_minus_controls_points']:+.2f} |")
    L += ["", "All values in %. The controls-table value recomputed from the recall files equals the saved "
          f"controls.json value for both directions of every pair: {all(r['controls_recomputed_matches_saved'] for r in out.values())}."]
    write_md(run, "chance.md", L)
    run.finish({"label": LABEL, "pairs": out})
    print("\n".join(L))


# =================================================================================================
# 1c. Symmetry
# =================================================================================================


def symmetry_tables(transfer_of, tag: str) -> dict:
    """Per unordered pair (X, Y), X before Y in MODELS: both directions' surfaces on the (X depth, Y depth) plane."""
    inc = set(included())
    out = {}
    for i, X in enumerate(MODELS):
        for Y in MODELS[i + 1:]:
            xy, yx = f"{X}__to__{Y}", f"{Y}__to__{X}"
            nX, nY = summary(xy)["n_layers_A"], summary(xy)["n_layers_B"]
            T1 = transfer_of(xy)                            # layer_A = X (donor), layer_B = Y (recipient)
            T2 = m2x.transpose_surface(transfer_of(yx))     # Y→X put on the same axes: layer_A = X, layer_B = Y
            p1, p2 = peak_centroid(T1, nX, nY), peak_centroid(T2, nX, nY)
            d = peak_distance(p1, p2)
            c = rho(T1, T2)
            scores = {}
            for meas, ver in SCORES:
                S = similarity(xy, meas, ver)
                q = peak_centroid(S, nX, nY)
                r1, r2 = rho(S, T1), rho(S, T2)
                scores[f"{meas}/{ver}"] = {"peak": [q["depth_A"], q["depth_B"]], "dist_to_peak_xy": peak_distance(q, p1),
                                           "dist_to_peak_yx": peak_distance(q, p2),
                                           "mean_peak_distance": (peak_distance(q, p1) + peak_distance(q, p2)) / 2,
                                           "rho_xy": r1, "rho_yx": r2, "mean_rho": (r1 + r2) / 2}
            out[f"{X}|{Y}"] = {"X": X, "Y": Y, "surfaces": tag, "included": {xy: xy in inc, yx: yx in inc},
                               "peak_xy": [p1["depth_A"], p1["depth_B"]], "peak_yx": [p2["depth_A"], p2["depth_B"]],
                               "peak_xy_max": p1["max"], "peak_yx_max": p2["max"],
                               "distance_between_peaks": d, "half_distance_bound": d / 2,
                               "spearman_between_directions": c, "bound_mean_rho": m2x.symmetric_rho_bound(c),
                               "antisymmetric_rank_share": m2x.antisymmetric_rank_share(
                                   m2x.to_matrix(T1)[0], m2x.to_matrix(T2)[0]),
                               "scores": scores}
    return out


def symmetry_md(out: dict, title: str) -> list[str]:
    L = [f"# {title} — {LABEL}", "",
         "For the unordered pair X|Y both transfer surfaces are put on the plane (X depth, Y depth). Peaks follow "
         "Registration 2 (mean depth of cells ≥ 90% of the maximum). A symmetric score has one surface for both "
         "directions, so its mean peak distance is at least half the distance between the two transfer peaks, and its "
         "mean ρ over the two directions is at most sqrt((1 + c)/2), c = Spearman ρ between the two directions' surfaces. "
         "Antisymmetric share = (1 − c)/2. (excl.) = direction not among the included pairs.", ""]
    for k, r in out.items():
        X, Y = SHORT[r["X"]], SHORT[r["Y"]]
        fx = "" if r["included"][f"{r['X']}__to__{r['Y']}"] else " (excl.)"
        fy = "" if r["included"][f"{r['Y']}__to__{r['X']}"] else " (excl.)"
        L += [f"## {X} | {Y}", "",
              f"- {X}→{Y}{fx} transfer peak at ({X} {r['peak_xy'][0]:.2f}, {Y} {r['peak_xy'][1]:.2f}); "
              f"{Y}→{X}{fy} transfer peak at ({X} {r['peak_yx'][0]:.2f}, {Y} {r['peak_yx'][1]:.2f}).",
              f"- Distance between the two peaks {r['distance_between_peaks']:.3f}; half of it (lower bound on any symmetric "
              f"score's mean peak distance) {r['half_distance_bound']:.3f}.",
              f"- Spearman ρ between the two directions' surfaces c = {r['spearman_between_directions']:+.3f}; bound on mean ρ "
              f"{r['bound_mean_rho']:.3f}; share of rank variance in the antisymmetric part {r['antisymmetric_rank_share']:.3f}.", "",
              f"| symmetric score | peak ({X}, {Y}) | distance to {X}→{Y} peak | distance to {Y}→{X} peak | mean peak distance (bound {r['half_distance_bound']:.3f}) | ρ with {X}→{Y} | ρ with {Y}→{X} | mean ρ (bound {r['bound_mean_rho']:.3f}) |",
              "|---|---|---|---|---|---|---|---|"]
        for name, s in r["scores"].items():
            L.append(f"| {name} | ({s['peak'][0]:.2f}, {s['peak'][1]:.2f}) | {s['dist_to_peak_xy']:.3f} | {s['dist_to_peak_yx']:.3f} | "
                     f"{s['mean_peak_distance']:.3f} | {s['rho_xy']:+.3f} | {s['rho_yx']:+.3f} | {s['mean_rho']:+.3f} |")
        L.append("")
    return L


def symmetry_figures(run, out: dict, transfer_of) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for k, r in out.items():
        X, Y = r["X"], r["Y"]
        xy, yx = f"{X}__to__{Y}", f"{Y}__to__{X}"
        nX, nY = summary(xy)["n_layers_A"], summary(xy)["n_layers_B"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
        q = r["scores"]["mknn/raw"]["peak"]
        for ax, (name, T) in zip(axes, ((xy, transfer_of(xy)), (yx, m2x.transpose_surface(transfer_of(yx))))):
            M, lx, ly = m2x.to_matrix(T)
            dx, dy = (np.array(lx) + 1) / nX, (np.array(ly) + 1) / nY
            im = ax.pcolormesh(dx, dy, 100 * M.T, shading="nearest", cmap="viridis")
            fig.colorbar(im, ax=ax, label="validation transfer (%)")
            ax.plot(*r["peak_xy"], marker="o", ms=11, mfc="none", mec="white", mew=2, ls="none", label=f"{short(xy)} transfer peak")
            ax.plot(*r["peak_yx"], marker="s", ms=11, mfc="none", mec="red", mew=2, ls="none", label=f"{short(yx)} transfer peak")
            ax.plot(*q, marker="x", ms=11, mec="orange", mew=2.5, ls="none", label="mutual kNN (raw) peak")
            ax.set_title(short(name) + ("" if r["included"][name] else "  (excluded direction)"))
            ax.set_xlabel(f"{SHORT[X]} depth")
        axes[0].set_ylabel(f"{SHORT[Y]} depth")
        axes[1].legend(loc="upper right", fontsize=7, framealpha=0.8)
        fig.suptitle(f"{SHORT[X]} | {SHORT[Y]}: both directions on one plane ({r['surfaces']}) — {LABEL}", fontsize=10)
        fig.tight_layout()
        fig.savefig(run.path(f"symmetry_{SHORT[X]}_{SHORT[Y]}.png"), dpi=130)
        plt.close(fig)


def cmd_symmetry(out_root: str, sweep_root: str | None = None, name: str = "symmetry", tag: str | None = None) -> None:
    tag = tag or ("primary map, Milestone 2 validation surfaces" if sweep_root is None else "span-restricted map, validation surfaces (step 2d)")
    transfer_of = (lambda p: transfer(p)) if sweep_root is None else (lambda p: transfer(p, sweep_root))
    run = new_run(out_root, name, {"sweep_root": sweep_root or SWEEP})
    out = symmetry_tables(transfer_of, tag)
    run.write_json("symmetry.json", {"label": LABEL, "surfaces": tag, "pairs": out})
    L = symmetry_md(out, f"1c. Symmetry of the two directions ({tag})")
    write_md(run, "symmetry.md", L)
    symmetry_figures(run, out, transfer_of)
    run.finish({"label": LABEL, "pairs": {k: {x: v[x] for x in ("distance_between_peaks", "half_distance_bound",
                "spearman_between_directions", "bound_mean_rho", "antisymmetric_rank_share")} for k, v in out.items()}})
    print("\n".join(L))


# =================================================================================================
# 1d. Depth templates
# =================================================================================================


def depths(T: pd.DataFrame, nA: int, nB: int) -> tuple[np.ndarray, np.ndarray]:
    return (T["layer_A"].to_numpy() + 1) / nA, (T["layer_B"].to_numpy() + 1) / nB


def template_scores(T: pd.DataFrame, nA: int, nB: int, train_binned: list[np.ndarray]) -> dict:
    """ρ of templates (i) and (ii), fitted on the given training pairs, with the held-out surface T, and the cell
    each template selects on T's grid."""
    dA, dB = depths(T, nA, nB)
    mean_t = m2x.mean_template(train_binned)
    rank1_t, f, g = m2x.rank1_template(mean_t)
    res = {"n_train_pairs": len(train_binned), "rank1_f_donor": f.tolist(), "rank1_g_recipient": g.tolist()}
    for key, tmpl in (("mean", mean_t), ("rank1", rank1_t)):
        S = T[["layer_A", "layer_B"]].assign(value=m2x.interpolate_template(tmpl, dA, dB))
        res[key] = {"rho": rho(S, T), "cell": list(argmax_cell(S))}
    return res


def cmd_templates(out_root: str, sweep_root: str | None = None, name: str = "templates") -> None:
    root = sweep_root or SWEEP
    run = new_run(out_root, name, {"sweep_root": root})
    inc = included()
    all_pairs = pairs()
    T = {p: transfer(p, root) for p in all_pairs}
    n = {p: (summary(p)["n_layers_A"], summary(p)["n_layers_B"]) for p in all_pairs}
    binned = {p: m2x.binned_normalised_surface(T[p], *n[p]) for p in inc}
    per_pair, cells = {}, {}
    for p in all_pairs:
        d, r = p.split("__to__")
        dA, dB = depths(T[p], *n[p])
        res = {"included": p in inc, "val_selected": list(argmax_cell(T[p]))}
        res["lopo"] = template_scores(T[p], *n[p], [binned[q] for q in inc if q != p])
        for role, m in (("donor_out", d), ("recipient_out", r)):
            train = [binned[q] for q in inc if m not in q.split("__to__")]
            res[f"lomo_{role}"] = {"held_out_model": m, **template_scores(T[p], *n[p], train)}
        S3 = T[p][["layer_A", "layer_B"]].assign(value=m2x.matched_depth_template(dA, dB))
        res["matched_depth"] = {"rho": rho(S3, T[p]), "cell": list(argmax_cell(S3)),
                                "note": "many cells tie at matched depth; the cell is the first by (layer_A, layer_B)"}
        res["scores"] = {}
        for meas, ver in SCORES:
            S = similarity(p, meas, ver)
            res["scores"][f"{meas}/{ver}"] = {"rho": rho(S, T[p]), "cell": list(argmax_cell(S))}
        p2 = os.path.join(P2, p, "rpa_surface.parquet")
        if os.path.exists(p2):
            R = pd.read_parquet(p2).rename(columns={"rpa": "value"})[["layer_A", "layer_B", "value"]]
            res["rpa"] = {"rho": rho(R, T[p]), "cell": list(argmax_cell(R))}
        per_pair[p] = res
        cells[p] = {"mknn_raw": res["scores"]["mknn/raw"]["cell"], "mknn_zscore": res["scores"]["mknn/zscore"]["cell"],
                    "cka_raw": res["scores"]["cka/raw"]["cell"],
                    "template_ii_lomo_donor_out": res["lomo_donor_out"]["rank1"]["cell"],
                    "template_ii_lomo_recipient_out": res["lomo_recipient_out"]["rank1"]["cell"]}
    # Milestone 1 pairs (exploratory sweeps), templates fitted on all nine included Milestone 2 pairs
    m1 = {}
    all_binned = [binned[q] for q in inc]
    m1_root = os.path.join(M1X, "sweep")
    for p in sorted(os.listdir(m1_root)):
        s = summary(p, m1_root)
        Tm = transfer(p, m1_root)
        nA, nB = s["n_layers_A"], s["n_layers_B"]
        dA, dB = depths(Tm, nA, nB)
        res = {"grid_max_depth": [float(dA.max()), float(dB.max())], "val_selected": list(argmax_cell(Tm)),
               "templates_all9": template_scores(Tm, nA, nB, all_binned)}
        S3 = Tm[["layer_A", "layer_B"]].assign(value=m2x.matched_depth_template(dA, dB))
        res["matched_depth"] = {"rho": rho(S3, Tm), "cell": list(argmax_cell(S3))}
        res["scores"] = {}
        p1 = os.path.join(M1X, "p1", p, "similarity_surfaces.parquet")
        if os.path.exists(p1):
            sims = pd.read_parquet(p1)
            for meas, ver in SCORES:
                S = sims[(sims.measure == meas) & (sims.version == ver)][["layer_A", "layer_B", "value"]]
                res["scores"][f"{meas}/{ver}"] = {"rho": rho(S, Tm), "cell": list(argmax_cell(S))}
        p2 = os.path.join(M1X, "p2", p, "rpa_surface.parquet")
        if os.path.exists(p2):
            R = pd.read_parquet(p2).rename(columns={"rpa": "value"})[["layer_A", "layer_B", "value"]]
            res["rpa"] = {"rho": rho(R, Tm), "cell": list(argmax_cell(R))}
        m1[p] = res

    def med(get) -> float:
        return float(np.median([get(per_pair[p]) for p in inc]))

    cols = [("(i) mean, LOPO", lambda r: r["lopo"]["mean"]["rho"]), ("(ii) rank-1, LOPO", lambda r: r["lopo"]["rank1"]["rho"]),
            ("(i) LOMO donor out", lambda r: r["lomo_donor_out"]["mean"]["rho"]),
            ("(i) LOMO recipient out", lambda r: r["lomo_recipient_out"]["mean"]["rho"]),
            ("(ii) LOMO donor out", lambda r: r["lomo_donor_out"]["rank1"]["rho"]),
            ("(ii) LOMO recipient out", lambda r: r["lomo_recipient_out"]["rank1"]["rho"]),
            ("(iii) matched depth", lambda r: r["matched_depth"]["rho"]),
            ("mkNN raw", lambda r: r["scores"]["mknn/raw"]["rho"]), ("mkNN z", lambda r: r["scores"]["mknn/zscore"]["rho"]),
            ("CKA raw", lambda r: r["scores"]["cka/raw"]["rho"]), ("CKA z", lambda r: r["scores"]["cka/zscore"]["rho"]),
            ("RPA", lambda r: r["rpa"]["rho"] if "rpa" in r else float("nan"))]
    medians = {c: med(g) for c, g in cols}
    run.write_json("templates.json", {"label": LABEL, "sweep_root": root, "n_bins": m2x.N_BINS,
                                      "note": "templates are fitted on included pairs only; LOMO has two folds per pair "
                                              "(the donor's model held out, the recipient's model held out)",
                                      "per_pair": per_pair, "medians_included": medians, "milestone1_pairs": m1})
    run.write_json("selected_cells.json", cells)
    L = [f"# 1d. Depth templates — {LABEL}", "",
         f"Spearman ρ between each predictor and the pair's validation transfer surface ({root}). Templates are fitted on "
         "included pairs only (the held-out pair, or every pair involving the held-out model, removed). "
         "LOPO = leave one pair out; LOMO = leave one model out (two folds per pair). (excl.) = not an included pair.", "",
         "| pair | " + " | ".join(c for c, _ in cols) + " |", "|---|" + "---|" * len(cols)]
    for p in all_pairs:
        L.append(f"| {short(p)}{'' if p in inc else ' (excl.)'} | " + " | ".join(fmt(g(per_pair[p]), 2) for _, g in cols) + " |")
    L.append("| **median, included pairs** | " + " | ".join(f"**{medians[c]:.2f}**" for c, _ in cols) + " |")
    L += ["", "## Cell each predictor selects (ℓA, ℓB)", "",
          "| pair | validation-selected | (i) LOPO | (ii) LOPO | (ii) LOMO donor out | (ii) LOMO recipient out | (iii) | mkNN raw | mkNN z | CKA raw |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for p in all_pairs:
        r = per_pair[p]
        c = lambda x: f"({x[0]}, {x[1]})"  # noqa: E731
        L.append(f"| {short(p)} | {c(r['val_selected'])} | {c(r['lopo']['mean']['cell'])} | {c(r['lopo']['rank1']['cell'])} | "
                 f"{c(r['lomo_donor_out']['rank1']['cell'])} | {c(r['lomo_recipient_out']['rank1']['cell'])} | {c(r['matched_depth']['cell'])} | "
                 f"{c(r['scores']['mknn/raw']['cell'])} | {c(r['scores']['mknn/zscore']['cell'])} | {c(r['scores']['cka/raw']['cell'])} |")
    L += ["", f"## Milestone 1 pairs (exploratory sweeps), templates fitted on all {len(inc)} included Milestone 2 pairs", "",
          "| pair | grid max depth (A, B) | (i) mean | (ii) rank-1 | (iii) matched depth | mkNN raw | mkNN z | CKA raw | CKA z | RPA | cell (ii) / validation-selected |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for p, r in m1.items():
        sc = lambda k: fmt(r["scores"][k]["rho"], 2) if k in r["scores"] else "–"  # noqa: E731
        L.append(f"| {short(p)} | ({r['grid_max_depth'][0]:.2f}, {r['grid_max_depth'][1]:.2f}) | {r['templates_all9']['mean']['rho']:.2f} | "
                 f"{r['templates_all9']['rank1']['rho']:.2f} | {r['matched_depth']['rho']:.2f} | {sc('mknn/raw')} | {sc('mknn/zscore')} | "
                 f"{sc('cka/raw')} | {sc('cka/zscore')} | {fmt(r['rpa']['rho'], 2) if 'rpa' in r else '–'} | "
                 f"{tuple(r['templates_all9']['rank1']['cell'])} / {tuple(r['val_selected'])} |")
    write_md(run, "templates.md", L)
    run.finish({"label": LABEL, "medians_included": medians})
    print("\n".join(L))


# =================================================================================================
# 1e. P5 by relation
# =================================================================================================


def cmd_p5relation(out_root: str, min_facts: int = 30) -> None:
    run = new_run(out_root, "p5_relation", {"min_val_facts": min_facts})
    inc = set(included())
    out, missing = {}, []
    for p in pairs():
        f = os.path.join(SWEEP, p, "val_outcomes.parquet")
        if not os.path.exists(f):
            missing.append(p)
            continue
        oc = pd.read_parquet(f)
        s = summary(p)
        nA, nB = s["n_layers_A"], s["n_layers_B"]
        if oc[["layer_A", "layer_B"]].drop_duplicates().shape[0] != s["n_cells"]:
            raise RuntimeError(f"{p}: per-fact outcomes do not cover every cell")
        vp = pd.read_parquet(os.path.join(SWEEP, p, "val_pairs.parquet"))
        vp["relation"] = vp["donor_fact_id"].str.split("::").str[0]
        counts = vp["relation"].value_counts()
        allr = p5_delta(oc, nA, nB, n_boot=1000, seed=0)
        rels = {}
        for rel in sorted(counts[counts >= min_facts].index):
            idx = vp.loc[vp["relation"] == rel, "pair_idx"]
            sub = oc[oc["pair_idx"].isin(idx)]
            surf = sub.groupby(["layer_A", "layer_B"], as_index=False)["success"].mean().rename(columns={"success": "value"})
            pk = peak_centroid(surf, nA, nB)
            if pk["undefined"]:
                rels[rel] = {"n_val": int(len(idx)), "undefined": True, "max": pk["max"]}
                continue
            dl = p5_delta(sub, nA, nB, n_boot=1000, seed=0)
            rels[rel] = {"n_val": int(len(idx)), "undefined": False, "max": pk["max"], "n_peak_cells": pk["n_cells"],
                         "donor_peak_depth": pk["depth_A"], "recipient_peak_depth": pk["depth_B"],
                         "delta": dl["delta"], "lo": dl["lo"], "hi": dl["hi"], "n_boot_undefined": dl["n_boot_undefined"]}
        out[p] = {"included": p in inc, "all_relations": {k: allr[k] for k in ("delta", "lo", "hi", "donor_peak_depth", "recipient_peak_depth", "n_facts")},
                  "relations": rels, "relations_below_threshold": {k: int(v) for k, v in counts[counts < min_facts].items()}}
    run.write_json("p5_relation.json", {"label": LABEL, "min_val_facts": min_facts, "pairs_without_per_fact_outcomes": missing, "pairs": out})
    L = [f"# 1e. P5 by relation — {LABEL}", "",
         f"Transfer peak (Registration 2 definition) and Δ = donor peak depth − recipient peak depth on the validation facts of one "
         f"relation, for every relation with at least {min_facts} validation pairs in that pair; 95% bootstrap CI over those facts "
         "(1,000 resamples). Per-fact outcomes were saved for every cell of all 12 pairs." if not missing else f"Missing per-fact outcomes: {missing}", "",
         "| pair | relation | val facts | max transfer (%) | donor peak | recipient peak | Δ [95% CI] |", "|---|---|---|---|---|---|---|"]
    n_pos = n_all = n_pos_inc = n_all_inc = 0
    for p, r in out.items():
        a = r["all_relations"]
        L.append(f"| {short(p)}{'' if r['included'] else ' (excl.)'} | all | {a['n_facts']} | | {a['donor_peak_depth']:.2f} | {a['recipient_peak_depth']:.2f} | "
                 f"{a['delta']:+.2f} [{a['lo']:+.2f}, {a['hi']:+.2f}] |")
        for rel, x in r["relations"].items():
            if x["undefined"]:
                L.append(f"| | {rel} | {x['n_val']} | {100 * x['max']:.1f} | – | – | undefined (no transfer) |")
                continue
            n_all += 1
            n_pos += x["delta"] > 0
            n_all_inc += r["included"]
            n_pos_inc += r["included"] and x["delta"] > 0
            L.append(f"| | {rel} | {x['n_val']} | {100 * x['max']:.1f} | {x['donor_peak_depth']:.2f} | {x['recipient_peak_depth']:.2f} | "
                     f"{x['delta']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}] |")
    L += ["", f"Δ > 0 in {n_pos} of {n_all} (pair, relation) surfaces with a defined peak over all 12 pairs; "
          f"in {n_pos_inc} of {n_all_inc} over the nine included pairs."]
    write_md(run, "p5_relation.md", L)
    run.finish({"label": LABEL, "n_pair_relation": n_all, "n_delta_positive": int(n_pos),
                "n_pair_relation_included": int(n_all_inc), "n_delta_positive_included": int(n_pos_inc)})
    print("\n".join(L))


# =================================================================================================
# 1f. Where raw mutual kNN is highest
# =================================================================================================


def cmd_mknnpeak(out_root: str) -> None:
    run = new_run(out_root, "mknn_peak")
    inc = set(included())
    out = {}
    for p in pairs():
        s = summary(p)
        nA, nB = s["n_layers_A"], s["n_layers_B"]
        S = similarity(p, "mknn", "raw")
        lA, lB = argmax_cell(S)
        pk = peak_centroid(S, nA, nB)
        tp = peak_centroid(transfer(p), nA, nB)
        out[p] = {"included": p in inc, "from_transpose": not os.path.exists(os.path.join(P1, p, "similarity_surfaces.parquet")),
                  "argmax": {"layer_A": lA, "layer_B": lB, "depth_A": (lA + 1) / nA, "depth_B": (lB + 1) / nB, "value": float(S["value"].max())},
                  "peak_region": {"depth_A": pk["depth_A"], "depth_B": pk["depth_B"], "n_cells": pk["n_cells"]},
                  "transfer_peak": {"depth_A": tp["depth_A"], "depth_B": tp["depth_B"]},
                  "lowest_grid_depth_B": 1 / nB, "recipient_depth_le_0.05": bool((lB + 1) / nB <= 0.05)}
    n5 = sum(r["recipient_depth_le_0.05"] for r in out.values())
    n5d = sum(r["argmax"]["depth_A"] <= 0.05 for r in out.values())
    run.write_json("mknn_peak.json", {"label": LABEL, "pairs": out, "n_recipient_depth_le_0.05": n5, "n_donor_depth_le_0.05": n5d})
    L = [f"# 1f. Where raw mutual kNN is highest — {LABEL}", "",
         "Highest cell of the raw mutual kNN surface (k = 10, cosine, validation facts; ties to the lowest layers). "
         "Plato's Key reports that the mutual-kNN-selected layers usually fall in the first 5% of depth. The first grid layer "
         "sits at depth 1/n_layers (0.036 for 28 layers, 0.031 for Mistral, 0.024 for Gemma), so only layer 0 is within 5%. "
         "(excl.) pairs use the transposed surface of the reverse direction.", "",
         "| pair | highest cell (ℓA, ℓB) | donor depth | recipient depth | value | peak region (donor, recipient) | transfer peak (donor, recipient) |",
         "|---|---|---|---|---|---|---|"]
    for p, r in out.items():
        a = r["argmax"]
        L.append(f"| {short(p)}{'' if r['included'] else ' (excl.)'} | ({a['layer_A']}, {a['layer_B']}) | {a['depth_A']:.2f} | {a['depth_B']:.2f} | "
                 f"{a['value']:.3f} | ({r['peak_region']['depth_A']:.2f}, {r['peak_region']['depth_B']:.2f}) | "
                 f"({r['transfer_peak']['depth_A']:.2f}, {r['transfer_peak']['depth_B']:.2f}) |")
    L += ["", f"Highest cell within the first 5% of the recipient's depth: {n5} of 12 pairs; of the donor's depth: {n5d} of 12."]
    write_md(run, "mknn_peak.md", L)
    run.finish({"label": LABEL, "n_recipient_depth_le_0.05": n5, "n_donor_depth_le_0.05": n5d})
    print("\n".join(L))


# =================================================================================================
# 2e(i). Completion layer from the saved answer probes
# =================================================================================================


def cmd_completion(out_root: str) -> None:
    run = new_run(out_root, "completion")
    frames = [pd.read_parquet(os.path.join(P2, p, "own_probe_acc.parquet")).assign(pair=p) for p in included()]
    df = pd.concat(frames, ignore_index=True)
    out = {}
    for m in MODELS:
        d = df[df.model == m]
        # the probe is fitted on the model's own facts, so every pair directory holding the model must agree
        spread = d.groupby("layer")["val_acc_own_facts"].agg(lambda x: x.max() - x.min()).max()
        if spread > 1e-12:
            raise RuntimeError(f"{m}: own-facts probe accuracy differs between pair directories (spread {spread})")
        c = d.groupby("layer", as_index=False)["val_acc_own_facts"].first().sort_values("layer")
        n_layers = next(summary(p)["n_layers_A"] for p in pairs() if p.startswith(m + "__to__"))
        l = m2x.first_layer_reaching(c["layer"], c["val_acc_own_facts"])
        out[m] = {"n_layers": n_layers, "layers": c["layer"].tolist(), "probe_acc": c["val_acc_own_facts"].tolist(),
                  "max": float(c["val_acc_own_facts"].max()), "argmax_layer": int(c.loc[c["val_acc_own_facts"].idxmax(), "layer"]),
                  "completion_layer": l, "completion_depth": (l + 1) / n_layers}
    run.write_json("completion.json", {"label": LABEL, "definition": "first layer whose answer-probe accuracy on the model's own "
                   "validation facts reaches 90% of the maximum over layers (probes of step 07, results/m2_analysis/p2)", "models": out})
    L = [f"# 2e(i). Answer-probe accuracy per layer and completion layer — {LABEL}", "",
         "| model | layers probed | max probe accuracy (layer) | completion layer (depth) |", "|---|---|---|---|"]
    for m, r in out.items():
        L.append(f"| {SHORT[m]} | {len(r['layers'])} of {r['n_layers']} | {100 * r['max']:.1f}% ({r['argmax_layer']}) | "
                 f"{r['completion_layer']} ({r['completion_depth']:.2f}) |")
    write_md(run, "completion.md", L)
    run.finish({"label": LABEL, "models": {m: {k: r[k] for k in ("completion_layer", "completion_depth", "max")} for m, r in out.items()}})
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["criteria", "chance", "symmetry", "templates", "p5relation", "mknnpeak", "completion", "all"])
    ap.add_argument("--out-root", default="results/m2x")
    ap.add_argument("--sweep-root", default=None, help="symmetry/templates on another set of surfaces (step 2d)")
    ap.add_argument("--name", default=None, help="output directory name (with --sweep-root)")
    ap.add_argument("--included-json", default=None, help="JSON list of pairs to use as the included pairs (Block G)")
    ap.add_argument("--tag", default=None, help="description of the surfaces, for titles (symmetry)")
    a = ap.parse_args()
    if a.included_json:
        INCLUDED_OVERRIDE = rj(a.included_json)
    if a.command in ("criteria", "all"):
        cmd_criteria(a.out_root)
    if a.command in ("chance", "all"):
        cmd_chance(a.out_root)
    if a.command in ("symmetry", "all"):
        cmd_symmetry(a.out_root, a.sweep_root, a.name or "symmetry", a.tag)
    if a.command in ("templates", "all"):
        cmd_templates(a.out_root, a.sweep_root, a.name or "templates")
    if a.command in ("p5relation", "all"):
        cmd_p5relation(a.out_root)
    if a.command in ("mknnpeak", "all"):
        cmd_mknnpeak(a.out_root)
    if a.command in ("completion", "all"):
        cmd_completion(a.out_root)
