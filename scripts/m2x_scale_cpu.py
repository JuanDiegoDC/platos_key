#!/usr/bin/env python
"""Block G (exploratory, after Milestone 2): CPU analyses of the scale variants, from saved runs only.

  position0  step 1: facts whose last subject token is the first token of the sequence (position 0), per model by
             relation and split; test transfer at the selected cell with and without such a fact on the donor side
             and on the recipient side, for every pair and every map that has test outcomes.
  tables     steps 2-3: per pair and map (Milestone 2 primary, span-restricted sweep, A, B): selected cell, test
             transfer, controls, criteria; pairs meeting the criteria; P5 peaks and Δ; each model's mean donor and
             recipient peak depth. Writes the list of pairs meeting the criteria under each map.
  symmetry / templates  step 3: scripts/m2x_cpu.py's 1c and 1d on a variant's validation surfaces, with the pairs
             meeting the criteria under that variant as the included pairs.

Outputs under results/m2x/scale/<name>/ (config.yaml, meta.json, a JSON with every number, a markdown table).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m2x_cpu  # noqa: E402  (Block F's CPU analyses; reused for symmetry and templates)
from pkt.evaluate import milestone2_pair_names, replication_criteria  # noqa: E402
from pkt.pipeline import model_keys, transfer_surface  # noqa: E402
from pkt.run import start_run  # noqa: E402
from pkt.scale import VARIANTS  # noqa: E402
from pkt.stats import bootstrap_ci  # noqa: E402
from pkt.surfaces import p5_decision, p5_delta, peak_centroid, role_depths  # noqa: E402

LABEL = "exploratory (after Milestone 2)"
OUT = "results/m2x/scale"
M2, SPAN = "results/m2_sweep", "results/m2x/span_sweep"
MODELS = m2x_cpu.MODELS
SHORT = m2x_cpu.SHORT
short = m2x_cpu.short
# map name -> (sweep root, description)
MAPS = {"primary": (M2, "Milestone 2 primary map (seeded completion)"),
        "span": (SPAN, "span-restricted map, Frobenius scale (Block F 2d)"),
        "A": (os.path.join(OUT, VARIANTS["A"]), "A: outlier keys excluded from mean, rotation and scale"),
        "B": (os.path.join(OUT, VARIANTS["B"]), "B: span-restricted mean and rotation, median scale")}
FACTS = "results/m1_facts_v2/facts.parquet"
CACHE = "cache/keys"


def rj(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def new_run(name: str, extra: dict | None = None):
    return start_run(os.path.join(OUT, name), {"step": f"m2x_scale_cpu {name}", "label": LABEL, **(extra or {})}, seed=0, force=True)


def write_md(run, name: str, lines: list[str]) -> None:
    with open(run.path(name), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def pct(x) -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"


def positions(model: str) -> pd.DataFrame:
    """fact_id -> position of the last subject token in the model's unpadded sequence (key index of step 03)."""
    d = os.path.join(CACHE, model)
    return pd.concat([pd.read_parquet(os.path.join(d, f))[["fact_id", "position"]]
                      for f in sorted(os.listdir(d)) if f.endswith(".index.parquet")], ignore_index=True)


def have(root: str, pair: str, name: str = "summary.json") -> bool:
    return os.path.exists(os.path.join(root, pair, name))


# =================================================================================================
# Step 1: position-0 subjects
# =================================================================================================


def cmd_position0() -> None:
    run = new_run("position0")
    pos = {m: positions(m) for m in MODELS}
    per_model = {}
    for m in MODELS:
        t = model_keys(CACHE, m, FACTS).table[["fact_id", "relation", "split", "subject"]]
        t = t.merge(pos[m], on="fact_id", how="left", validate="one_to_one")
        if t["position"].isna().any():
            raise RuntimeError(f"{m}: facts without a position in the key index")
        t["p0"] = t["position"] == 0
        by_split = {s: {"n": int((t.split == s).sum()), "n_position_0": int(t.loc[t.split == s, "p0"].sum())} for s in ("train", "val", "test")}
        by_rel = {r: {"n": int(len(g)), "n_position_0": int(g["p0"].sum()),
                      **{s: int(g.loc[g.split == s, "p0"].sum()) for s in ("train", "val", "test")}}
                  for r, g in t.groupby("relation")}
        per_model[m] = {"n_facts": int(len(t)), "n_position_0": int(t["p0"].sum()), "share": float(t["p0"].mean()),
                        "by_split": by_split, "by_relation": by_rel,
                        "subjects_position_0": sorted(t.loc[t["p0"], "subject"].tolist())}
    p0 = {m: set(pos[m].loc[pos[m]["position"] == 0, "fact_id"]) for m in MODELS}
    per_pair = {}
    for p in milestone2_pair_names():
        d, r = p.split("__to__")
        per_pair[p] = {}
        for name, (root, _) in MAPS.items():
            f = os.path.join(root, p, "test_outcomes.parquet")
            if not os.path.exists(f):
                continue
            o = pd.read_parquet(f)
            s = rj(os.path.join(root, p, "summary.json"))["selected"]
            dm, rm = o["donor_fact_id"].isin(p0[d]).to_numpy(), o["recipient_fact_id"].isin(p0[r]).to_numpy()
            ok = o["success"].to_numpy(dtype=bool)

            def grp(mask) -> dict:
                return {"n": int(mask.sum()), "n_success": int(ok[mask].sum()), "acc": float(ok[mask].mean()) if mask.any() else None}
            per_pair[p][name] = {"selected": [int(s["layer_A"]), int(s["layer_B"])], "all": grp(np.ones(len(o), dtype=bool)),
                                 "donor_position_0": grp(dm), "donor_other": grp(~dm),
                                 "recipient_position_0": grp(rm), "recipient_other": grp(~rm)}
    run.write_json("position0.json", {"label": LABEL, "definition": "position 0 = the last subject token is the first token of "
                   "the model's unpadded sequence (key index of step 03); facts = primary facts the model recalls",
                   "per_model": per_model, "per_pair": per_pair})
    L = [f"# Step 1. Subjects at sequence position 0 — {LABEL}", "",
         "A fact is at position 0 for a model when the last token of its subject is the first token of the sequence (a "
         "one-token subject at the start of the prompt, in a tokenizer that adds no BOS). Facts: primary facts the model recalls.", "",
         "| model | facts | position 0 | share (%) | train | val | test |", "|---|---|---|---|---|---|---|"]
    for m, x in per_model.items():
        b = x["by_split"]
        L.append(f"| {SHORT[m]} | {x['n_facts']} | {x['n_position_0']} | {100 * x['share']:.2f} | "
                 + " | ".join(f"{b[s]['n_position_0']} of {b[s]['n']}" for s in ("train", "val", "test")) + " |")
    L += ["", "By relation (relations with at least one position-0 fact in some model; position-0 facts of the relation's recalled facts, "
          "with train / val / test in brackets):", "", "| relation | " + " | ".join(SHORT[m] for m in MODELS) + " |", "|---|" + "---|" * len(MODELS)]
    rels = sorted({r for x in per_model.values() for r, v in x["by_relation"].items() if v["n_position_0"]})
    for r in rels:
        cells = []
        for m in MODELS:
            v = per_model[m]["by_relation"].get(r)
            cells.append("–" if v is None else f"{v['n_position_0']} of {v['n']} ({v['train']} / {v['val']} / {v['test']})")
        L.append(f"| {r} | " + " | ".join(cells) + " |")
    if not rels:
        L.append("| (none) | " + " | ".join("0" for _ in MODELS) + " |")
    for name, (_, desc) in MAPS.items():
        rows = [(p, x[name]) for p, x in per_pair.items() if name in x]
        if not rows:
            continue
        L += ["", f"## Test transfer at the selected cell by position-0 status: {desc}", "",
              "Successes / test facts (%). Donor side: the donor fact's subject is at position 0 in the donor model (the key is read "
              "there). Recipient side: the recipient prompt's subject is at position 0 in the recipient model (the key is written there).", "",
              "| pair | cell | all | donor at position 0 | donor elsewhere | recipient at position 0 | recipient elsewhere |", "|---|---|---|---|---|---|---|"]
        for p, x in rows:
            c = lambda g: f"{g['n_success']}/{g['n']} ({pct(g['acc'])})" if g["n"] else "0 facts"  # noqa: E731
            L.append(f"| {short(p)} | ({x['selected'][0]}, {x['selected'][1]}) | {c(x['all'])} | {c(x['donor_position_0'])} | {c(x['donor_other'])} | "
                     f"{c(x['recipient_position_0'])} | {c(x['recipient_other'])} |")
    write_md(run, "position0.md", L)
    run.finish({"label": LABEL, "per_model": {m: {k: x[k] for k in ("n_facts", "n_position_0", "share", "by_split")} for m, x in per_model.items()}})
    print("\n".join(L))


# =================================================================================================
# Steps 2-3: per-pair table, criteria, P5, role depths
# =================================================================================================


def pair_record(name: str, root: str, p: str) -> dict:
    """One pair under one map, from saved runs. Controls: the map's own where they were run (primary, A, B); the span
    sweep ran no controls, so its criteria use the saved Milestone 2 controls (marked)."""
    s = rj(os.path.join(root, p, "summary.json"))
    m2s = rj(os.path.join(M2, p, "summary.json"))
    nA, nB = m2s["n_layers_A"], m2s["n_layers_B"]
    sel = s["selected"]
    rec = {"selected": [int(sel["layer_A"]), int(sel["layer_B"])], "depth_A": (sel["layer_A"] + 1) / nA, "depth_B": (sel["layer_B"] + 1) / nB,
           "val_acc": sel["val_acc"], "test": sel["test"]["mean"], "test_lo": sel["test"]["lo"], "test_hi": sel["test"]["hi"],
           "n_test": sel["test"]["n"], "self_swap_reference_test": m2s["self_swap_reference_test"]}
    if name == "primary":
        c = rj(os.path.join(M2, p, "controls.json"))
        rec["controls"] = {"random_map_max": c["random_rotation"]["max_acc"], "shuffled": c["shuffled_procrustes"]["mean"],
                           "recipient_mean": c["recipient_mean"]["mean"], "no_swap": c["no_swap"]["mean"],
                           "best_control_acc": c["best_control_acc"]}
        rec["controls_source"] = "own"
    elif name == "span":
        rec["controls"] = {"best_control_acc": m2s["best_control_acc"]}
        rec["controls_source"] = "saved Milestone 2 controls (the span sweep ran none)"
    else:
        c = s["controls"]
        rec["controls"] = {k: c[k] for k in ("random_map_max", "shuffled", "recipient_mean", "no_swap", "best_control_acc")}
        rec["controls_source"] = "own"
        rec["map_at_selected"] = s["map_at_selected"]
        rec["validation_check"] = s["selected_cell_validation_check"]
        rec["n_cells_reused_from_span_sweep"] = s["n_cells_reused_from_span_sweep"]
        rec["n_cells"] = s["n_cells"]
    rec["criteria"] = replication_criteria(rec["test"], rec["controls"]["best_control_acc"], rec["self_swap_reference_test"])
    if name in ("A", "B") and rec["criteria"] != s["criteria_reg2_form"]:
        raise RuntimeError(f"{p} {name}: recomputed criteria differ from the saved ones")
    if name == "primary" and rec["criteria"] != m2s["replication_reg2"]:
        raise RuntimeError(f"{p}: recomputed primary criteria differ from the saved ones")
    # peak and Δ of the validation surface (Registration 2 definitions), recomputed the same way for every map
    g = pd.read_parquet(os.path.join(root, p, "val_grid.parquet"))
    oc = pd.read_parquet(os.path.join(root, p, "val_outcomes.parquet"))
    pk = peak_centroid(transfer_surface(g), nA, nB)
    dl = p5_delta(oc, nA, nB, n_boot=1000, seed=0)
    rec["peak"] = {"depth_A": pk["depth_A"], "depth_B": pk["depth_B"], "n_cells": pk["n_cells"], "max": pk["max"]}
    rec["delta"] = {k: dl[k] for k in ("delta", "lo", "hi", "donor_peak_depth", "recipient_peak_depth", "n_boot_undefined")}
    if name in ("A", "B", "span") and abs(dl["delta"] - s["delta"]["delta"]) > 1e-12:
        raise RuntimeError(f"{p} {name}: recomputed Δ differs from the saved one")
    return rec


def cmd_tables() -> None:
    run = new_run("tables")
    all_pairs = milestone2_pair_names()
    per_map, meeting, p5, roles, roles_all = {}, {}, {}, {}, {}
    for name, (root, desc) in MAPS.items():
        ps = [p for p in all_pairs if have(root, p)]
        if not ps:
            continue
        per_map[name] = {p: pair_record(name, root, p) for p in ps}
        meet = [p for p in ps if per_map[name][p]["criteria"]["pass"] and per_map[name][p]["n_test"] >= 200]
        meeting[name] = {"n_pairs_run": len(ps), "n_meeting": len(meet), "meeting": meet,
                         "small": [p for p in ps if per_map[name][p]["n_test"] < 200]}
        deltas = [per_map[name][p]["delta"]["delta"] for p in meet]
        p5[name] = p5_decision(deltas) if deltas else None
        pk = lambda sel: {tuple(p.split("__to__")): (per_map[name][p]["peak"]["depth_A"], per_map[name][p]["peak"]["depth_B"]) for p in sel}  # noqa: E731
        roles[name] = role_depths(pk(meet)) if meet else {}
        roles_all[name] = role_depths(pk([p for p in ps if per_map[name][p]["peak"]["max"] > 0]))
        with open(run.path(f"meeting_{name}.json"), "w", encoding="utf-8") as f:
            json.dump(meet, f)
    run.write_json("tables.json", {"label": LABEL, "maps": {k: v[1] for k, v in MAPS.items()}, "per_map": per_map,
                                   "pairs_meeting_criteria": meeting, "p5": p5, "role_depths_pairs_meeting_criteria": roles,
                                   "role_depths_all_pairs_with_transfer": roles_all,
                                   "note": "criteria = Registration 2's per-pair form (test transfer > 0, >= 10x best control, >= 0.5x "
                                           "saved self-swap reference); pairs meeting the criteria also have >= 200 test facts"})
    names = list(per_map)
    L = [f"# Steps 2-3. Scale variants next to the Milestone 2 maps — {LABEL}", ""]
    L += [f"- **{n}**: {MAPS[n][1]}" for n in names]
    L += ["", "## Selected cell and test transfer", "",
          "Cell (ℓA, ℓB) with (donor depth, recipient depth); test transfer % [95% bootstrap CI]; p = meets the per-pair criteria, F = fails.", "",
          "| pair | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for p in all_pairs:
        cells = []
        for n in names:
            r = per_map[n].get(p)
            cells.append("not run" if r is None else f"({r['selected'][0]}, {r['selected'][1]}) ({r['depth_A']:.2f}, {r['depth_B']:.2f}) "
                         f"{pct(r['test'])} [{pct(r['test_lo'])}, {pct(r['test_hi'])}] {'p' if r['criteria']['pass'] else 'F'}")
        L.append(f"| {short(p)} | " + " | ".join(cells) + " |")
    L.append("| **pairs meeting the criteria** | " + " | ".join(f"**{meeting[n]['n_meeting']} of {meeting[n]['n_pairs_run']}**" for n in names) + " |")
    for n in [x for x in names if x in ("A", "B")]:
        L += ["", f"## Controls and criteria under {n} ({MAPS[n][1]})", "",
              "| pair | test (%) | random map, max of 5 | shuffled | recipient mean | no swap | 10× best control | 0.5× self-swap | criteria | scale s (span-restricted s) | training keys excluded | grid cells copied from the span sweep |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for p, r in per_map[n].items():
            c, ms = r["controls"], r["map_at_selected"]
            L.append(f"| {short(p)} | {pct(r['test'])} | {pct(c['random_map_max'])} | {pct(c['shuffled'])} | {pct(c['recipient_mean'])} | {pct(c['no_swap'])} | "
                     f"{pct(10 * c['best_control_acc'])} | {pct(0.5 * r['self_swap_reference_test'])} | {'pass' if r['criteria']['pass'] else 'FAIL'} | "
                     f"{ms['s']:.4g} ({ms['s_span_restricted_frobenius']:.4g}) | {ms.get('n_excluded', '–')} | {r['n_cells_reused_from_span_sweep']} of {r['n_cells']} |")
    L += ["", "## Transfer peaks and Δ (P5 quantities), all pairs", "",
          "Peak = mean (donor depth, recipient depth) over validation cells ≥ 90% of the surface maximum; Δ = donor − recipient peak depth "
          "[95% bootstrap CI over validation facts]. * = pair meets the criteria under that map.", "",
          "| pair | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for p in all_pairs:
        cells = []
        for n in names:
            r = per_map[n].get(p)
            cells.append("not run" if r is None else f"({r['peak']['depth_A']:.2f}, {r['peak']['depth_B']:.2f}) Δ {r['delta']['delta']:+.2f} "
                         f"[{r['delta']['lo']:+.2f}, {r['delta']['hi']:+.2f}]{'*' if p in meeting[n]['meeting'] else ''}")
        L.append(f"| {short(p)} | " + " | ".join(cells) + " |")
    L += ["", "P5 form (median Δ ≥ 0.15 and Δ > 0 in ≥ 75% of pairs), over the pairs meeting the criteria under each map:", "",
          "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names),
          "| pairs | " + " | ".join(str(p5[n]["n_pairs"]) if p5[n] else "0" for n in names) + " |",
          "| median Δ | " + " | ".join(f"{p5[n]['median_delta']:+.3f}" if p5[n] else "–" for n in names) + " |",
          "| share Δ > 0 | " + " | ".join(f"{p5[n]['share_positive']:.2f}" if p5[n] else "–" for n in names) + " |",
          "| both thresholds met | " + " | ".join(("yes" if p5[n]["support"] else "no") if p5[n] else "–" for n in names) + " |"]
    for title, R in (("pairs meeting the criteria under each map", roles), ("all pairs with some validation transfer", roles_all)):
        L += ["", f"## Mean peak depth per model as donor / as recipient ({title})", "",
              "| model | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for m in MODELS:
            cells = []
            for n in names:
                x = R[n].get(m)
                f2 = lambda v: "–" if v is None else f"{v:.2f}"  # noqa: E731
                cells.append("–" if x is None else f"{f2(x['mean_donor_depth'])} (n={x['n_as_donor']}) / {f2(x['mean_recipient_depth'])} (n={x['n_as_recipient']})")
            L.append(f"| {SHORT[m]} | " + " | ".join(cells) + " |")
    write_md(run, "tables.md", L)
    run.finish({"label": LABEL, "pairs_meeting_criteria": meeting, "p5": p5})
    print("\n".join(L))


def cmd_stackcheck() -> None:
    """Per-fact agreement between stacked batches (the sweep's validation grid) and the standard batch of 64, on the
    first 56 cells of falcon→mistral run both ways before the sweeps (results/m2x/scale/stack_check/{stacked,standard})."""
    run = new_run("stack_check/summary")
    base, pair, out = os.path.join(OUT, "stack_check"), "falcon3-7b__to__mistral-7b-v0.3", {}
    key = ["layer_A", "layer_B", "pair_idx"]
    for v, d in VARIANTS.items():
        a = pd.read_parquet(os.path.join(base, "stacked", d, pair, "val_outcomes.parquet")).sort_values(key)
        b = pd.read_parquet(os.path.join(base, "standard", d, pair, "val_outcomes.parquet")).sort_values(key)
        g = pd.read_parquet(os.path.join(base, "stacked", d, pair, "val_grid.parquet"))
        if not (a[key].to_numpy() == b[key].to_numpy()).all():
            raise RuntimeError("the two runs hold different cells or facts")
        run_cells = g.loc[g["source"] == "run", ["layer_A", "layer_B"]]
        m = a.merge(run_cells, on=["layer_A", "layer_B"])
        mb = b.merge(run_cells, on=["layer_A", "layer_B"])
        ca = a.groupby(["layer_A", "layer_B"])["success"].mean()
        cb = b.groupby(["layer_A", "layer_B"])["success"].mean()
        out[v] = {"n_cells": int(len(g)), "n_cells_run": int(len(run_cells)), "n_outcomes_in_run_cells": int(len(m)),
                  "n_differing": int((m["success"].to_numpy() != mb["success"].to_numpy()).sum()),
                  "agreement": float((m["success"].to_numpy() == mb["success"].to_numpy()).mean()),
                  "max_abs_cell_accuracy_difference": float((ca - cb).abs().max())}
    run.finish({"label": LABEL, "pair": pair, "per_variant": out})
    print(json.dumps(out, indent=1))


def cmd_block_f(which: str, variant: str) -> None:
    """Block F's 1c (symmetry) or 1d (templates) on a variant's surfaces, included pairs = pairs meeting the criteria
    under that variant (results/m2x/scale/tables/meeting_<variant>.json)."""
    m2x_cpu.INCLUDED_OVERRIDE = rj(os.path.join(OUT, "tables", f"meeting_{variant}.json"))
    root = MAPS[variant][0]
    if which == "symmetry":
        m2x_cpu.cmd_symmetry(OUT, root, f"symmetry_{variant}", tag=f"variant {variant}: {MAPS[variant][1]}; validation surfaces")
    else:
        m2x_cpu.cmd_templates(OUT, root, f"templates_{variant}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["position0", "tables", "symmetry", "templates", "stackcheck"])
    ap.add_argument("--variant", choices=["A", "B"], default=None)
    a = ap.parse_args()
    if a.command == "position0":
        cmd_position0()
    elif a.command == "tables":
        cmd_tables()
    elif a.command == "stackcheck":
        cmd_stackcheck()
    else:
        if a.variant is None:
            raise SystemExit("--variant is required")
        cmd_block_f(a.command, a.variant)
