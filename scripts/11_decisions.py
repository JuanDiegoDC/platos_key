#!/usr/bin/env python
"""Step 11: Registration 2 decisions over a set of directed pairs.

Per pair: the per-pair replication criteria (from step 04). Then the included pairs (criteria met and at least 200
test facts), Gate 1b (only when exactly 12 pairs are given; otherwise reported as not evaluated), and P1–P5 against
their thresholds on the included pairs (steps 06–10 outputs). Secondary/descriptive variants are reported next to
the primary ones and never enter a decision. Writes decisions.json and decisions.md to --out.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.decisions import median_pair_diff_ci, p1_decision, p2_decision, p3_decision, p4_decision  # noqa: E402
from pkt.evaluate import gate1b_outcome, included_pairs, milestone2_pair_names, replication_criteria  # noqa: E402
from pkt.run import load_yaml, start_run  # noqa: E402
from pkt.surfaces import p5_decision, role_depths  # noqa: E402


def rj(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="step-04 config of the sweeps")
    ap.add_argument("--pairs", nargs="+", required=True, help="donor__to__recipient names")
    ap.add_argument("--analysis-root", required=True, help="holds p1/ p2/ p3/ p4/ p5/ subdirectories")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", choices=("confirmatory", "exploratory"), default=None,
                    help="override the config's label (Milestone 2: exploratory if Gate 1b failed)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    if args.label is not None:
        cfg["label"] = args.label
    label = cfg.get("label", "confirmatory")
    run = start_run(args.out, {**cfg, "step": "11_decisions", "pairs": args.pairs}, seed=int(cfg["seed"]), force=args.force)
    S = {p: rj(os.path.join(cfg["out_root"], p, "summary.json")) for p in args.pairs}

    per_pair = {}
    for p, s in S.items():
        per_pair[p] = {"test_facts": s["shared_facts"]["test"], "transfer": s["selected"]["test"]["mean"],
                       "best_control": s["best_control_acc"], "self_swap": s["self_swap_reference_test"],
                       "selected": [s["selected"]["layer_A"], s["selected"]["layer_B"]],
                       "selected_depth": [s["selected"]["depth_A"], s["selected"]["depth_B"]],
                       **replication_criteria(s["selected"]["test"]["mean"], s["best_control_acc"], s["self_swap_reference_test"])}
    inc = included_pairs(S)
    if label == "confirmatory" and set(args.pairs) != set(milestone2_pair_names()):
        raise SystemExit("label 'confirmatory' is reserved for the 12 Milestone 2 directed pairs (Registration 2)")
    gate = gate1b_outcome(S) if len(S) == 12 else {"evaluated": False, "reason": f"{len(S)} pairs given; Gate 1b needs the 12 Milestone 2 pairs"}
    out = {"label": label, "per_pair": per_pair, "included": inc, "gate1b": gate}
    I = inc["included"]
    if not I:
        run.finish(out)
        print("no included pairs")
        return
    A = args.analysis_root
    P1 = {p: rj(os.path.join(A, "p1", p, "summary.json"))["per_measure_version"] for p in I}
    P2 = {p: rj(os.path.join(A, "p2", p, "summary.json")) for p in I}
    P3 = {p: rj(os.path.join(A, "p3", p, "summary.json")) for p in I}
    P4 = {p: rj(os.path.join(A, "p4", p, "summary.json")) for p in I}
    P5 = {p: rj(os.path.join(A, "p5", p, "summary.json")) for p in I}

    def p1_for(measure: str, version: str) -> dict:
        g = lambda v, f: [P1[p][f"{measure}/{v}"][f] for p in I]  # noqa: E731
        d = p1_decision(g("raw", "distance_to_transfer_peak"), g(version, "distance_to_transfer_peak"),
                        g("raw", "spearman_with_transfer"), g(version, "spearman_with_transfer"))
        d["per_pair"] = {p: {"dist_raw": P1[p][f"{measure}/raw"]["distance_to_transfer_peak"],
                             "dist_alt": P1[p][f"{measure}/{version}"]["distance_to_transfer_peak"],
                             "rho_raw": P1[p][f"{measure}/raw"]["spearman_with_transfer"],
                             "rho_alt": P1[p][f"{measure}/{version}"]["spearman_with_transfer"]} for p in I}
        return d

    out["P1"] = {"primary_mknn_zscore": p1_for("mknn", "zscore"),
                 "secondary": {f"{m}/{v}": p1_for(m, v) for m in ("mknn", "cka") for v in ("zscore", "pcrm1", "pcrm2", "pcrm4", "pcrm8")
                               if (m, v) != ("mknn", "zscore")}}
    out["P2"] = p2_decision([P2[p]["spearman_rpa_transfer"] for p in I], [P1[p]["mknn/raw"]["spearman_with_transfer"] for p in I],
                            [P2[p]["abs_diff_test_rpa_vs_val_selected"] for p in I])
    out["P2"]["per_pair"] = {p: {"rho_rpa": P2[p]["spearman_rpa_transfer"], "rho_mknn_raw": P1[p]["mknn/raw"]["spearman_with_transfer"],
                                 "rpa_cell": [P2[p]["rpa_selected"]["layer_A"], P2[p]["rpa_selected"]["layer_B"]],
                                 "test_at_rpa_cell": P2[p]["rpa_selected"]["test"]["mean"],
                                 "test_at_val_cell": P2[p]["val_selected"]["test_mean"]} for p in I}
    pairs32 = []
    for p in I:
        o = pd.read_parquet(os.path.join(A, "p3", p, "p3_outcomes.parquet"))
        o = o[o["k"] == 32]
        a = o[o.basis == "probe"].sort_values("pair_idx")["success"].to_numpy()
        b = o[o.basis == "pca"].sort_values("pair_idx")["success"].to_numpy()
        pairs32.append((a, b))
    ci32 = median_pair_diff_ci(pairs32, n_boot=int(cfg["n_boot"]), seed=int(cfg["seed"]))
    out["P3"] = p3_decision([{int(k): v for k, v in P3[p]["probe_minus_pca"].items()} for p in I], (ci32["lo"], ci32["hi"]))
    out["P3"]["median_pair_diff_k32"] = ci32
    out["P3"]["per_pair"] = {p: P3[p]["probe_minus_pca"] for p in I}
    out["P4"] = p4_decision([P4[p]["ridge_minus_rotation"] for p in I], [P4[p]["spectral_mismatch"] for p in I])
    out["P4"]["per_pair"] = {p: {"ridge": P4[p]["ridge_test"]["mean"], "rotation": P4[p]["rotation_test"],
                                 "mismatch": P4[p]["spectral_mismatch"]} for p in I}
    out["P5"] = p5_decision([P5[p]["p5"]["delta"] for p in I])
    out["P5"]["per_pair"] = {p: {k: P5[p]["p5"][k] for k in ("delta", "lo", "hi", "donor_peak_depth", "recipient_peak_depth")}
                             | {"grid_A_max_depth": P5[p]["grid_A_max_depth"], "grid_B_max_depth": P5[p]["grid_B_max_depth"]} for p in I}
    out["P5"]["role_depths_descriptive"] = role_depths({tuple(p.split("__to__")): (P5[p]["p5"]["donor_peak_depth"], P5[p]["p5"]["recipient_peak_depth"]) for p in I})
    out["gate2_P1_to_P3_any_supported"] = bool(out["P1"]["primary_mknn_zscore"]["support"] or out["P2"]["support"] or out["P3"]["support"])
    run.write_json("decisions.json", out)

    # ---- markdown ---------------------------------------------------------------------------------------
    f = lambda x: "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"  # noqa: E731
    L = [f"# Registration 2 decisions ({label.upper()})", ""]
    m2 = set(args.pairs) == set(milestone2_pair_names())
    if label != "confirmatory" and m2:
        L += ["**Exploratory: Gate 1b failed on the 12 Milestone 2 pairs, so under Registration 2 P1–P5 are run and "
              "reported as exploratory. Thresholds are shown for reference.**", ""]
    elif label != "confirmatory":
        L += ["**Exploratory under Registrations 1 and 2: these are not the 12 confirmatory Milestone 2 pairs. "
              "Thresholds are applied only to rehearse the analysis.**", ""]
    L += ["## Per pair (Registration 2 criteria)", "", "| pair | test facts | transfer | best control | self-swap | selected (depth) | criteria | included |",
          "|---|---|---|---|---|---|---|---|"]
    for p, r in per_pair.items():
        L.append(f"| {p} | {r['test_facts']} | {f(r['transfer'])} | {f(r['best_control'])} | {f(r['self_swap'])} | "
                 f"{r['selected'][0]}, {r['selected'][1]} ({r['selected_depth'][0]:.2f}, {r['selected_depth'][1]:.2f}) | "
                 f"{'pass' if r['pass'] else 'fail'} | {'yes' if p in I else 'no: ' + ', '.join(inc['excluded'][p])} |")
    L += ["", f"Gate 1b: {gate if not gate.get('evaluated', True) else ('pass' if gate['pass'] else 'fail') + ' (' + str(gate['n_pass']) + '/12)'}", ""]
    p1 = out["P1"]["primary_mknn_zscore"]
    L += ["## P1 (mutual kNN, raw vs z-scored)", "", "| pair | dist raw | dist z | ρ raw | ρ z |", "|---|---|---|---|---|"]
    L += [f"| {p} | {f(v['dist_raw'])} | {f(v['dist_alt'])} | {f(v['rho_raw'])} | {f(v['rho_alt'])} |" for p, v in p1["per_pair"].items()]
    L += ["", f"Median distance shrink {f(p1['a_distance_shrink'])} (need ≥ 0.10), median ρ rise {f(p1['b_rho_rise'])} (need ≥ 0.20): "
          f"**{'supported' if p1['support'] else 'not supported'}**.", ""]
    p2 = out["P2"]
    L += ["## P2 (RPA)", "", "| pair | ρ RPA | ρ mkNN raw | RPA cell | test at RPA cell | test at val cell |", "|---|---|---|---|---|---|"]
    L += [f"| {p} | {f(v['rho_rpa'])} | {f(v['rho_mknn_raw'])} | {v['rpa_cell']} | {f(v['test_at_rpa_cell'])} | {f(v['test_at_val_cell'])} |" for p, v in p2["per_pair"].items()]
    L += ["", f"(a) median ρ {f(p2['median_rho_rpa'])} (≥ 0.70: {p2['a_median_rho_ge_0.70']}); (b) share with gap ≥ 0.30 "
          f"{f(p2['b_share_rho_gap_ge_0.30'])}; (c) share within 5 points {f(p2['c_share_within_5_points'])}: "
          f"**{'supported' if p2['support'] else 'not supported'}**.", ""]
    p3 = out["P3"]
    L += ["## P3 (probe − PCA restricted transfer, test)", "", "| pair | " + " | ".join(f"k={k}" for k in (8, 16, 32, 64, 128, 256)) + " |",
          "|---|" + "---|" * 6]
    L += [f"| {p} | " + " | ".join(f"{v[str(k)] if str(k) in v else v[k]:+.3f}" for k in (8, 16, 32, 64, 128, 256)) + " |" for p, v in p3["per_pair"].items()]
    L += ["", f"Share of pairs ≥ 5 points at every k ≤ 64: {f(p3['share_pairs_ge_5_all_k_le_64'])}; median-pair difference at "
          f"k = 32: {f(p3['median_pair_diff_k32']['median'])} [{f(p3['median_pair_diff_k32']['lo'])}, {f(p3['median_pair_diff_k32']['hi'])}]: "
          f"**{'supported' if p3['support'] else 'not supported'}**.", ""]
    p4 = out["P4"]
    L += ["## P4 (ridge − rotation vs spectral mismatch)", "", "| pair | ridge | rotation | mismatch |", "|---|---|---|---|"]
    L += [f"| {p} | {f(v['ridge'])} | {f(v['rotation'])} | {f(v['mismatch'])} |" for p, v in p4["per_pair"].items()]
    L += ["", f"Spearman ρ = {f(p4['rho'])} over {p4['n_pairs']} pairs (need ≥ 0.5; low power): **{'supported' if p4['support'] else 'not supported'}**.", ""]
    p5 = out["P5"]
    L += ["## P5 (donor peak depth − recipient peak depth)", "", "| pair | Δ [95% CI] | donor peak | recipient peak | grid max depth A, B |", "|---|---|---|---|---|"]
    L += [f"| {p} | {v['delta']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] | {f(v['donor_peak_depth'])} | {f(v['recipient_peak_depth'])} | "
          f"{v['grid_A_max_depth']:.2f}, {v['grid_B_max_depth']:.2f} |" for p, v in p5["per_pair"].items()]
    L += ["", f"Median Δ {f(p5['median_delta'])} (≥ 0.15), share Δ > 0 {f(p5['share_positive'])} (≥ 0.75): "
          f"**{'supported' if p5['support'] else 'not supported'}**.", "",
          f"Gate 2 (any of P1–P3 supported): {out['gate2_P1_to_P3_any_supported']}.", ""]
    with open(run.path("decisions.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    run.finish({"label": label, "n_pairs": len(S), "n_included": len(I), "P1": p1["support"], "P2": p2["support"],
                "P3": p3["support"], "P4": p4["support"], "P5": p5["support"]})
    print("\n".join(L))


if __name__ == "__main__":
    main()
