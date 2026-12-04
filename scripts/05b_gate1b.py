#!/usr/bin/env python
"""Step 5b: evaluate Gate 1b (Registration 2) once, on the complete set of 12 Milestone 2 sweeps.

Reads results/<out_root>/<pair>/summary.json for the 12 directed pairs, applies the per-pair replication criteria
(test transfer > 0, >= 10x best control, >= 0.5x self-swap reference), Gate 1b (at least 6 of 12) and the
included-pairs rule (criteria met and at least 200 test facts). Writes gate1b.json and gate1b.md to --out. There
is no --force: the gate is evaluated once, and the run directory is refused if it already exists. Steps 06-11 read
the label (confirmatory if the gate passed, exploratory if it failed) and the included pairs from gate1b.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.evaluate import gate1b_outcome, included_pairs, milestone2_pair_names  # noqa: E402
from pkt.run import load_yaml, start_run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m2_sweep.yaml")
    ap.add_argument("--out", default="results/m2_gate1b")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    names = milestone2_pair_names()
    S, commits = {}, {}
    for p in names:  # a missing summary raises: the gate is not evaluated on an incomplete sweep
        with open(os.path.join(cfg["out_root"], p, "summary.json"), encoding="utf-8") as f:
            S[p] = json.load(f)
        with open(os.path.join(cfg["out_root"], p, "meta.json"), encoding="utf-8") as f:
            commits[p] = json.load(f)["git"]
    run = start_run(args.out, {**cfg, "step": "05b_gate1b", "pairs": names}, seed=int(cfg["seed"]), force=False)
    gate = gate1b_outcome(S)
    inc = included_pairs(S)
    label = "confirmatory" if gate["pass"] else "exploratory"
    out = {"gate1b": gate, "included": inc, "label_for_P1_to_P5": label, "sweep_commits": commits}
    run.write_json("gate1b.json", out)
    L = ["# Gate 1b (Registration 2), evaluated once on the 12 Milestone 2 directed pairs", "",
         "| pair | test facts | transfer | best control | self-swap | > 0 | ≥ 10× control | ≥ 0.5× self-swap | criteria | included |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    yn = lambda b: "yes" if b else "no"  # noqa: E731
    for p in names:
        s, c = S[p], gate["per_pair"][p]
        L.append(f"| {p} | {s['shared_facts']['test']} | {s['selected']['test']['mean']:.3f} | {s['best_control_acc']:.3f} | "
                 f"{s['self_swap_reference_test']:.3f} | {yn(c['transfer_gt_0'])} | {yn(c['transfer_ge_10x_best_control'])} | "
                 f"{yn(c['transfer_ge_half_self_swap'])} | {'pass' if c['pass'] else 'fail'} | "
                 f"{'yes' if p in inc['included'] else 'no: ' + ', '.join(inc['excluded'][p])} |")
    L += ["", f"Gate 1b: **{'pass' if gate['pass'] else 'fail'}** ({gate['n_pass']} of 12 pairs meet the per-pair criteria; "
          f"at least 6 needed).", "", f"Included pairs for P1–P5: {len(inc['included'])}. P1–P5 are labelled **{label}**.", ""]
    with open(run.path("gate1b.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    run.finish({"gate1b_pass": gate["pass"], "n_pass": gate["n_pass"], "n_included": len(inc["included"]), "label": label})
    print("\n".join(L))


if __name__ == "__main__":
    main()
