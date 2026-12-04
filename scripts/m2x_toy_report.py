#!/usr/bin/env python
"""Block F step 3f (exploratory, after Milestone 2): report.md and surfaces.png for the toy transformers, made only
from the saved run (results/m2x/toy/results.csv and summary.json)."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

LABEL = "exploratory (after Milestone 2)"
DIRS = [("A", "B"), ("B", "A"), ("A", "A"), ("B", "B")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="results/m2x/toy")
    args = ap.parse_args()
    with open(os.path.join(args.run, "summary.json"), encoding="utf-8") as f:
        S = json.load(f)
    df = pd.read_csv(os.path.join(args.run, "results.csv"), keep_default_na=False)
    seeds = sorted(S["per_seed"], key=int)
    n_layers = 8

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(seeds), 4, figsize=(15, 3.6 * len(seeds)), squeeze=False)
    for i, seed in enumerate(seeds):
        ps = S["per_seed"][seed]
        for j, (dn, rn) in enumerate(DIRS):
            ax = axes[i, j]
            g = df[(df.seed == int(seed)) & (df.kind == "transfer_val") & (df.donor == dn) & (df.recipient == rn)]
            M = g.pivot(index="layer_B", columns="layer_A", values="value").to_numpy()
            im = ax.imshow(100 * M, origin="lower", cmap="viridis", aspect="auto")
            fig.colorbar(im, ax=ax, label="validation transfer (%)")
            r = ps["directions"][f"{dn}->{rn}"]
            ax.plot(r["selected"]["layer_A"], r["selected"]["layer_B"], marker="o", ms=11, mfc="none", mec="white", mew=2, ls="none")
            ax.plot(r["peak"]["depth_A"] * n_layers - 1, r["peak"]["depth_B"] * n_layers - 1, marker="+", ms=12, mec="red", mew=2, ls="none")
            comp, read = ps["completion_layer"][dn], ps["reading_finished_layer"][rn]
            ax.axvline(comp - 0.5, color="white", ls="--", lw=1.2)   # read window: at or after the donor's completion layer
            if read is not None:
                ax.axhline(read + 0.5, color="orange", ls="--", lw=1.2)  # write window: at or before the recipient's reading-finished layer
            ax.set_title(f"seed {seed}: {dn}→{rn}  (test {100 * r['selected']['test']:.1f}%, Δ {r['delta']['delta']:+.2f})", fontsize=9)
            ax.set_xlabel(f"read layer (model {dn})")
            ax.set_ylabel(f"write layer (model {rn})")
    fig.suptitle("Toy transformers: validation transfer surfaces. Circle = selected cell, + = peak centroid, white dashed = donor's "
                 "completion layer (read window to its right),\norange dashed = recipient's reading-finished layer (write window below). "
                 f"Chance = 2%. — {LABEL}", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.run, "surfaces.png"), dpi=120)
    plt.close(fig)

    pct = lambda x: f"{100 * x:.1f}"  # noqa: E731
    L = [f"# Toy transformers: read late, write early? — {LABEL}", "",
         "Made by scripts/m2x_toy_report.py from results.csv and summary.json of toy/transformer_toy.py (design in its docstring). "
         "2,000 subjects named by two tokens, 4 relations x 50 answers, prompt [BOS, name1, name2, relation]; 8-layer causal "
         "transformers of width 128 (A) and 96 (B); swap at name2. Chance for a swap or a probe is 2% (1 of 50 answers).", "",
         "## Training, probes and knockout", "",
         "| seed | model | steps | accuracy on all facts | probe accuracy by layer (%) | completion layer | accuracy with relation→name2 attention blocked from layer ℓ upward (%) | reading-finished layer | accuracy with relation→name1 blocked at every layer (%) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for seed in seeds:
        ps = S["per_seed"][seed]
        for m in ("A", "B"):
            L.append(f"| {seed} | {m} | {ps['train'][m]['steps']} | {pct(ps['train'][m]['train_acc'])} | "
                     f"{' '.join(pct(x) for x in ps['probe'][m])} | {ps['completion_layer'][m]} | "
                     f"{' '.join(pct(x) for x in ps['knockout'][m])} | {ps['reading_finished_layer'][m]} | "
                     f"{pct(ps['acc_name1_blocked_all_layers'][m])} |")
    L += ["", "## Swap grids", "",
          "| seed | direction | selected (read, write) | val (%) | test (%) | random rotation, max of 5 (%) | shuffled (%) | recipient mean (%) | peak (read depth, write depth) | Δ [95% CI] | mutual kNN highest cell | mutual kNN peak |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for seed in seeds:
        for dn, rn in DIRS:
            r = S["per_seed"][seed]["directions"][f"{dn}->{rn}"]
            c = r.get("controls")
            L.append(f"| {seed} | {dn}→{rn} | ({r['selected']['layer_A']}, {r['selected']['layer_B']}) | {pct(r['selected']['val'])} | "
                     f"{pct(r['selected']['test'])} | {pct(c['random_rotation_max']) if c else '–'} | {pct(c['shuffled']) if c else '–'} | "
                     f"{pct(c['recipient_mean']) if c else '–'} | ({r['peak']['depth_A']:.2f}, {r['peak']['depth_B']:.2f}) | "
                     f"{r['delta']['delta']:+.2f} [{r['delta']['lo']:+.2f}, {r['delta']['hi']:+.2f}] | "
                     + (f"({r['mknn_argmax']['layer_A']}, {r['mknn_argmax']['layer_B']}) | ({r['mknn_peak']['depth_A']:.2f}, {r['mknn_peak']['depth_B']:.2f}) |"
                        if "mknn_peak" in r else "– | – |"))
    L += ["", "## Checks per seed", "",
          "| seed | direction | Δ > 0 | best write layer ≤ recipient's reading-finished layer | best read layer ≥ donor's completion layer |", "|---|---|---|---|---|"]
    for seed in seeds:
        for k, c in S["per_seed"][seed]["checks"].items():
            yn = lambda b: "–" if b is None else ("yes" if b else "no")  # noqa: E731
            L.append(f"| {seed} | {k.replace('->', '→')} | {yn(c['delta_gt_0'])} | {yn(c['write_at_or_before_reading_finished'])} "
                     f"({c['best_write_layer']} vs {c['reading_finished_layer_recipient']}) | {yn(c['read_at_or_after_completion'])} "
                     f"({c['best_read_layer']} vs {c['completion_layer_donor']}) |")
    tr = [S["per_seed"][s]["directions"][f"{d}->{r}"]["selected"]["test"] for s in seeds for d, r in DIRS[:2]]
    wi = [S["per_seed"][s]["directions"][f"{d}->{r}"]["selected"]["test"] for s in seeds for d, r in DIRS[2:]]
    pr = [max(S["per_seed"][s]["probe"][m]) for s in seeds for m in ("A", "B")]
    n1 = [S["per_seed"][s]["acc_name1_blocked_all_layers"][m] for s in seeds for m in ("A", "B")]
    L += ["", "## How to read these numbers", "",
          f"- Cross-model test transfer at the selected cell ranges {pct(min(tr))}–{pct(max(tr))}% and within-model (identity plus scale) "
          f"{pct(min(wi))}–{pct(max(wi))}%, against a 2% chance rate.",
          f"- The best probe accuracy over layers ranges {pct(min(pr))}–{pct(max(pr))}% (chance 2%): the completion layer is the first layer "
          "within 90% of that maximum, whatever the maximum is.",
          f"- With relation→name1 attention blocked at every layer, accuracy on validation facts is {pct(min(n1))}–{pct(max(n1))}% "
          "(diagnostic outside the Block F list).",
          "", "![surfaces](surfaces.png)"]
    if S.get("STOP"):
        L += ["", f"**STOPPED:** {S['STOP']}"]
    with open(os.path.join(args.run, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
