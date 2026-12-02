#!/usr/bin/env python
"""Step 5: Milestone 1 replication report, from saved step-04 results only (CPU, seconds).

Reads results/m1_sweep/<donor>__to__<recipient>/ (summary.json, selected.json, self_swap.json, controls.json,
exploratory.json, noise_floor.json, val_grid.parquet, meta.json) and writes results/m1_report/:
  table.json / table.md   one row per directed pair (layers, depths, transfer CI, self-swap, controls,
                          chance rate, noise floor, span-restricted comparison, Gate 1 flags, wall time)
  gate1.json              pre-registered Gate 1 over all pairs, and with pairs under 200 test facts excluded
  heatmap_<pair>.png      validation transfer over the (ℓA, ℓB) grid, selected cell marked
  self_swap_<pair>.png    validation self-swap by recipient layer next to the best transfer per ℓB
No number is computed here that is not in the saved files, except ratios and counts derived from them.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
import matplotlib.ticker  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.evaluate import gate1_outcome  # noqa: E402
from pkt.run import load_yaml, start_run  # noqa: E402

PAIR_ORDER = [
    ("qwen2.5-1.5b", "granite-3.1-2b"), ("granite-3.1-2b", "qwen2.5-1.5b"),
    ("qwen2.5-1.5b", "llama-3.2-3b"), ("llama-3.2-3b", "qwen2.5-1.5b"),
    ("granite-3.1-2b", "llama-3.2-3b"), ("llama-3.2-3b", "granite-3.1-2b"),
]


def _load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _row(pair_dir: str) -> dict:
    """Flatten one pair's saved files into a report row (values copied, not recomputed)."""
    s = _load(os.path.join(pair_dir, "summary.json"))
    sel = _load(os.path.join(pair_dir, "selected.json"))
    ss = _load(os.path.join(pair_dir, "self_swap.json"))
    c = _load(os.path.join(pair_dir, "controls.json"))
    ex = _load(os.path.join(pair_dir, "exploratory.json"))["span_restricted_procrustes"]
    nf_path = os.path.join(pair_dir, "noise_floor.json")
    if not os.path.isfile(nf_path):
        raise FileNotFoundError(f"{nf_path} missing: step 04 must run with --noise-batch-size")
    nf = _load(nf_path)
    meta = _load(os.path.join(pair_dir, "meta.json"))
    return {
        "pair": f"{s['donor']}->{s['recipient']}",
        "donor": s["donor"], "recipient": s["recipient"],
        "shared_train": s["shared_facts"]["train"], "shared_val": s["shared_facts"]["val"],
        "shared_test": s["shared_facts"]["test"], "n_test_pairs": s["n_test_pairs"],
        "layer_A": sel["layer_A"], "depth_A": sel["depth_A"], "layer_B": sel["layer_B"], "depth_B": sel["depth_B"],
        "val_acc": sel["val_acc"],
        "transfer": sel["test"]["mean"], "transfer_lo": sel["test"]["lo"], "transfer_hi": sel["test"]["hi"],
        "self_swap_best_layer_B": ss["best_layer_B"],
        "self_swap": ss["test_at_best_layer"]["mean"],
        "self_swap_lo": ss["test_at_best_layer"]["lo"], "self_swap_hi": ss["test_at_best_layer"]["hi"],
        "self_swap_at_selected_B": ss["test_at_selected_layer"]["mean"],
        "self_swap_val_max": max(ss["val_by_layer_B"].values()),
        "ctrl_random_mean": c["random_rotation"]["mean_acc"], "ctrl_random_max": c["random_rotation"]["max_acc"],
        "ctrl_shuffled": c["shuffled_procrustes"]["mean"], "ctrl_recipient_mean": c["recipient_mean"]["mean"],
        "ctrl_no_swap": c["no_swap"]["mean"], "best_control": c["best_control_acc"],
        "chance_same_relation": c["same_relation_chance_rate"]["rate"],
        "noise_flip_share": nf["flip_share"], "noise_n_flipped": nf["n_flipped"], "noise_n": nf["n"],
        "noise_batch_sizes": [nf["batch_size_main"], nf["batch_size_alt"]],
        "span_rank": ex["rank"], "span_full_dim": ex["full_dim"], "span_transfer": ex["test"]["mean"],
        "span_lo": ex["test"]["lo"], "span_hi": ex["test"]["hi"],
        "span_agreement_per_fact": ex["agreement_with_primary_per_fact"],
        "gate_10x_control": s["gate1"]["transfer_ge_10x_best_control"],
        "gate_half_self_swap": s["gate1"]["transfer_ge_half_self_swap"],
        "gate_depth": s["gate1"]["layers_in_depth_range"], "gate_pass": s["gate1"]["pass"],
        "flags": s["flags"], "sweep_seconds": s["sweep_seconds"], "run_seconds": meta.get("elapsed_seconds"),
        "git_commit": meta["git"]["commit"], "git_dirty": meta["git"]["dirty"], "run_id": pair_dir,
    }


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def _markdown(rows: list[dict], gate: dict) -> str:
    yn = lambda b: "yes" if b else "no"  # noqa: E731
    out = ["# Milestone 1 replication table", "",
           "Accuracies in %, test set, at the validation-selected layer pair; CIs are 95% percentile bootstrap over "
           "test facts. Self-swap = recipient's own key, test, at the recipient layer best on validation. "
           "Chance = same-relation chance rate (descriptive, not in Gate 1). Depth = (ℓ+1)/n_layers.", "",
           "| pair | shared test | ℓA (depth) | ℓB (depth) | transfer [CI] | self-swap [CI] | random max | shuffled | "
           "recipient mean | no swap | chance | noise flips | span-restricted [CI] (rank) | ≥10× ctrl | ≥½ self | depth | Gate 1 |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(
            f"| {r['pair']} | {r['shared_test']} | {r['layer_A']} ({r['depth_A']:.2f}) | {r['layer_B']} ({r['depth_B']:.2f}) | "
            f"{_pct(r['transfer'])} [{_pct(r['transfer_lo'])}, {_pct(r['transfer_hi'])}] | "
            f"{_pct(r['self_swap'])} [{_pct(r['self_swap_lo'])}, {_pct(r['self_swap_hi'])}] | "
            f"{_pct(r['ctrl_random_max'])} | {_pct(r['ctrl_shuffled'])} | {_pct(r['ctrl_recipient_mean'])} | "
            f"{_pct(r['ctrl_no_swap'])} | {_pct(r['chance_same_relation'])} | "
            f"{r['noise_n_flipped']}/{r['noise_n']} ({_pct(r['noise_flip_share'])}) | "
            f"{_pct(r['span_transfer'])} [{_pct(r['span_lo'])}, {_pct(r['span_hi'])}] ({r['span_rank']}/{r['span_full_dim']}) | "
            f"{yn(r['gate_10x_control'])} | {yn(r['gate_half_self_swap'])} | {yn(r['gate_depth'])} | "
            f"**{'pass' if r['gate_pass'] else 'fail'}** |")
    a, e = gate["all_pairs"], gate["excluding_small"]
    out += ["", "## Gate 1 (pre-registered: at least 2 of the 6 directed pairs pass)", "",
            f"- All six pairs: {a['n_pass']}/{a['n_pairs']} pass ({', '.join(a['passing']) or 'none'}) → "
            f"**Gate 1 {'passed' if a['pass'] else 'failed'}**.",
            f"- Excluding pairs under {gate['min_test']} shared test facts ({', '.join(e['excluded']) or 'none'}): "
            f"{e['n_pass']}/{e['n_pairs']} pass → {'passed' if e['pass'] else 'failed'}; the outcome "
            f"{'changes' if gate['changes_when_small_excluded'] else 'does not change'}.", "",
            "## Wall time per pair (step 04, GPU)", "", "| pair | sweep s | run s |", "|---|---|---|"]
    out += [f"| {r['pair']} | {r['sweep_seconds']} | {r['run_seconds']} |" for r in rows]
    return "\n".join(out) + "\n"


def _figures(pair_dir: str, row: dict, out_dir: str) -> None:
    grid = pd.read_parquet(os.path.join(pair_dir, "val_grid.parquet"))
    mat = grid.pivot(index="layer_B", columns="layer_A", values="acc").sort_index()
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(100 * mat.to_numpy(), origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(mat.columns)), mat.columns, fontsize=7)
    ax.set_yticks(range(len(mat.index)), mat.index, fontsize=7)
    ax.scatter([list(mat.columns).index(row["layer_A"])], [list(mat.index).index(row["layer_B"])],
               marker="x", color="red", s=60, label="selected")
    ax.set_xlabel(f"donor layer ℓA ({row['donor']})")
    ax.set_ylabel(f"recipient layer ℓB ({row['recipient']})")
    ax.set_title(f"Validation transfer (%), {row['pair']}")
    ax.legend(loc="upper right", fontsize=7)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"heatmap_{row['donor']}__to__{row['recipient']}.png"), dpi=120)
    plt.close(fig)

    ss = _load(os.path.join(pair_dir, "self_swap.json"))["val_by_layer_B"]
    lb = sorted(int(k) for k in ss)
    best = grid.groupby("layer_B")["acc"].max()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(lb, [100 * ss[str(l)] for l in lb], marker="o", label="self-swap (validation)")
    ax.plot(best.index, 100 * best.to_numpy(), marker="s", label="transfer, best ℓA (validation)")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel(f"recipient layer ℓB ({row['recipient']})")
    ax.set_ylabel("accuracy (%)")
    ax.set_title(row["pair"])
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"self_swap_{row['donor']}__to__{row['recipient']}.png"), dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m1_sweep.yaml")
    ap.add_argument("--out", default="results/m1_report")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    pair_dirs = [os.path.join(cfg["out_root"], f"{d}__to__{r}") for d, r in PAIR_ORDER]
    missing = [p for p in pair_dirs if not os.path.isfile(os.path.join(p, "summary.json"))]
    if missing:
        raise FileNotFoundError(f"step-04 runs missing: {missing}")
    run = start_run(args.out, {"sweep_root": cfg["out_root"], "pairs": [list(p) for p in PAIR_ORDER]}, seed=0, force=args.force)
    rows = [_row(p) for p in pair_dirs]
    gate = gate1_outcome({r["pair"]: _load(os.path.join(p, "summary.json")) for r, p in zip(rows, pair_dirs)},
                         min_pairs=2, min_test=200)
    for r, p in zip(rows, pair_dirs):
        _figures(p, r, run.out_dir)
    run.write_json("table.json", rows)
    run.write_json("gate1.json", gate)
    with open(run.path("table.md"), "w", encoding="utf-8") as f:
        f.write(_markdown(rows, gate))
    run.finish({"gate1": gate, "n_pairs": len(rows)})
    print(_markdown(rows, gate))


if __name__ == "__main__":
    main()
