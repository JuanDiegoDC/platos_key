#!/usr/bin/env python
"""Block G (exploratory, after Milestone 2), step 3: the Block F 2a selection test under the scale variants.

For each variant (A, B) and each directed pair: test transfer, with that variant's map, at the cells chosen by the
rank-1 depth template fitted on the variant's validation surfaces of other pairs (donor's model held out; recipient's
model held out; results/m2x/scale/templates_<variant>/selected_cells.json), next to the validation-selected cell,
which is re-run as a check against the sweep's saved test outcomes. Facts, splits, pairing, prompts and decoding are
step 04's (batch 64). Maps are fitted with the reference functions of pkt.scale.

Outputs in --out: cells.parquet, outcomes.parquet, summary.json, config.yaml, meta.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt import scale  # noqa: E402
from pkt.evaluate import depth_fraction, load_pair, milestone2_pair_names, run_swap  # noqa: E402
from pkt.models import load_model_and_tokenizer  # noqa: E402
from pkt.pipeline import pair_splits, pairings  # noqa: E402
from pkt.run import load_yaml, resolve_model, start_run  # noqa: E402
from pkt.stats import bootstrap_ci  # noqa: E402

LABEL = "exploratory (after Milestone 2)"
TEMPLATE_CELLS = {"template_ii_lomo_donor_out": "rank-1 template, donor's model held out",
                  "template_ii_lomo_recipient_out": "rank-1 template, recipient's model held out"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m2_sweep.yaml")
    ap.add_argument("--root", default="results/m2x/scale")
    ap.add_argument("--out", default="results/m2x/scale/selection")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    seed, bs, mnt, n_boot = int(cfg["seed"]), int(cfg["batch_size"]), int(cfg["max_new_tokens"]), int(cfg["n_boot"])
    all_pairs = milestone2_pair_names()
    run = start_run(args.out, {**cfg, "step": "m2x_scale_cells", "label": LABEL, "root": args.root,
                               "outlier_factor": scale.OUTLIER_FACTOR}, seed=seed, force=args.force)
    cells_of = {v: json.load(open(os.path.join(args.root, f"templates_{v}", "selected_cells.json"))) for v in scale.VARIANTS}
    meeting = {v: json.load(open(os.path.join(args.root, "tables", f"meeting_{v}.json"))) for v in scale.VARIANTS}
    fit = {"A": scale.fit_outlier_excluded, "B": scale.fit_scale_only}
    t0 = time.time()
    rows, frames, checks = [], [], {}
    for recipient in sorted({p.split("__to__")[1] for p in all_pairs}):
        entry = resolve_model("configs/models.yaml", recipient)
        model, tok = load_model_and_tokenizer(entry["hf_id"], device="cuda", dtype=torch.bfloat16,
                                              attn_implementation=entry.get("attn_implementation"))
        run.record_runtime(model, tok, batch_size=bs)
        for name in [p for p in all_pairs if p.endswith("__to__" + recipient)]:
            donor = name.split("__to__")[0]
            pair = load_pair(cfg["cache_root"], donor, recipient, os.path.join(cfg["facts_run"], "facts.parquet"))
            train, val, test = pair_splits(pair, int(cfg["train_cap"]), seed)
            _, test_pairs = pairings(val, test, seed)
            test_d = [d for d, _ in test_pairs]
            for v, vdir in scale.VARIANTS.items():
                sdir = os.path.join(args.root, vdir, name)
                s = json.load(open(os.path.join(sdir, "summary.json")))
                saved = pd.read_parquet(os.path.join(sdir, "test_outcomes.parquet"))["success"].to_numpy(dtype=bool)
                cells = {"val_selected": (int(s["selected"]["layer_A"]), int(s["selected"]["layer_B"])),
                         **{k: tuple(int(x) for x in cells_of[v][name][k]) for k in TEMPLATE_CELLS}}
                done: dict[tuple[int, int], np.ndarray] = {}
                for label, (lA, lB) in cells.items():
                    if (lA, lB) not in done:
                        m, _ = fit[v](pair.keys("A", train, lA), pair.keys("B", train, lB), device="cuda")
                        r = run_swap(model, tok, test, test_pairs, m.apply(pair.keys("A", test, lA)[test_d]), layer_B=lB,
                                     batch_size=bs, max_new_tokens=mnt)
                        done[(lA, lB)] = r["successes"]
                        frames.append(pd.DataFrame({"pair": name, "variant": v, "layer_A": lA, "layer_B": lB,
                                                    "donor_fact_id": r["donor_fact_id"], "success": r["successes"]}))
                    ci = bootstrap_ci(done[(lA, lB)], n_boot=n_boot, seed=seed)
                    rows.append({"pair": name, "variant": v, "cell": label, "layer_A": lA, "layer_B": lB,
                                 "depth_A": depth_fraction(lA, pair.n_layers_A), "depth_B": depth_fraction(lB, pair.n_layers_B),
                                 "acc": ci["mean"], "lo": ci["lo"], "hi": ci["hi"], "n": ci["n"],
                                 "meets_criteria": name in meeting[v]})
                agree = float((done[cells["val_selected"]] == saved).mean())
                checks[f"{name}|{v}"] = agree
                print(f"{name} {v}: " + "  ".join(f"{k} {cells[k]} {done[cells[k]].mean():.3f}" for k in cells)
                      + f"  (agreement of the re-run validation-selected cell with the sweep: {agree:.3f})", flush=True)
        del model
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_parquet(run.path("cells.parquet"), index=False)
    pd.concat(frames, ignore_index=True).to_parquet(run.path("outcomes.parquet"), index=False)
    summary = {"label": LABEL, "cells": TEMPLATE_CELLS, "per_variant": {}, "val_selected_rerun_agreement_with_sweep": checks,
               "seconds": round(time.time() - t0, 1)}
    for v in scale.VARIANTS:
        d = df[(df.variant == v) & df.meets_criteria].pivot(index="pair", columns="cell", values="acc")
        summary["per_variant"][v] = {
            "n_pairs_meeting_criteria": int(len(d)),
            "median_test": {c: float(d[c].median()) for c in d.columns},
            "n_within_5_points_of_val_selected": {c: int(((d["val_selected"] - d[c]).abs() <= 0.05 + 1e-12).sum()) for c in TEMPLATE_CELLS},
            "median_loss_points": {c: float(100 * (d["val_selected"] - d[c]).median()) for c in TEMPLATE_CELLS}}
    run.finish(summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
