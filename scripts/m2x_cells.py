#!/usr/bin/env python
"""Block F (exploratory, after Milestone 2), steps 0e and 2a: test transfer at given grid cells of Milestone 2
pairs, with the primary map (span path, completion seed 0, fitted on this machine) and the span-restricted map.

The validation-selected cell of each pair is always evaluated; --cells-json adds more cells per pair:
{"<pair>": {"<label>": [layer_A, layer_B], ...}}. Facts, splits, pairing, prompts and decoding are those of
step 04 (configs/m2_sweep.yaml). With --controls the five random-rotation controls are re-run at the
validation-selected cell (stop rule: any seed reaching 3% ends the run with exit code 3).

Outputs in --out: cells.parquet (one row per pair, cell label and map), outcomes.parquet (per test fact),
summary.json (with the saved Milestone 2 values next to this machine's), config.yaml, meta.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.evaluate import depth_fraction, load_pair, run_swap  # noqa: E402
from pkt.maps import SpanFactor, fit_procrustes_factored, fit_procrustes_span_restricted_factored, random_rotation_map  # noqa: E402
from pkt.models import load_model_and_tokenizer  # noqa: E402
from pkt.pipeline import load_sweep, pair_splits, pairings  # noqa: E402
from pkt.run import load_yaml, resolve_model, start_run  # noqa: E402
from pkt.stats import bootstrap_ci  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m2_sweep.yaml")
    ap.add_argument("--pairs", nargs="+", required=True, help="<donor>__to__<recipient> ...")
    ap.add_argument("--cells-json", default=None)
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    seed, bs, mnt, n_boot = int(cfg["seed"]), int(cfg["batch_size"]), int(cfg["max_new_tokens"]), int(cfg["n_boot"])
    cs = int(cfg["completion_seed"])
    extra = json.load(open(args.cells_json)) if args.cells_json else {}
    run = start_run(args.out, {**cfg, "step": "m2x_cells", "label": "exploratory (after Milestone 2)", "pairs": args.pairs,
                               "cells_json": args.cells_json, "controls": args.controls}, seed=seed, force=args.force)
    t0 = time.time()
    rows, outcome_frames, per_pair = [], [], {}
    by_recipient: dict[str, list[str]] = {}
    for p in args.pairs:
        by_recipient.setdefault(p.split("__to__")[1], []).append(p)
    for recipient, names in by_recipient.items():
        entry = resolve_model("configs/models.yaml", recipient)
        model, tok = load_model_and_tokenizer(entry["hf_id"], device="cuda", dtype=torch.bfloat16,
                                              attn_implementation=entry.get("attn_implementation"))
        run.record_runtime(model, tok, batch_size=bs)
        for name in names:
            donor = name.split("__to__")[0]
            sweep = load_sweep(os.path.join(cfg["out_root"], name))
            pair = load_pair(cfg["cache_root"], donor, recipient, os.path.join(cfg["facts_run"], "facts.parquet"))
            train, val, test = pair_splits(pair, int(cfg["train_cap"]), seed)
            _, test_pairs = pairings(val, test, seed)
            test_d = [d for d, _ in test_pairs]
            if len(test_pairs) != sweep["summary"]["n_test_pairs"] or len(train) != sweep["summary"]["n_train_used"]:
                raise RuntimeError(f"{name}: regenerated keys give {len(train)} train / {len(test_pairs)} test pairs, "
                                   f"the saved sweep has {sweep['summary']['n_train_used']} / {sweep['summary']['n_test_pairs']}")
            sel = (int(sweep["selected"]["layer_A"]), int(sweep["selected"]["layer_B"]))
            cells = {"val_selected": sel, **{k: (int(v[0]), int(v[1])) for k, v in extra.get(name, {}).items()}}
            done: dict[tuple[int, int], dict] = {}
            for label, (lA, lB) in cells.items():
                if (lA, lB) not in done:
                    fa = SpanFactor(pair.keys("A", train, lA), "cuda")
                    fb = SpanFactor(pair.keys("B", train, lB), "cuda")
                    m_primary = fit_procrustes_factored(fa, fb, cs)
                    m_span, info = fit_procrustes_span_restricted_factored(fa, fb)
                    del fa, fb
                    torch.cuda.empty_cache()
                    K = pair.keys("A", test, lA)[test_d]
                    res = {}
                    for map_name, m in (("primary", m_primary), ("span_restricted", m_span)):
                        r = run_swap(model, tok, test, test_pairs, m.apply(K), layer_B=lB, batch_size=bs, max_new_tokens=mnt)
                        res[map_name] = r
                        outcome_frames.append(pd.DataFrame({"pair": name, "layer_A": lA, "layer_B": lB, "map": map_name,
                                                            "donor_fact_id": r["donor_fact_id"], "success": r["successes"]}))
                    done[(lA, lB)] = {"res": res, "rank": info["rank"], "primary": m_primary, "K": K}
                d = done[(lA, lB)]
                for map_name, r in d["res"].items():
                    ci = bootstrap_ci(r["successes"], n_boot=n_boot, seed=seed)
                    rows.append({"pair": name, "cell": label, "layer_A": lA, "layer_B": lB,
                                 "depth_A": depth_fraction(lA, pair.n_layers_A), "depth_B": depth_fraction(lB, pair.n_layers_B),
                                 "map": map_name, "acc": ci["mean"], "lo": ci["lo"], "hi": ci["hi"], "n": ci["n"],
                                 "span_rank": d["rank"]})
                print(f"{name} {label} ({lA},{lB}): primary {d['res']['primary']['acc']:.3f}  "
                      f"span-restricted {d['res']['span_restricted']['acc']:.3f}", flush=True)
            saved = {"primary": sweep["selected"]["test"]["mean"],
                     "span_restricted": sweep["summary"]["exploratory_span_restricted_test_acc"]}
            here = {m: done[sel]["res"][m]["acc"] for m in ("primary", "span_restricted")}
            # per-fact agreement of this machine's primary-map outcomes with the saved Milestone 2 outcomes
            agree = float((done[sel]["res"]["primary"]["successes"] == sweep["test_outcomes"]["success"].to_numpy()).mean())
            per_pair[name] = {"selected": list(sel), "saved_m2": saved, "this_machine": here,
                              "diff_points": {m: 100 * (here[m] - saved[m]) for m in here},
                              "primary_per_fact_agreement_with_saved": agree, "n_test": len(test_pairs)}
            if args.controls:
                lA, lB = sel
                accs = [run_swap(model, tok, test, test_pairs, random_rotation_map(done[sel]["primary"], seed=seed + s).apply(done[sel]["K"]),
                                 layer_B=lB, batch_size=bs, max_new_tokens=mnt)["acc"] for s in range(int(cfg["n_random_seeds"]))]
                per_pair[name]["random_rotation"] = {"per_seed": accs, "max": max(accs),
                                                     "saved_m2_max": sweep["controls"]["random_rotation"]["max_acc"]}
                print(f"{name} random-rotation control: {accs}", flush=True)
                if max(accs) >= 0.03:
                    run.finish({"per_pair": per_pair, "STOP": f"{name}: random-rotation control reaches {max(accs):.1%}"})
                    raise SystemExit(3)
            done.clear()
        del model
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_parquet(run.path("cells.parquet"), index=False)
    pd.concat(outcome_frames, ignore_index=True).to_parquet(run.path("outcomes.parquet"), index=False)
    run.finish({"label": "exploratory (after Milestone 2)", "per_pair": per_pair, "seconds": round(time.time() - t0, 1)})
    print(json.dumps(per_pair, indent=1))


if __name__ == "__main__":
    main()
