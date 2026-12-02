#!/usr/bin/env python
"""Step 4: for one directed pair (donor A -> recipient B), sweep the layer grid, select (ℓA, ℓB) on validation,
report test transfer with a bootstrap CI, the self-swap reference, and the four controls.

Only the recipient model is loaded; donor keys come from cache/keys/<donor>/. Outputs in
results/<out_root>/<donor>__to__<recipient>/: val_grid.parquet (resumable), selected.json, test_outcomes.parquet,
self_swap.json, controls.json, summary.json. GPU; see notes/gpu_runbook.md for time estimates.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.data import cap_train  # noqa: E402
from pkt.evaluate import (  # noqa: E402
    depth_fraction, layer_grid, load_pair, make_pairing, run_swap, same_relation_chance_rate, select_best_cell,
)
from pkt.maps import (  # noqa: E402
    constant_map, fit_procrustes, fit_procrustes_span_restricted, fit_shuffled_procrustes, random_rotation_map, save_map,
)
from pkt.models import load_model_and_tokenizer, pick_device  # noqa: E402
from pkt.run import load_yaml, resolve_model, start_run  # noqa: E402
from pkt.stats import bootstrap_ci, flip_share  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m1_sweep.yaml")
    ap.add_argument("--donor", required=True)
    ap.add_argument("--recipient", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--hf-id", default=None, help="override the recipient's Hugging Face id (smoke tests only)")
    ap.add_argument("--cache-root", default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--max-cells", type=int, default=None, help="limit grid cells (smoke tests only)")
    ap.add_argument("--resume", action="store_true", help="reuse val_grid.parquet rows already computed")
    ap.add_argument("--noise-batch-size", type=int, default=None,
                    help="re-evaluate the test set at the selected layers with this batch size and report flipped outcomes")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.donor == args.recipient:
        raise SystemExit("donor and recipient must differ (self-swap is computed inside every run)")

    cfg = load_yaml(args.config)
    cache_root = args.cache_root or cfg["cache_root"]
    out_root = args.out_root or cfg["out_root"]
    seed = int(cfg["seed"])
    entry = resolve_model("configs/models.yaml", args.recipient)
    hf_id = args.hf_id or entry["hf_id"]
    out_dir = os.path.join(out_root, f"{args.donor}__to__{args.recipient}")
    run_cfg = {**cfg, "donor": args.donor, "recipient": args.recipient, "recipient_hf_id": hf_id, "max_cells": args.max_cells,
               "noise_batch_size": args.noise_batch_size}
    run = start_run(out_dir, run_cfg, seed=seed, force=args.force or args.resume)

    # ---- data -----------------------------------------------------------------------------------
    pair = load_pair(cache_root, args.donor, args.recipient, os.path.join(cfg["facts_run"], "facts.parquet"))
    sizes = pair.split_sizes()
    print(f"{args.donor} -> {args.recipient}: shared facts {sizes}  d_A={pair.d_A} d_B={pair.d_B}  "
          f"layers A={pair.n_layers_A} B={pair.n_layers_B}")
    if sum(sizes.values()) < 1500 or sizes["test"] < 200:
        print("WARNING: fewer than 1,500 shared facts or 200 test facts for this pair (see CLAUDE.md fallback)")
    train_all, val, test = pair.facts("train"), pair.facts("val"), pair.facts("test")
    train_rows = cap_train(list(range(len(train_all))), cap=int(cfg["train_cap"]), seed=seed)
    train = train_all.iloc[train_rows].reset_index(drop=True)
    val_pairs, test_pairs = make_pairing(val, seed=seed), make_pairing(test, seed=seed)
    val_d = [d for d, _ in val_pairs]
    test_d = [d for d, _ in test_pairs]
    grid_A = layer_grid(pair.n_layers_A, float(cfg["max_depth"]))
    grid_B = layer_grid(pair.n_layers_B, float(cfg["max_depth"]))
    cells = [(a, b) for b in grid_B for a in grid_A]
    if args.max_cells is not None:
        cells = cells[: args.max_cells]
        grid_B = sorted({b for _, b in cells})
    print(f"train {len(train)} (cap {cfg['train_cap']}), val pairs {len(val_pairs)}, test pairs {len(test_pairs)}, "
          f"grid {len(grid_A)}x{len(grid_B)} = {len(cells)} cells")

    # ---- model ----------------------------------------------------------------------------------
    device = pick_device(args.device)
    dtype = torch.bfloat16 if device.type != "cpu" else torch.float32
    model, tok = load_model_and_tokenizer(hf_id, device=device, dtype=dtype, attn_implementation=entry.get("attn_implementation"))
    bs, mnt = int(cfg["batch_size"]), int(cfg["max_new_tokens"])
    run.record_runtime(model, tok, batch_size=bs)

    # ---- validation sweep (resumable) ----------------------------------------------------------
    grid_path = run.path("val_grid.parquet")
    done: dict[tuple[int, int], dict] = {}
    if args.resume and os.path.exists(grid_path):
        for r in pd.read_parquet(grid_path).to_dict("records"):
            done[(int(r["layer_A"]), int(r["layer_B"]))] = r
        print(f"resuming: {len(done)} cells already done")
    t0 = time.time()
    keys_B_train: dict[int, np.ndarray] = {}
    keys_A_train: dict[int, np.ndarray] = {}
    keys_A_val: dict[int, np.ndarray] = {}
    for i, (lA, lB) in enumerate(cells):
        if (lA, lB) in done:
            continue
        if lA not in keys_A_train:
            keys_A_train[lA] = pair.keys("A", train, lA)
            keys_A_val[lA] = pair.keys("A", val, lA)[val_d]
        if lB not in keys_B_train:
            keys_B_train[lB] = pair.keys("B", train, lB)
        m = fit_procrustes(keys_A_train[lA], keys_B_train[lB])
        res = run_swap(model, tok, val, val_pairs, m.apply(keys_A_val[lA]), layer_B=lB, batch_size=bs, max_new_tokens=mnt)
        done[(lA, lB)] = {"layer_A": lA, "layer_B": lB, "acc": res["acc"], "n": res["n"], "scale": m.s}
        if (i + 1) % 5 == 0 or i + 1 == len(cells):
            pd.DataFrame(list(done.values())).to_parquet(grid_path, index=False)
            el = time.time() - t0
            print(f"  cell {i + 1}/{len(cells)} (ℓA={lA}, ℓB={lB}) val acc {res['acc']:.3f}   {el:.0f}s elapsed", flush=True)
    grid = pd.DataFrame(list(done.values()))
    grid.to_parquet(grid_path, index=False)
    sweep_seconds = time.time() - t0

    # ---- selection and test ----------------------------------------------------------------------
    lA_star, lB_star = select_best_cell(grid)
    m_star = fit_procrustes(pair.keys("A", train, lA_star), pair.keys("B", train, lB_star))
    keys_A_test = pair.keys("A", test, lA_star)[test_d]
    res_test = run_swap(model, tok, test, test_pairs, m_star.apply(keys_A_test), layer_B=lB_star, batch_size=bs, max_new_tokens=mnt)
    n_boot = int(cfg["n_boot"])
    transfer_ci = bootstrap_ci(res_test["successes"], n_boot=n_boot, seed=seed)
    pd.DataFrame({
        "donor_fact_id": res_test["donor_fact_id"], "recipient_fact_id": res_test["recipient_fact_id"],
        "continuation": res_test["continuations"], "success": res_test["successes"],
    }).to_parquet(run.path("test_outcomes.parquet"), index=False)
    selected = {
        "layer_A": lA_star, "layer_B": lB_star,
        "depth_A": depth_fraction(lA_star, pair.n_layers_A), "depth_B": depth_fraction(lB_star, pair.n_layers_B),
        "val_acc": float(grid.loc[(grid.layer_A == lA_star) & (grid.layer_B == lB_star), "acc"].iloc[0]),
        "test": transfer_ci, "scale": m_star.s,
    }
    run.write_json("selected.json", selected)
    print(f"selected ℓA={lA_star} ℓB={lB_star}: val {selected['val_acc']:.3f}, test {transfer_ci['mean']:.3f} "
          f"[{transfer_ci['lo']:.3f}, {transfer_ci['hi']:.3f}] n={transfer_ci['n']}")
    save_map(run.path("map_procrustes"), m_star, {"kind": "procrustes_full", "layer_A": lA_star, "layer_B": lB_star,
                                                   "n_train": len(train), "donor": args.donor, "recipient": args.recipient})

    # ---- exploratory: span-restricted Procrustes at the selected cell (DEVIATIONS.md 2026-11-30) -------------
    m_span, span_info = fit_procrustes_span_restricted(pair.keys("A", train, lA_star), pair.keys("B", train, lB_star))
    save_map(run.path("map_span_restricted"), m_span, {"kind": "procrustes_span_restricted", "layer_A": lA_star,
                                                        "layer_B": lB_star, **span_info})
    res_span = run_swap(model, tok, test, test_pairs, m_span.apply(keys_A_test), layer_B=lB_star, batch_size=bs, max_new_tokens=mnt)
    exploratory = {
        "span_restricted_procrustes": {
            **span_info, "full_dim": min(pair.d_A, pair.d_B),
            "test": bootstrap_ci(res_span["successes"], n_boot=n_boot, seed=seed),
            "test_primary_full_rotation": transfer_ci,
            "agreement_with_primary_per_fact": float((res_span["successes"] == res_test["successes"]).mean()),
        }
    }
    run.write_json("exploratory.json", exploratory)
    print(f"exploratory span-restricted (rank {span_info['rank']}/{min(pair.d_A, pair.d_B)}): "
          f"test {exploratory['span_restricted_procrustes']['test']['mean']:.3f}")

    # ---- noise floor: same test evaluation with a different batch size ------------------------------------------
    noise = None
    if args.noise_batch_size is not None:
        if args.noise_batch_size == bs:
            raise SystemExit("--noise-batch-size must differ from the configured batch_size")
        res_alt = run_swap(model, tok, test, test_pairs, m_star.apply(keys_A_test), layer_B=lB_star,
                           batch_size=args.noise_batch_size, max_new_tokens=mnt)
        noise = {**flip_share(res_test["successes"], res_alt["successes"]), "batch_size_main": bs,
                 "batch_size_alt": args.noise_batch_size, "acc_main": res_test["acc"], "acc_alt": res_alt["acc"]}
        noise["flagged_over_2pct"] = bool(noise["flip_share"] > 0.02)
        run.write_json("noise_floor.json", noise)
        print(f"noise floor: {noise['n_flipped']}/{noise['n']} outcomes flip between batch sizes {bs} and "
              f"{args.noise_batch_size} ({noise['flip_share']:.1%})" + ("  FLAG >2%" if noise["flagged_over_2pct"] else ""))

    # ---- self-swap reference: recipient's own key for s into its prompt for s', no map -------------
    self_val = {}
    for lB in grid_B:
        r = run_swap(model, tok, val, val_pairs, pair.keys("B", val, lB)[val_d], layer_B=lB, batch_size=bs, max_new_tokens=mnt)
        self_val[lB] = r["acc"]
    lB_self = max(grid_B, key=lambda l: (self_val[l], -l))
    self_test_at_best = run_swap(model, tok, test, test_pairs, pair.keys("B", test, lB_self)[test_d], layer_B=lB_self, batch_size=bs, max_new_tokens=mnt)
    self_test_at_sel = run_swap(model, tok, test, test_pairs, pair.keys("B", test, lB_star)[test_d], layer_B=lB_star, batch_size=bs, max_new_tokens=mnt)
    self_swap = {
        "val_by_layer_B": {str(k): v for k, v in self_val.items()},
        "best_layer_B": lB_self,
        "test_at_best_layer": bootstrap_ci(self_test_at_best["successes"], n_boot=n_boot, seed=seed),
        "test_at_selected_layer": bootstrap_ci(self_test_at_sel["successes"], n_boot=n_boot, seed=seed),
    }
    run.write_json("self_swap.json", self_swap)
    print(f"self-swap: best ℓB={lB_self} test {self_swap['test_at_best_layer']['mean']:.3f}; "
          f"at selected ℓB={lB_star} test {self_swap['test_at_selected_layer']['mean']:.3f}")

    # ---- controls at the selected cell, on test ----------------------------------------------------
    controls: dict[str, dict] = {}
    rand = []
    for s in range(int(cfg["n_random_seeds"])):
        r = run_swap(model, tok, test, test_pairs, random_rotation_map(m_star, seed=seed + s).apply(keys_A_test), layer_B=lB_star, batch_size=bs, max_new_tokens=mnt)
        rand.append(bootstrap_ci(r["successes"], n_boot=n_boot, seed=seed))
    controls["random_rotation"] = {"per_seed": rand, "mean_acc": float(np.mean([c["mean"] for c in rand])), "max_acc": float(max(c["mean"] for c in rand))}
    m_shuf = fit_shuffled_procrustes(pair.keys("A", train, lA_star), pair.keys("B", train, lB_star), seed=seed)
    r = run_swap(model, tok, test, test_pairs, m_shuf.apply(keys_A_test), layer_B=lB_star, batch_size=bs, max_new_tokens=mnt)
    controls["shuffled_procrustes"] = bootstrap_ci(r["successes"], n_boot=n_boot, seed=seed)
    m_mean = constant_map(pair.keys("B", train, lB_star), d_A=pair.d_A)
    r = run_swap(model, tok, test, test_pairs, m_mean.apply(keys_A_test), layer_B=lB_star, batch_size=bs, max_new_tokens=mnt)
    controls["recipient_mean"] = bootstrap_ci(r["successes"], n_boot=n_boot, seed=seed)
    r = run_swap(model, tok, test, test_pairs, None, layer_B=lB_star, batch_size=bs, max_new_tokens=mnt)
    controls["no_swap"] = bootstrap_ci(r["successes"], n_boot=n_boot, seed=seed)
    best_control = max(controls["random_rotation"]["max_acc"], controls["shuffled_procrustes"]["mean"],
                       controls["recipient_mean"]["mean"], controls["no_swap"]["mean"])
    controls["best_control_acc"] = best_control
    # descriptive only, shown next to the controls; not part of Gate 1 (notes/milestone_1.md, 2026-12-02)
    chance = same_relation_chance_rate(pair.table)
    controls["same_relation_chance_rate"] = chance
    run.write_json("controls.json", controls)
    print(f"controls: random {controls['random_rotation']['mean_acc']:.3f} (max {controls['random_rotation']['max_acc']:.3f}), "
          f"shuffled {controls['shuffled_procrustes']['mean']:.3f}, mean {controls['recipient_mean']['mean']:.3f}, "
          f"no-swap {controls['no_swap']['mean']:.3f}")

    # ---- summary with the Gate 1 criteria for this pair -------------------------------------------------
    lo, hi = cfg["gate_depth_range"]
    transfer = transfer_ci["mean"]
    self_ref = self_swap["test_at_best_layer"]["mean"]
    gate = {
        "transfer_ge_10x_best_control": bool(transfer > 0 and transfer >= 10 * best_control),
        "transfer_ge_half_self_swap": bool(transfer >= 0.5 * self_ref),
        "layers_in_depth_range": bool(lo <= selected["depth_A"] <= hi and lo <= selected["depth_B"] <= hi),
    }
    gate["pass"] = all(gate.values())
    summary = {
        "donor": args.donor, "recipient": args.recipient, "shared_facts": sizes, "n_train_used": len(train),
        "n_val_pairs": len(val_pairs), "n_test_pairs": len(test_pairs), "grid_A": grid_A, "grid_B": grid_B,
        "selected": selected, "self_swap_reference_test": self_ref, "best_control_acc": best_control,
        "gate1": gate, "sweep_seconds": round(sweep_seconds, 1), "device": str(device),
        "same_relation_chance_rate": chance["rate"],
        "exploratory_span_restricted_test_acc": exploratory["span_restricted_procrustes"]["test"]["mean"],
        "span_restricted_rank": span_info["rank"],
        "noise_floor": noise,
        "flags": ([f"noise floor {noise['flip_share']:.1%} > 2%"] if noise and noise["flagged_over_2pct"] else [])
                 + (["fewer than 1500 shared or 200 test facts"] if sum(sizes.values()) < 1500 or sizes["test"] < 200 else []),
    }
    run.finish(summary)
    print(f"gate 1 for this pair: {gate}")


if __name__ == "__main__":
    main()
