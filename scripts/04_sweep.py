#!/usr/bin/env python
"""Step 4: for one directed pair (donor A -> recipient B), sweep the layer grid, select (ℓA, ℓB) on validation,
report test transfer with a bootstrap CI, the self-swap reference, and the four controls.

Only the recipient model is loaded; donor keys come from cache/keys/<donor>/. Outputs in
results/<out_root>/<donor>__to__<recipient>/: val_grid.parquet (resumable; per-cell accuracy and timing),
val_outcomes.parquet (per-fact validation outcomes of every cell: layer_A, layer_B, pair_idx, success),
val_pairs.parquet (pair_idx -> donor/recipient fact ids), selected.json, test_outcomes.parquet, self_swap.json,
controls.json, summary.json. GPU; see notes/gpu_runbook.md for time estimates.

Config keys added for Milestone 2 (Registration 2): max_depth_A / max_depth_B (default: max_depth; 1.0 = full
depth), procrustes_method ("reference" = Milestone 1 numpy path; "span" = per-layer QR factors on the GPU, with
the cell's n x n SVD computed on the CPU while the GPU evaluates the previous cell), gate_depth_range (optional;
Registration 1's depth window, reported as gate1 only when present).

Config keys added by DEVIATIONS.md 2026-12-03 ("Procrustes completion off the training span"): completion_seed
(the one seeded completion used for every Procrustes map of the run; span method only), completion_band_seeds
(further completions evaluated on test at the selected cell -> completion_band.json; descriptive), and
noise_batch_size (default for --noise-batch-size). Seed, device and code path are recorded in meta.json.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.data import cap_train  # noqa: E402
from pkt.evaluate import (  # noqa: E402
    depth_fraction, layer_grid, load_pair, make_pairing, replication_criteria, run_swap, same_relation_chance_rate,
    select_best_cell,
)
from pkt.maps import (  # noqa: E402
    SpanFactor, constant_map, fit_procrustes, fit_procrustes_factored, fit_procrustes_span_restricted,
    fit_shuffled_procrustes, random_rotation_map, save_map,
)
from pkt.models import load_model_and_tokenizer, pick_device  # noqa: E402
from pkt.run import load_yaml, resolve_model, start_run  # noqa: E402
from pkt.stats import bootstrap_ci, completion_band, flip_share  # noqa: E402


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
    ap.add_argument("--max-depth-A", type=float, default=None, help="override the donor grid's max depth (1.0 = full)")
    ap.add_argument("--max-depth-B", type=float, default=None, help="override the recipient grid's max depth")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.donor == args.recipient:
        raise SystemExit("donor and recipient must differ (self-swap is computed inside every run)")

    cfg = load_yaml(args.config)
    if args.noise_batch_size is None and cfg.get("noise_batch_size") is not None:
        args.noise_batch_size = int(cfg["noise_batch_size"])
    cache_root = args.cache_root or cfg["cache_root"]
    out_root = args.out_root or cfg["out_root"]
    seed = int(cfg["seed"])
    entry = resolve_model("configs/models.yaml", args.recipient)
    hf_id = args.hf_id or entry["hf_id"]
    out_dir = os.path.join(out_root, f"{args.donor}__to__{args.recipient}")
    max_depth_A = float(args.max_depth_A if args.max_depth_A is not None else cfg.get("max_depth_A", cfg["max_depth"]))
    max_depth_B = float(args.max_depth_B if args.max_depth_B is not None else cfg.get("max_depth_B", cfg["max_depth"]))
    method = cfg.get("procrustes_method", "reference")  # absent in Milestone 1 configs = the Milestone 1 path
    completion_seed = cfg.get("completion_seed")  # None = no explicit completion (Milestone 1, Block D rehearsal)
    band_seeds = [int(x) for x in cfg.get("completion_band_seeds", [])]
    if method != "span" and (completion_seed is not None or band_seeds):
        raise SystemExit("completion_seed / completion_band_seeds need procrustes_method: span")
    if band_seeds and (completion_seed is None or completion_seed in band_seeds or len(set(band_seeds)) != len(band_seeds)):
        raise SystemExit("completion_band_seeds must be distinct, differ from completion_seed, and need a completion_seed")
    run_cfg = {**cfg, "donor": args.donor, "recipient": args.recipient, "recipient_hf_id": hf_id, "max_cells": args.max_cells,
               "noise_batch_size": args.noise_batch_size, "max_depth_A_used": max_depth_A, "max_depth_B_used": max_depth_B,
               "procrustes_method_used": method}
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
    grid_A = layer_grid(pair.n_layers_A, max_depth_A)
    grid_B = layer_grid(pair.n_layers_B, max_depth_B)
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
    run.update_meta("procrustes", {
        "method": method, "completion_seed": completion_seed, "completion_band_seeds": band_seeds,
        "device": str(device) if method == "span" else "cpu",
        "code_path": ("pkt.maps.fit_procrustes_factored: torch float64 complete QR per layer on the device, n x n SVD "
                      "on the CPU (numpy gesdd, gesvd fallback), completion Q_B_perp G Q_A_perp^T with "
                      "G = random_semi_orthogonal(d_B - n, d_A - n, completion_seed)") if method == "span"
                     else "pkt.maps.fit_procrustes(method='reference'): numpy SVD of Z_B^T Z_A",
        "torch_cuda": torch.version.cuda, "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
    })

    # ---- validation sweep (resumable), per-fact outcomes saved for every cell ------------------------
    grid_path = run.path("val_grid.parquet")
    outcomes_path = run.path("val_outcomes.parquet")
    pd.DataFrame({"pair_idx": range(len(val_pairs)), "donor_fact_id": val.iloc[val_d]["fact_id"].tolist(),
                  "recipient_fact_id": val.iloc[[r for _, r in val_pairs]]["fact_id"].tolist()}
                 ).to_parquet(run.path("val_pairs.parquet"), index=False)
    done: dict[tuple[int, int], dict] = {}
    outcome_frames: list[pd.DataFrame] = []
    if args.resume and os.path.exists(grid_path):
        for r in pd.read_parquet(grid_path).to_dict("records"):
            done[(int(r["layer_A"]), int(r["layer_B"]))] = r
        if done:
            if not os.path.exists(outcomes_path):
                raise SystemExit(f"{grid_path} has {len(done)} cells but {outcomes_path} is missing; cannot resume")
            prev = pd.read_parquet(outcomes_path)
            have = set(map(tuple, prev[["layer_A", "layer_B"]].drop_duplicates().to_numpy().tolist()))
            if have != set(done):
                raise SystemExit("val_grid.parquet and val_outcomes.parquet disagree on the cells done; cannot resume")
            outcome_frames.append(prev)
        print(f"resuming: {len(done)} cells already done")
    t0 = time.time()
    device_str = str(device) if method == "span" else None
    factors_A: dict[int, SpanFactor] = {}  # one QR per donor layer, reused across recipient layers
    factors_B: dict[int, SpanFactor] = {}  # only the current recipient layer is kept (cells are ordered by ℓB)
    keys_A_val: dict[int, np.ndarray] = {}

    def fit_cell(lA: int, lB: int):
        """Fit the cell's map (runs in a worker thread so the CPU SVD overlaps the GPU swap of the previous cell)."""
        t = time.time()
        if method == "span":
            if lA not in factors_A:
                factors_A[lA] = SpanFactor(pair.keys("A", train, lA), device_str)
            if lB not in factors_B:
                factors_B.clear()
                factors_B[lB] = SpanFactor(pair.keys("B", train, lB), device_str)
            m = fit_procrustes_factored(factors_A[lA], factors_B[lB], completion_seed)
        else:
            m = fit_procrustes(pair.keys("A", train, lA), pair.keys("B", train, lB), method="reference")
        if lA not in keys_A_val:
            keys_A_val[lA] = pair.keys("A", val, lA)[val_d]
        return m, m.apply(keys_A_val[lA]), time.time() - t

    todo = [c for c in cells if c not in done]
    with ThreadPoolExecutor(max_workers=1) as pool:  # one worker: fits happen in order, one cell ahead
        fut = pool.submit(fit_cell, *todo[0]) if todo else None
        for i, (lA, lB) in enumerate(todo):
            m, values, t_map = fut.result()
            fut = pool.submit(fit_cell, *todo[i + 1]) if i + 1 < len(todo) else None
            t = time.time()
            res = run_swap(model, tok, val, val_pairs, values, layer_B=lB, batch_size=bs, max_new_tokens=mnt)
            t_swap = time.time() - t
            done[(lA, lB)] = {"layer_A": lA, "layer_B": lB, "acc": res["acc"], "n": res["n"], "scale": m.s,
                              "seconds_map": round(t_map, 3), "seconds_swap": round(t_swap, 3)}
            outcome_frames.append(pd.DataFrame({"layer_A": lA, "layer_B": lB, "pair_idx": np.arange(res["n"]),
                                                "success": res["successes"]}))
            if (i + 1) % 5 == 0 or i + 1 == len(todo):
                pd.DataFrame(list(done.values())).to_parquet(grid_path, index=False)
                pd.concat(outcome_frames, ignore_index=True).to_parquet(outcomes_path, index=False)
                el = time.time() - t0
                print(f"  cell {i + 1}/{len(todo)} (ℓA={lA}, ℓB={lB}) val acc {res['acc']:.3f}   {el:.0f}s elapsed "
                      f"(map {t_map:.1f}s, swap {t_swap:.1f}s)", flush=True)
    grid = pd.DataFrame(list(done.values()))
    grid.to_parquet(grid_path, index=False)
    if outcome_frames:
        pd.concat(outcome_frames, ignore_index=True).to_parquet(outcomes_path, index=False)
    sweep_seconds = time.time() - t0
    factors_A.clear()
    factors_B.clear()
    torch.cuda.empty_cache() if device.type == "cuda" else None

    # ---- selection and test ----------------------------------------------------------------------
    lA_star, lB_star = select_best_cell(grid)
    fit_kw = ({"method": method, "device": device_str, "completion_seed": completion_seed} if method == "span"
              else {"method": "reference"})
    m_star = fit_procrustes(pair.keys("A", train, lA_star), pair.keys("B", train, lB_star), **fit_kw)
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
    save_map(run.path("map_procrustes"), m_star, {"kind": "procrustes_full", "method": method, "completion_seed": completion_seed,
                                                   "layer_A": lA_star, "layer_B": lB_star,
                                                   "n_train": len(train), "donor": args.donor, "recipient": args.recipient})

    # ---- exploratory: span-restricted Procrustes at the selected cell (DEVIATIONS.md 2026-11-30) -------------
    span_kw = {k: v for k, v in fit_kw.items() if k != "completion_seed"}  # no completion: off-span maps to μ_B
    m_span, span_info = fit_procrustes_span_restricted(pair.keys("A", train, lA_star), pair.keys("B", train, lB_star), **span_kw)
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

    # ---- completion band: test transfer under further seeded completions (DEVIATIONS.md 2026-12-03) -------------
    # Descriptive only: selection, criteria, Gate 1b and P1-P5 all use the primary map (completion_seed).
    band = None
    if band_seeds:
        fa_star = SpanFactor(pair.keys("A", train, lA_star), device_str)
        fb_star = SpanFactor(pair.keys("B", train, lB_star), device_str)
        if fa_star.n >= min(fa_star.d, fb_star.d):
            band = {"applicable": False, "reason": "n_train >= min(d_A, d_B): the rotation is unique", "n_train": fa_star.n}
        else:
            band_outcomes = {}
            for cs in band_seeds:
                m_c = fit_procrustes_factored(fa_star, fb_star, completion_seed=cs)
                band_outcomes[cs] = run_swap(model, tok, test, test_pairs, m_c.apply(keys_A_test), layer_B=lB_star,
                                             batch_size=bs, max_new_tokens=mnt)["successes"]
            band = {"applicable": True, "primary_completion_seed": completion_seed, "primary_test_acc": res_test["acc"],
                    **completion_band(band_outcomes, res_test["successes"]),
                    "per_seed_ci": {str(cs): bootstrap_ci(o, n_boot=n_boot, seed=seed) for cs, o in band_outcomes.items()}}
            pd.DataFrame({f"seed_{cs}": o for cs, o in band_outcomes.items()}).to_parquet(run.path("completion_band_outcomes.parquet"), index=False)
            print(f"completion band (seeds {band_seeds}): test {band['min']:.3f}-{band['max']:.3f} "
                  f"(primary, seed {completion_seed}: {res_test['acc']:.3f})")
        del fa_star, fb_star
        torch.cuda.empty_cache() if device.type == "cuda" else None
        run.write_json("completion_band.json", band)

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
    m_shuf = fit_shuffled_procrustes(pair.keys("A", train, lA_star), pair.keys("B", train, lB_star), seed=seed, **fit_kw)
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
    transfer = transfer_ci["mean"]
    self_ref = self_swap["test_at_best_layer"]["mean"]
    gate = None
    if "gate_depth_range" in cfg:  # Registration 1 (Milestone 1)
        lo, hi = cfg["gate_depth_range"]
        gate = {
            "transfer_ge_10x_best_control": bool(transfer > 0 and transfer >= 10 * best_control),
            "transfer_ge_half_self_swap": bool(transfer >= 0.5 * self_ref),
            "layers_in_depth_range": bool(lo <= selected["depth_A"] <= hi and lo <= selected["depth_B"] <= hi),
        }
        gate["pass"] = all(gate.values())
    replication = replication_criteria(transfer, best_control, self_ref)  # Registration 2 per-pair criteria
    summary = {
        "donor": args.donor, "recipient": args.recipient, "shared_facts": sizes, "n_train_used": len(train),
        "n_val_pairs": len(val_pairs), "n_test_pairs": len(test_pairs), "grid_A": grid_A, "grid_B": grid_B,
        "selected": selected, "self_swap_reference_test": self_ref, "best_control_acc": best_control,
        "gate1": gate, "replication_reg2": replication, "n_layers_A": pair.n_layers_A, "n_layers_B": pair.n_layers_B,
        "procrustes_method": method, "completion_seed": completion_seed, "completion_band": band, "sweep_seconds": round(sweep_seconds, 1), "n_cells": len(cells),
        "label": cfg.get("label", "confirmatory"), "device": str(device),
        "same_relation_chance_rate": chance["rate"],
        "exploratory_span_restricted_test_acc": exploratory["span_restricted_procrustes"]["test"]["mean"],
        "span_restricted_rank": span_info["rank"],
        "noise_floor": noise,
        "flags": ([f"noise floor {noise['flip_share']:.1%} > 2%"] if noise and noise["flagged_over_2pct"] else [])
                 + (["fewer than 1500 shared or 200 test facts"] if sum(sizes.values()) < 1500 or sizes["test"] < 200 else []),
    }
    run.finish(summary)
    print(f"gate 1 (Registration 1) for this pair: {gate}")
    print(f"per-pair replication criteria (Registration 2): {replication}")


if __name__ == "__main__":
    main()
