#!/usr/bin/env python
"""Block F (exploratory, after Milestone 2), step 2b: within-model cross-layer swap grid for one model.

On the model's own recall split (primary facts it recalls; train capped as in step 04): take its key for fact s
at layer i (read layer, stored as layer_A) and write it at layer j (write layer, layer_B) into its own prompt for
s' (same relation and split, different answer; prefill only; last subject token), mapped as
z_j = μ_j + s · (z_i − μ_i) with s = ‖Z_j‖_F / ‖Z_i‖_F from training keys (identity plus one scale, no rotation).

First, on three layers, the diagonal (i = j) must reproduce the existing self-swap code (raw keys, no map) exactly
on the same facts; the run stops (exit code 4) if it does not. Then the full grid on validation (resumable), test
at the best cell and at the best diagonal cell, the Registration 2 peak and Δ = read depth − write depth.

Outputs in <out-root>/<model>/: diag_check.json, val_grid.parquet, val_outcomes.parquet, summary.json.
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
from pkt.evaluate import depth_fraction, layer_grid, run_swap, select_best_cell  # noqa: E402
from pkt.m2x import ScaleMap  # noqa: E402
from pkt.models import load_model_and_tokenizer  # noqa: E402
from pkt.pipeline import model_keys, pair_splits, pairings  # noqa: E402
from pkt.run import load_yaml, resolve_model, start_run  # noqa: E402
from pkt.stats import bootstrap_ci  # noqa: E402
from pkt.surfaces import p5_delta, peak_centroid  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m2_sweep.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-root", default="results/m2x/within")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-cells", type=int, default=None, help="smoke tests only")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    seed, bs, mnt, n_boot = int(cfg["seed"]), int(cfg["batch_size"]), int(cfg["max_new_tokens"]), int(cfg["n_boot"])
    entry = resolve_model("configs/models.yaml", args.model)
    run = start_run(os.path.join(args.out_root, args.model),
                    {**cfg, "step": "m2x_within", "label": "exploratory (after Milestone 2)", "model": args.model,
                     "map": "identity plus global scale"}, seed=seed, force=args.resume)
    keys = model_keys(cfg["cache_root"], args.model, os.path.join(cfg["facts_run"], "facts.parquet"))
    train, val, test = pair_splits(keys, int(cfg["train_cap"]), seed)
    val_pairs, test_pairs = pairings(val, test, seed)
    val_d, test_d = [d for d, _ in val_pairs], [d for d, _ in test_pairs]
    n_layers = keys.n_layers_A
    grid = layer_grid(n_layers, 1.0)
    print(f"{args.model}: train {len(train)}, val pairs {len(val_pairs)}, test pairs {len(test_pairs)}, grid {len(grid)}x{len(grid)}")

    model, tok = load_model_and_tokenizer(entry["hf_id"], device="cuda", dtype=torch.bfloat16,
                                          attn_implementation=entry.get("attn_implementation"))
    run.record_runtime(model, tok, batch_size=bs)

    # per-layer training statistics and validation keys of the donor facts
    mu, norm, Kval = {}, {}, {}
    for l in grid:
        K = keys.keys("A", train, l)
        mu[l] = K.mean(axis=0)
        norm[l] = float(np.linalg.norm(K - mu[l]))
        Kval[l] = keys.keys("A", val, l)[val_d]

    def scale_map(i: int, j: int) -> ScaleMap:
        return ScaleMap(mu_src=mu[i], mu_dst=mu[j], s=norm[j] / norm[i])

    # ---- diagonal check against the existing self-swap code (step 04's self-swap: raw keys, no map) ------------
    check = {}
    for l in [grid[0], grid[len(grid) // 3], grid[(2 * len(grid)) // 3]]:
        ref = run_swap(model, tok, val, val_pairs, Kval[l], layer_B=l, batch_size=bs, max_new_tokens=mnt)
        new = run_swap(model, tok, val, val_pairs, scale_map(l, l).apply(Kval[l]), layer_B=l, batch_size=bs, max_new_tokens=mnt)
        check[str(l)] = {"self_swap_acc": ref["acc"], "scale_map_acc": new["acc"], "n": ref["n"],
                         "identical_continuations": bool(ref["continuations"] == new["continuations"]),
                         "identical_outcomes": bool((ref["successes"] == new["successes"]).all())}
        print(f"diagonal check layer {l}: {check[str(l)]}", flush=True)
    run.write_json("diag_check.json", check)
    if not all(c["identical_continuations"] for c in check.values()):
        raise SystemExit(4)

    # ---- validation grid (resumable) --------------------------------------------------------------------------
    cells = [(i, j) for j in grid for i in grid]
    if args.max_cells:
        cells = cells[: args.max_cells]
    grid_path, out_path = run.path("val_grid.parquet"), run.path("val_outcomes.parquet")
    done, frames = {}, []
    if args.resume and os.path.exists(grid_path):
        for r in pd.read_parquet(grid_path).to_dict("records"):
            done[(int(r["layer_A"]), int(r["layer_B"]))] = r
        prev = pd.read_parquet(out_path)
        if set(map(tuple, prev[["layer_A", "layer_B"]].drop_duplicates().to_numpy().tolist())) != set(done):
            raise SystemExit("val_grid.parquet and val_outcomes.parquet disagree; cannot resume")
        frames.append(prev)
        print(f"resuming: {len(done)} cells done")
    t0 = time.time()
    todo = [c for c in cells if c not in done]
    for n, (i, j) in enumerate(todo):
        m = scale_map(i, j)
        res = run_swap(model, tok, val, val_pairs, m.apply(Kval[i]), layer_B=j, batch_size=bs, max_new_tokens=mnt)
        done[(i, j)] = {"layer_A": i, "layer_B": j, "acc": res["acc"], "n": res["n"], "scale": m.s}
        frames.append(pd.DataFrame({"layer_A": i, "layer_B": j, "pair_idx": np.arange(res["n"]), "success": res["successes"]}))
        if (n + 1) % 20 == 0 or n + 1 == len(todo):
            pd.DataFrame(list(done.values())).to_parquet(grid_path, index=False)
            pd.concat(frames, ignore_index=True).to_parquet(out_path, index=False)
            print(f"  cell {n + 1}/{len(todo)} (read {i}, write {j}) val acc {res['acc']:.3f}  {time.time() - t0:.0f}s", flush=True)
    g = pd.DataFrame(list(done.values()))
    outcomes = pd.concat(frames, ignore_index=True)

    # ---- best cell, best diagonal cell, test at both -----------------------------------------------------------
    best = select_best_cell(g)
    diag = g[g.layer_A == g.layer_B]
    best_diag = select_best_cell(diag)

    def test_at(i: int, j: int) -> dict:
        K = keys.keys("A", test, i)[test_d]
        r = run_swap(model, tok, test, test_pairs, scale_map(i, j).apply(K), layer_B=j, batch_size=bs, max_new_tokens=mnt)
        val_acc = float(g.loc[(g.layer_A == i) & (g.layer_B == j), "acc"].iloc[0])
        return {"read_layer": i, "write_layer": j, "read_depth": depth_fraction(i, n_layers),
                "write_depth": depth_fraction(j, n_layers), "val_acc": val_acc,
                "test": bootstrap_ci(r["successes"], n_boot=n_boot, seed=seed)}

    surf = g[["layer_A", "layer_B", "acc"]].rename(columns={"acc": "value"})
    off = g[g.layer_A != g.layer_B]
    best_off = select_best_cell(off)
    summary = {"model": args.model, "label": "exploratory (after Milestone 2)", "n_layers": n_layers, "grid": grid,
               "n_train": len(train), "n_val_pairs": len(val_pairs), "n_test_pairs": len(test_pairs),
               "best_cell": test_at(*best), "best_diagonal_cell": test_at(*best_diag),
               "best_off_diagonal_cell": test_at(*best_off),
               "peak": peak_centroid(surf, n_layers, n_layers),
               "delta": p5_delta(outcomes, n_layers, n_layers, n_boot=n_boot, seed=seed),
               "diag_check": check, "sweep_seconds": round(time.time() - t0, 1), "n_cells": len(cells)}
    run.finish(summary)
    print({k: summary[k] for k in ("best_cell", "best_diagonal_cell", "peak")})
    print(f"delta (read depth - write depth) {summary['delta']['delta']:+.3f} [{summary['delta']['lo']:+.3f}, {summary['delta']['hi']:+.3f}]")


if __name__ == "__main__":
    main()
