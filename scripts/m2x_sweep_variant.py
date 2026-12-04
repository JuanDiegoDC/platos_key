#!/usr/bin/env python
"""Block F (exploratory, after Milestone 2), steps 2c(i) and 2d: the Milestone 2 validation sweep of one directed
pair with a different map, then test at the cell that this surface selects.

--map zscore: Procrustes (span path, completion seed 0) fitted between per-dimension z-scored keys (training
  mean and std), mapped back to the recipient's units: ẑ_B = μ_B + σ_B ⊙ (s R ((z_A − μ_A) / σ_A)). A remedy
  Registration 2 lists as exploratory. Random-rotation controls (5 seeds, rotation drawn in the z-scored space),
  the shuffled-correspondence control, the recipient mean and no swap are run at the selected cell on test; the
  run stops with exit code 3 if a random-rotation control reaches 3%.
--map span: the span-restricted Procrustes map (DEVIATIONS.md 2026-11-30) on raw keys.

Everything else is step 04's: facts, splits, pairing, prompts, swap position, full-depth grids, decoding, seed 0.
Outputs in <out-root>/<donor>__to__<recipient>/: val_grid.parquet, val_outcomes.parquet (resumable),
test_outcomes.parquet, summary.json.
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
from pkt.evaluate import depth_fraction, layer_grid, load_pair, replication_criteria, run_swap, select_best_cell  # noqa: E402
from pkt.m2x import ZscoreFactor, ZscoreMap, fit_zscore_procrustes  # noqa: E402
from pkt.maps import LinearMap, SpanFactor, fit_procrustes_span_restricted_factored, random_semi_orthogonal  # noqa: E402
from pkt.models import load_model_and_tokenizer  # noqa: E402
from pkt.pipeline import load_sweep, pair_splits, pairings  # noqa: E402
from pkt.run import load_yaml, resolve_model, start_run  # noqa: E402
from pkt.stats import bootstrap_ci  # noqa: E402
from pkt.surfaces import p5_delta, peak_centroid  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m2_sweep.yaml")
    ap.add_argument("--donor", required=True)
    ap.add_argument("--recipient", required=True)
    ap.add_argument("--map", choices=("zscore", "span"), required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-cells", type=int, default=None, help="smoke tests only")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    seed, bs, mnt, n_boot = int(cfg["seed"]), int(cfg["batch_size"]), int(cfg["max_new_tokens"]), int(cfg["n_boot"])
    cs = int(cfg["completion_seed"])
    name = f"{args.donor}__to__{args.recipient}"
    run = start_run(os.path.join(args.out_root, name),
                    {**cfg, "step": "m2x_sweep_variant", "label": "exploratory (after Milestone 2)", "map": args.map,
                     "donor": args.donor, "recipient": args.recipient}, seed=seed, force=args.resume)
    m2 = load_sweep(os.path.join(cfg["out_root"], name))
    pair = load_pair(cfg["cache_root"], args.donor, args.recipient, os.path.join(cfg["facts_run"], "facts.parquet"))
    train, val, test = pair_splits(pair, int(cfg["train_cap"]), seed)
    val_pairs, test_pairs = pairings(val, test, seed)
    val_d, test_d = [d for d, _ in val_pairs], [d for d, _ in test_pairs]
    if len(val_pairs) != m2["summary"]["n_val_pairs"] or len(test_pairs) != m2["summary"]["n_test_pairs"]:
        raise RuntimeError(f"{name}: pair counts differ from the saved Milestone 2 sweep")
    grid_A, grid_B = layer_grid(pair.n_layers_A, 1.0), layer_grid(pair.n_layers_B, 1.0)
    cells = [(a, b) for b in grid_B for a in grid_A]
    if args.max_cells:
        cells = cells[: args.max_cells]
    entry = resolve_model("configs/models.yaml", args.recipient)
    model, tok = load_model_and_tokenizer(entry["hf_id"], device="cuda", dtype=torch.bfloat16,
                                          attn_implementation=entry.get("attn_implementation"))
    run.record_runtime(model, tok, batch_size=bs)
    print(f"{name} map={args.map}: train {len(train)}, val pairs {len(val_pairs)}, test pairs {len(test_pairs)}, {len(cells)} cells")

    build = (lambda K: ZscoreFactor.build(K, "cuda")) if args.map == "zscore" else (lambda K: SpanFactor(K, "cuda"))
    fac_A: dict[int, object] = {}
    fac_B: dict[int, object] = {}
    K_val: dict[int, np.ndarray] = {}

    def fit(lA: int, lB: int):
        if lA not in fac_A:
            fac_A[lA] = build(pair.keys("A", train, lA))
        if lB not in fac_B:
            fac_B.clear()
            fac_B[lB] = build(pair.keys("B", train, lB))
        if args.map == "zscore":
            return fit_zscore_procrustes(fac_A[lA], fac_B[lB], cs)
        return fit_procrustes_span_restricted_factored(fac_A[lA], fac_B[lB])[0]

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
    for n, (lA, lB) in enumerate(todo):
        m = fit(lA, lB)
        if lA not in K_val:
            K_val[lA] = pair.keys("A", val, lA)[val_d]
        res = run_swap(model, tok, val, val_pairs, m.apply(K_val[lA]), layer_B=lB, batch_size=bs, max_new_tokens=mnt)
        done[(lA, lB)] = {"layer_A": lA, "layer_B": lB, "acc": res["acc"], "n": res["n"]}
        frames.append(pd.DataFrame({"layer_A": lA, "layer_B": lB, "pair_idx": np.arange(res["n"]), "success": res["successes"]}))
        if (n + 1) % 20 == 0 or n + 1 == len(todo):
            pd.DataFrame(list(done.values())).to_parquet(grid_path, index=False)
            pd.concat(frames, ignore_index=True).to_parquet(out_path, index=False)
            print(f"  cell {n + 1}/{len(todo)} (ℓA={lA}, ℓB={lB}) val acc {res['acc']:.3f}  {time.time() - t0:.0f}s", flush=True)
    g = pd.DataFrame(list(done.values()))
    outcomes = pd.concat(frames, ignore_index=True)
    sweep_seconds = time.time() - t0

    # ---- test at the cell this surface selects -----------------------------------------------------------------
    lA, lB = select_best_cell(g)
    m_star = fit(lA, lB)
    K_test = pair.keys("A", test, lA)[test_d]

    def test_swap(values) -> dict:
        return run_swap(model, tok, test, test_pairs, values, layer_B=lB, batch_size=bs, max_new_tokens=mnt)

    r = test_swap(m_star.apply(K_test))
    pd.DataFrame({"donor_fact_id": r["donor_fact_id"], "recipient_fact_id": r["recipient_fact_id"],
                  "continuation": r["continuations"], "success": r["successes"]}).to_parquet(run.path("test_outcomes.parquet"), index=False)
    test_ci = bootstrap_ci(r["successes"], n_boot=n_boot, seed=seed)
    surf = g[["layer_A", "layer_B", "acc"]].rename(columns={"acc": "value"})
    m2s = m2["summary"]
    summary = {
        "donor": args.donor, "recipient": args.recipient, "map": args.map, "label": "exploratory (after Milestone 2)",
        "n_train": len(train), "n_val_pairs": len(val_pairs), "n_test_pairs": len(test_pairs), "n_cells": len(cells),
        "selected": {"layer_A": lA, "layer_B": lB, "depth_A": depth_fraction(lA, pair.n_layers_A),
                     "depth_B": depth_fraction(lB, pair.n_layers_B),
                     "val_acc": float(g.loc[(g.layer_A == lA) & (g.layer_B == lB), "acc"].iloc[0]), "test": test_ci},
        "peak": peak_centroid(surf, pair.n_layers_A, pair.n_layers_B),
        "delta": p5_delta(outcomes, pair.n_layers_A, pair.n_layers_B, n_boot=n_boot, seed=seed),
        "m2_primary": {"selected": [m2s["selected"]["layer_A"], m2s["selected"]["layer_B"]],
                       "val_acc": m2s["selected"]["val_acc"], "test": m2s["selected"]["test"]["mean"],
                       "span_restricted_test_at_m2_cell": m2s["exploratory_span_restricted_test_acc"],
                       "self_swap_reference_test": m2s["self_swap_reference_test"], "best_control_acc": m2s["best_control_acc"]},
        "sweep_seconds": round(sweep_seconds, 1),
    }
    if args.map == "zscore":
        inner = m_star.inner
        d_B, d_A = inner.W.shape
        rand = []
        for s in range(int(cfg["n_random_seeds"])):
            m_r = ZscoreMap(m_star.mu_A, m_star.sd_A, m_star.mu_B, m_star.sd_B,
                            LinearMap(inner.mu_A, inner.mu_B, random_semi_orthogonal(d_B, d_A, seed + s), inner.s))
            rand.append(test_swap(m_r.apply(K_test))["acc"])
        rng = np.random.default_rng(seed)  # shuffled correspondences, as pkt.maps.fit_shuffled_procrustes
        perm = rng.permutation(len(train))
        fa_shuf = ZscoreFactor.build(pair.keys("A", train, lA)[perm], "cuda")
        shuf = test_swap(fit_zscore_procrustes(fa_shuf, fac_B[lB], cs).apply(K_test))["acc"]
        mean_acc = test_swap(np.tile(m_star.mu_B, (len(test_pairs), 1)))["acc"]
        no_swap = run_swap(model, tok, test, test_pairs, None, layer_B=lB, batch_size=bs, max_new_tokens=mnt)["acc"]
        best_control = max(max(rand), shuf, mean_acc, no_swap)
        summary["controls"] = {"random_rotation_per_seed": rand, "random_rotation_max": max(rand), "shuffled": shuf,
                               "recipient_mean": mean_acc, "no_swap": no_swap, "best_control_acc": best_control}
        # per-pair criteria with this map's transfer and controls, and the saved self-swap reference (map-free)
        summary["criteria_reg2_form"] = replication_criteria(test_ci["mean"], best_control, m2s["self_swap_reference_test"])
        print(f"controls: {summary['controls']}")
        if max(rand) >= 0.03:
            summary["STOP"] = f"random-rotation control reaches {max(rand):.1%}"
            run.finish(summary)
            raise SystemExit(3)
    run.finish(summary)
    print(f"{name} map={args.map}: selected ({lA},{lB}) val {summary['selected']['val_acc']:.3f} test {test_ci['mean']:.3f} "
          f"[{test_ci['lo']:.3f}, {test_ci['hi']:.3f}]; Milestone 2 primary: test {m2s['selected']['test']['mean']:.3f}")


if __name__ == "__main__":
    main()
