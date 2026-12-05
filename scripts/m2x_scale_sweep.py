#!/usr/bin/env python
"""Block G (exploratory, after Milestone 2), step 2: the Milestone 2 validation sweep of one directed pair under
the two scale variants of the span-restricted map (pkt.scale), then test and every control at the cell each
surface selects.

  A  outlier-excluded: training keys with norm > 5 x the layer's median, on either side, dropped from the means,
     the rotation and the Frobenius scale.
  B  scale only: span-restricted means and rotation, s = median ‖z_B − μ_B‖ / median ‖z_A − μ_A‖.

Facts, splits, pairing, prompts, swap position, full-depth grids, decoding and seed are step 04's
(configs/m2_sweep.yaml). Two things differ from the Block F span sweep, both on the validation grid only:
  - stacked batches: in a cell, the maps that need a run are evaluated in one generate call that holds each
    standard batch of 64 prompts once per map (pkt.scale.stacked_order), so every prompt is padded as in the
    standard batch. --no-stack evaluates each map on its own.
  - reuse: in a cell where variant A excludes no training key it is the span-restricted map, and the per-fact
    outcomes of that cell are copied from the saved Block F span sweep (column `source` = "span_sweep").
Both are checked at the selected cell: validation is re-run there with the standard batch of 64 and the per-fact
agreement with the grid's outcomes is saved. Test transfer and all controls use the standard run (batch 64).

Controls at the selected cell, on test, per variant: random semi-orthogonal map with the variant's means and scale
(5 seeds); the variant fitted on shuffled training correspondences (donor rows permuted, then the variant's own
fitting rule); the recipient mean (the variant's μ_B); no swap. Criteria: Registration 2's per-pair form with the
saved self-swap reference (map-free). Exit code 3 if a random-map control reaches 3% (after everything is saved).

Outputs in <out-root>/<A_outlier_excluded|B_median_scale>/<donor>__to__<recipient>/: val_grid.parquet (with the
scale of every cell), val_outcomes.parquet, test_outcomes.parquet, summary.json, config.yaml, meta.json.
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
from pkt import scale  # noqa: E402
from pkt.evaluate import depth_fraction, layer_grid, load_pair, replication_criteria, run_swap, select_best_cell, starts_with_answer  # noqa: E402
from pkt.maps import random_rotation_map  # noqa: E402
from pkt.models import load_model_and_tokenizer  # noqa: E402
from pkt.patching import PatchSpec, greedy_generate  # noqa: E402
from pkt.pipeline import load_sweep, pair_splits, pairings  # noqa: E402
from pkt.run import load_yaml, resolve_model, start_run  # noqa: E402
from pkt.stats import bootstrap_ci  # noqa: E402
from pkt.surfaces import p5_delta, peak_centroid  # noqa: E402

LABEL = "exploratory (after Milestone 2)"


def run_swap_stacked(model, tok, facts, pairs, values_list, layer_B: int, batch_size: int, max_new_tokens: int) -> list[np.ndarray]:
    """run_swap for several value sets on the same pairs, one generate call per standard batch holding it once per
    value set. Returns one bool success array [n_pairs] per value set."""
    k, n = len(values_list), len(pairs)
    order = scale.stacked_order(n, k, batch_size)
    rec = facts.iloc[[r for _, r in pairs]]
    prompts, starts, ends = rec["prompt"].tolist(), rec["subj_start"].tolist(), rec["subj_end"].tolist()
    answers = facts.iloc[[d for d, _ in pairs]]["object"].tolist()
    vals = np.stack([np.asarray(values_list[v])[r] for v, r in order]).astype(np.float32)
    spec = PatchSpec(layer=layer_B, spans=[(starts[r], ends[r]) for _, r in order], values=torch.from_numpy(vals))
    conts = greedy_generate(model, tok, [prompts[r] for _, r in order], max_new_tokens=max_new_tokens,
                            batch_size=k * batch_size, patch=spec)
    per = scale.unstack(conts, order, n, k)
    return [np.array([starts_with_answer(c, a) for c, a in zip(cs, answers)], dtype=bool) for cs in per]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m2_sweep.yaml")
    ap.add_argument("--donor", required=True)
    ap.add_argument("--recipient", required=True)
    ap.add_argument("--out-root", default="results/m2x/scale")
    ap.add_argument("--span-root", default="results/m2x/span_sweep")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-stack", action="store_true")
    ap.add_argument("--max-cells", type=int, default=None, help="smoke tests only")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    seed, bs, mnt, n_boot = int(cfg["seed"]), int(cfg["batch_size"]), int(cfg["max_new_tokens"]), int(cfg["n_boot"])
    name = f"{args.donor}__to__{args.recipient}"
    runs = {v: start_run(os.path.join(args.out_root, d, name),
                         {**cfg, "step": "m2x_scale_sweep", "label": LABEL, "variant": v, "variant_dir": d,
                          "outlier_factor": scale.OUTLIER_FACTOR, "stacked_batches": not args.no_stack,
                          "span_root": args.span_root, "donor": args.donor, "recipient": args.recipient},
                         seed=seed, force=args.resume) for v, d in scale.VARIANTS.items()}
    m2 = load_sweep(os.path.join(cfg["out_root"], name))
    span_dir = os.path.join(args.span_root, name)
    span_summary = pd.read_json(os.path.join(span_dir, "summary.json"), typ="series").to_dict()
    span_out = pd.read_parquet(os.path.join(span_dir, "val_outcomes.parquet"))
    span_by_cell = {k: g.sort_values("pair_idx")["success"].to_numpy(dtype=bool)
                    for k, g in span_out.groupby(["layer_A", "layer_B"])}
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
    for r in runs.values():
        r.record_runtime(model, tok, batch_size=bs)
    print(f"{name}: train {len(train)}, val pairs {len(val_pairs)}, test pairs {len(test_pairs)}, {len(cells)} cells", flush=True)

    fitter = scale.VariantFitter(lambda l: pair.keys("A", train, l), lambda l: pair.keys("B", train, l), device="cuda")
    K_val: dict[int, np.ndarray] = {}

    # ---- validation grid, both variants ------------------------------------------------------------------------
    done = {v: {} for v in runs}
    frames = {v: [] for v in runs}
    for v, run in runs.items():
        gp, op = run.path("val_grid.parquet"), run.path("val_outcomes.parquet")
        if args.resume and os.path.exists(gp):
            for r in pd.read_parquet(gp).to_dict("records"):
                done[v][(int(r["layer_A"]), int(r["layer_B"]))] = r
            prev = pd.read_parquet(op)
            if set(map(tuple, prev[["layer_A", "layer_B"]].drop_duplicates().to_numpy().tolist())) != set(done[v]):
                raise SystemExit(f"variant {v}: val_grid.parquet and val_outcomes.parquet disagree; cannot resume")
            frames[v].append(prev)
    if set(done["A"]) != set(done["B"]):
        raise SystemExit("the two variants hold different cells; cannot resume")
    if done["A"]:
        print(f"resuming: {len(done['A'])} cells done", flush=True)

    def save() -> None:
        for v, run in runs.items():
            pd.DataFrame(list(done[v].values())).to_parquet(run.path("val_grid.parquet"), index=False)
            pd.concat(frames[v], ignore_index=True).to_parquet(run.path("val_outcomes.parquet"), index=False)

    t0 = time.time()
    todo = [c for c in cells if c not in done["A"]]
    for n, (lA, lB) in enumerate(todo):
        mA, iA = fitter.fit("A", lA, lB)
        mB, iB = fitter.fit("B", lA, lB)
        if lA not in K_val:
            K_val[lA] = pair.keys("A", val, lA)[val_d]
        succ: dict[str, np.ndarray] = {}
        source = {"A": "run", "B": "run"}
        need = ["B"]
        if iA["same_as_span_restricted"] and (lA, lB) in span_by_cell:
            succ["A"], source["A"] = span_by_cell[(lA, lB)], "span_sweep"
            if len(succ["A"]) != len(val_pairs):
                raise RuntimeError(f"{name} cell ({lA},{lB}): the saved span sweep holds {len(succ['A'])} validation pairs")
        else:
            need = ["A", "B"]
        maps = {"A": mA, "B": mB}
        if args.no_stack or len(need) == 1:
            for v in need:
                succ[v] = run_swap(model, tok, val, val_pairs, maps[v].apply(K_val[lA]), layer_B=lB, batch_size=bs,
                                   max_new_tokens=mnt)["successes"]
        else:
            out = run_swap_stacked(model, tok, val, val_pairs, [maps[v].apply(K_val[lA]) for v in need], lB, bs, mnt)
            succ.update(dict(zip(need, out)))
        for v, info in (("A", iA), ("B", iB)):
            row = {"layer_A": lA, "layer_B": lB, "acc": float(succ[v].mean()), "n": int(len(succ[v])),
                   "s": float(maps[v].s), "source": source[v], "span_rank": int(info["rank"])}
            if v == "A":
                row.update(n_excluded=info["n_excluded"], n_train_kept=info["n_train_kept"])
            else:
                row.update(s_frobenius=info["s_frobenius"])
            done[v][(lA, lB)] = row
            frames[v].append(pd.DataFrame({"layer_A": lA, "layer_B": lB, "pair_idx": np.arange(len(succ[v])), "success": succ[v]}))
        if (n + 1) % 20 == 0 or n + 1 == len(todo):
            save()
            print(f"  cell {n + 1}/{len(todo)} (ℓA={lA}, ℓB={lB}) val acc A {succ['A'].mean():.3f} [{source['A']}] "
                  f"B {succ['B'].mean():.3f}  {time.time() - t0:.0f}s", flush=True)
    sweep_seconds = time.time() - t0

    # ---- per variant: selected cell, test, controls, criteria, peak and Δ --------------------------------------
    m2s = m2["summary"]
    stop = []
    for v, run in runs.items():
        g = pd.DataFrame(list(done[v].values()))
        outcomes = pd.concat(frames[v], ignore_index=True)
        lA, lB = select_best_cell(g)
        m_star, info = fitter.fit(v, lA, lB)
        m_span, _ = fitter.fit("span", lA, lB)
        K_test = pair.keys("A", test, lA)[test_d]

        def test_swap(values) -> dict:
            return run_swap(model, tok, test, test_pairs, values, layer_B=lB, batch_size=bs, max_new_tokens=mnt)

        # check of the grid's value at the selected cell with the standard run (stacking / reuse)
        if lA not in K_val:
            K_val[lA] = pair.keys("A", val, lA)[val_d]
        fresh = run_swap(model, tok, val, val_pairs, m_star.apply(K_val[lA]), layer_B=lB, batch_size=bs, max_new_tokens=mnt)
        grid_succ = outcomes[(outcomes.layer_A == lA) & (outcomes.layer_B == lB)].sort_values("pair_idx")["success"].to_numpy(dtype=bool)
        row = done[v][(lA, lB)]
        val_check = {"grid_source": row["source"], "grid_val_acc": row["acc"], "standard_run_val_acc": fresh["acc"],
                     "per_fact_agreement": float((fresh["successes"] == grid_succ).mean())}

        r = test_swap(m_star.apply(K_test))
        pd.DataFrame({"donor_fact_id": r["donor_fact_id"], "recipient_fact_id": r["recipient_fact_id"],
                      "continuation": r["continuations"], "success": r["successes"]}).to_parquet(run.path("test_outcomes.parquet"), index=False)
        test_ci = bootstrap_ci(r["successes"], n_boot=n_boot, seed=seed)

        rand = [test_swap(random_rotation_map(m_star, seed=seed + s).apply(K_test))["acc"] for s in range(int(cfg["n_random_seeds"]))]
        perm = np.random.default_rng(seed).permutation(len(train))  # as pkt.maps.fit_shuffled_procrustes
        KA_tr, KB_tr = pair.keys("A", train, lA), pair.keys("B", train, lB)
        fit_ref = scale.fit_outlier_excluded if v == "A" else scale.fit_scale_only
        m_shuf, _ = fit_ref(KA_tr[perm], KB_tr, device="cuda")
        shuf = test_swap(m_shuf.apply(K_test))["acc"]
        mean_acc = test_swap(np.tile(m_star.mu_B, (len(test_pairs), 1)))["acc"]
        no_swap = run_swap(model, tok, test, test_pairs, None, layer_B=lB, batch_size=bs, max_new_tokens=mnt)["acc"]
        best_control = max(max(rand), shuf, mean_acc, no_swap)
        controls = {"random_map_per_seed": rand, "random_map_max": max(rand), "shuffled": shuf, "recipient_mean": mean_acc,
                    "no_swap": no_swap, "best_control_acc": best_control}

        # how large the mapped test keys arrive, in units of the recipient's median training key (same layer)
        med_B = float(np.median(np.linalg.norm(KB_tr, axis=1)))
        med_cB = scale.median_centered_norm(KB_tr[~scale.outlier_keys(KB_tr)])
        def arrive(m) -> dict:
            Z = m.apply(K_test)
            return {"median_norm_over_recipient_median_norm": float(np.median(np.linalg.norm(Z, axis=1)) / med_B),
                    "median_centered_norm_over_recipient_median": float(np.median(np.linalg.norm(Z - m.mu_B, axis=1)) / med_cB),
                    "mu_B_norm_over_recipient_median_norm": float(np.linalg.norm(m.mu_B) / med_B), "s": float(m.s)}
        surf = g[["layer_A", "layer_B", "acc"]].rename(columns={"acc": "value"})
        excluded_ids = train["fact_id"].to_numpy()[info["excluded_rows"]].tolist() if v == "A" else None
        summary = {
            "donor": args.donor, "recipient": args.recipient, "variant": v, "variant_dir": scale.VARIANTS[v], "label": LABEL,
            "n_train": len(train), "n_val_pairs": len(val_pairs), "n_test_pairs": len(test_pairs), "n_cells": len(cells),
            "n_layers_A": pair.n_layers_A, "n_layers_B": pair.n_layers_B,
            "n_cells_reused_from_span_sweep": int((g["source"] == "span_sweep").sum()),
            "selected": {"layer_A": lA, "layer_B": lB, "depth_A": depth_fraction(lA, pair.n_layers_A),
                         "depth_B": depth_fraction(lB, pair.n_layers_B), "val_acc": float(row["acc"]), "test": test_ci},
            "selected_cell_validation_check": val_check,
            "map_at_selected": {"s": float(m_star.s), "s_span_restricted_frobenius": float(m_span.s), "span_rank": int(info["rank"]),
                                **({"n_excluded": info["n_excluded"], "n_train_kept": info["n_train_kept"],
                                    "excluded_fact_ids": excluded_ids} if v == "A" else {}),
                                "arrival_this_variant": arrive(m_star), "arrival_span_restricted": arrive(m_span),
                                "note": "arrival = mapped test keys relative to the recipient's training keys at the "
                                        "selected layer: median norm over the median training-key norm; median centered "
                                        "norm (around the map's own μ_B) over the median centered norm of the recipient's "
                                        "non-outlier training keys; norm of μ_B over the median training-key norm"},
            "controls": controls,
            "self_swap_reference_test": m2s["self_swap_reference_test"],
            "criteria_reg2_form": replication_criteria(test_ci["mean"], best_control, m2s["self_swap_reference_test"]),
            "peak": peak_centroid(surf, pair.n_layers_A, pair.n_layers_B),
            "delta": p5_delta(outcomes, pair.n_layers_A, pair.n_layers_B, n_boot=n_boot, seed=seed),
            "m2_primary": {"selected": [m2s["selected"]["layer_A"], m2s["selected"]["layer_B"]],
                           "val_acc": m2s["selected"]["val_acc"], "test": m2s["selected"]["test"]["mean"],
                           "span_restricted_test_at_m2_cell": m2s["exploratory_span_restricted_test_acc"],
                           "best_control_acc": m2s["best_control_acc"], "criteria_pass": m2s["replication_reg2"]["pass"]},
            "span_sweep": {"selected": [span_summary["selected"]["layer_A"], span_summary["selected"]["layer_B"]],
                           "val_acc": span_summary["selected"]["val_acc"], "test": span_summary["selected"]["test"]["mean"]},
            "sweep_seconds_both_variants": round(sweep_seconds, 1),
        }
        if max(rand) >= 0.03:
            summary["STOP"] = f"random-map control reaches {max(rand):.1%}"
            stop.append(v)
        run.finish(summary)
        print(f"{name} variant {v}: selected ({lA},{lB}) val {row['acc']:.3f} test {test_ci['mean']:.3f} "
              f"[{test_ci['lo']:.3f}, {test_ci['hi']:.3f}]  s {m_star.s:.3f} (span {m_span.s:.3f})  controls {controls}  "
              f"criteria {summary['criteria_reg2_form']['pass']}  val check {val_check}", flush=True)
    if stop:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
