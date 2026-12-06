#!/usr/bin/env python
"""Milestone 3, step 04 (Registration 3, Section 4): the validation sweep of one directed pair under map A (primary)
and map F over the same full-depth grid, then test, the self-swap reference, every control and the reported-only
quantities.

  A  training facts whose key norm is above 5 x the layer's median, on the donor side or on the recipient side,
     are dropped from the means, the rotation and the Frobenius scale (pkt.scale, commit 53f163a); every fact is
     then mapped with these means, rotation and scale.
  F  the same span-restricted map with no fact dropped.

Facts, splits, pairing, prompts, swap position, grid rule, decoding and seed are step 04's (scripts/04_sweep.py).
Every validation cell, test run and control is one standard run (pkt.evaluate.run_swap, batch 64); there are no
stacked batches. In a cell where map A drops no fact, A and F are the same map (the same object from
pkt.scale.VariantFitter), so the cell is run once and its per-fact outcomes are stored for both (column
`same_map`).

Per map: validation-selected cell (ties to the lowest layers) and test transfer there with a bootstrap CI.
Under map A, at its selected cell, on test:
  - controls: random semi-orthogonal map with A's means and scale (5 seeds); A's fitting rule on shuffled training
    correspondences, with A's means and scale (pkt.m3.fit_shuffled_map_A); the recipient mean (A's mu_B); no swap;
  - noise floor: the test run repeated at batch size 1 (flag above 2% of outcomes changed);
  - reported only: Registration 2's seeded-completion map (all training facts, completion seed 0, GPU);
  - H3: map A's test transfer at the template-selected cell (pkt.m3.template_cell on the frozen T).
Map-free: the self-swap reference (validation over the recipient grid, test at the best layer and at A's layer) and
the within-relation chance rate without replacement (pkt.evaluate.same_relation_chance_rate).
Per-pair criteria (Registration 3): test transfer under A > 0, >= 10 x best control, >= 0.5 x self-swap reference.

Stop rules of Block H (after everything is saved): exit code 3 if a random-map control reaches 3%; exit code 4 if
the self-swap reference is under 10% at every recipient layer (checked first, before the grid).

Outputs in <out_root>/<A_outlier_excluded|F_span_frobenius>/<donor>__to__<recipient>/: val_grid.parquet,
val_outcomes.parquet, test_outcomes.parquet, selected.json, summary.json, config.yaml, meta.json; under A also
val_pairs.parquet, self_swap.json, controls.json, noise_floor.json, seeded_completion.json, template_cell.json.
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
from pkt import m3, scale  # noqa: E402
from pkt.evaluate import (  # noqa: E402
    depth_fraction, layer_grid, load_pair, pipeline_stop_reasons, replication_criteria, run_swap,
    same_relation_chance_rate, select_best_cell,
)
from pkt.maps import fit_procrustes, random_rotation_map  # noqa: E402
from pkt.models import load_model_and_tokenizer  # noqa: E402
from pkt.pipeline import pair_splits, pairings  # noqa: E402
from pkt.run import load_yaml, resolve_model, start_run  # noqa: E402
from pkt.stats import bootstrap_ci, flip_share  # noqa: E402
from pkt.surfaces import p5_delta, peak_centroid  # noqa: E402

FIT_NAME = {"A": "A", "F": "span"}  # map -> pkt.scale.VariantFitter variant


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m3_sweep.yaml")
    ap.add_argument("--donor", required=True)
    ap.add_argument("--recipient", required=True)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--cache-root", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-cells", type=int, default=None, help="smoke tests only")
    ap.add_argument("--hf-id", default=None, help="smoke tests only: override the recipient's Hugging Face id")
    ap.add_argument("--device", default="cuda", help="smoke tests only: every Milestone 3 run uses cuda")
    ap.add_argument("--ignore-stop-rules", action="store_true", help="smoke tests only (a random tiny model transfers nothing)")
    args = ap.parse_args()
    if args.donor == args.recipient:
        raise SystemExit("donor and recipient must differ")

    cfg = load_yaml(args.config)
    seed, bs, mnt, n_boot = int(cfg["seed"]), int(cfg["batch_size"]), int(cfg["max_new_tokens"]), int(cfg["n_boot"])
    if float(cfg["outlier_factor"]) != scale.OUTLIER_FACTOR:
        raise SystemExit(f"outlier_factor must be {scale.OUTLIER_FACTOR} (Registration 3)")
    out_root, cache_root = args.out_root or cfg["out_root"], args.cache_root or cfg["cache_root"]
    name = f"{args.donor}__to__{args.recipient}"
    entry = resolve_model("configs/models.yaml", args.recipient)
    runs = {v: start_run(os.path.join(out_root, d, name),
                         {**cfg, "step": "m3_sweep", "map": v, "map_dir": d, "donor": args.donor, "recipient": args.recipient,
                          "recipient_hf_id": args.hf_id or entry["hf_id"], "max_cells": args.max_cells,
                          "device": args.device, "ignore_stop_rules": args.ignore_stop_rules},
                         seed=seed, force=args.resume) for v, d in m3.MAP_DIRS.items()}
    rA = runs["A"]

    # ---- data (as scripts/04_sweep.py) ---------------------------------------------------------------------------
    pair = load_pair(cache_root, args.donor, args.recipient, os.path.join(cfg["facts_run"], "facts.parquet"))
    sizes = pair.split_sizes()
    train, val, test = pair_splits(pair, int(cfg["train_cap"]), seed)
    val_pairs, test_pairs = pairings(val, test, seed)
    val_d, test_d = [d for d, _ in val_pairs], [d for d, _ in test_pairs]
    grid_A, grid_B = layer_grid(pair.n_layers_A, float(cfg["max_depth"])), layer_grid(pair.n_layers_B, float(cfg["max_depth"]))
    cells = [(a, b) for b in grid_B for a in grid_A]
    if args.max_cells:
        cells = cells[: args.max_cells]
        grid_B = sorted({b for _, b in cells})
    print(f"{name}: shared facts {sizes}, train {len(train)}, val pairs {len(val_pairs)}, test pairs {len(test_pairs)}, "
          f"grid {len(grid_A)}x{len(grid_B)} = {len(cells)} cells", flush=True)
    if sizes["test"] < 200:
        print("NOTE: fewer than 200 test facts; the included-pairs rule leaves this pair out of H1-H5", flush=True)
    pd.DataFrame({"pair_idx": range(len(val_pairs)), "donor_fact_id": val.iloc[val_d]["fact_id"].tolist(),
                  "recipient_fact_id": val.iloc[[r for _, r in val_pairs]]["fact_id"].tolist()}
                 ).to_parquet(rA.path("val_pairs.parquet"), index=False)

    # ---- model ---------------------------------------------------------------------------------------------------
    model, tok = load_model_and_tokenizer(args.hf_id or entry["hf_id"], device=args.device,
                                          dtype=torch.bfloat16 if args.device != "cpu" else torch.float32,
                                          attn_implementation=entry.get("attn_implementation"))
    for r in runs.values():
        r.record_runtime(model, tok, batch_size=bs)
        r.update_meta("maps", {"code_path": f"pkt.scale.VariantFitter (torch float64 QR per layer on {args.device}, n x n SVD on the CPU)",
                               "torch_cuda": torch.version.cuda, "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS")})

    def swap(facts, pairs, values, layer_B: int, batch_size: int = bs) -> dict:
        return run_swap(model, tok, facts, pairs, values, layer_B=layer_B, batch_size=batch_size, max_new_tokens=mnt)

    # ---- self-swap reference (map-free): recipient's own key for s into its prompt for s' ------------------------------
    t_self = time.time()
    self_val = {lB: swap(val, val_pairs, pair.keys("B", val, lB)[val_d], lB)["acc"] for lB in grid_B}
    lB_self = max(grid_B, key=lambda l: (self_val[l], -l))
    self_best = swap(test, test_pairs, pair.keys("B", test, lB_self)[test_d], lB_self)
    self_swap = {"val_by_layer_B": {str(k): v for k, v in self_val.items()}, "best_layer_B": lB_self,
                 "test_at_best_layer": bootstrap_ci(self_best["successes"], n_boot=n_boot, seed=seed),
                 "seconds": round(time.time() - t_self, 1)}
    rA.write_json("self_swap.json", self_swap)
    print(f"self-swap: best ℓB={lB_self} (val {self_val[lB_self]:.3f}), test {self_swap['test_at_best_layer']['mean']:.3f}", flush=True)
    if max(self_val.values()) < 0.10 and not args.ignore_stop_rules:
        rA.finish({"donor": args.donor, "recipient": args.recipient, "STOP": "self-swap is under 10% at every recipient layer",
                   "self_swap": self_swap})
        raise SystemExit(4)

    # ---- validation grid, both maps (resumable) ----------------------------------------------------------------
    fitter = scale.VariantFitter(lambda l: pair.keys("A", train, l), lambda l: pair.keys("B", train, l), device=args.device)
    K_val: dict[int, np.ndarray] = {}
    done = {v: {} for v in runs}
    frames = {v: [] for v in runs}
    for v, run in runs.items():
        gp, op = run.path("val_grid.parquet"), run.path("val_outcomes.parquet")
        if args.resume and os.path.exists(gp):
            for r in pd.read_parquet(gp).to_dict("records"):
                done[v][(int(r["layer_A"]), int(r["layer_B"]))] = r
            prev = pd.read_parquet(op)
            if set(map(tuple, prev[["layer_A", "layer_B"]].drop_duplicates().to_numpy().tolist())) != set(done[v]):
                raise SystemExit(f"map {v}: val_grid.parquet and val_outcomes.parquet disagree; cannot resume")
            frames[v].append(prev)
    if set(done["A"]) != set(done["F"]):
        raise SystemExit("the two maps hold different cells; cannot resume")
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
        mF, iF = fitter.fit("span", lA, lB)
        if lA not in K_val:
            K_val[lA] = pair.keys("A", val, lA)[val_d]
        same = bool(iA["same_as_span_restricted"])
        if same and mA is not mF:
            raise RuntimeError("map A drops no fact but is not the span-restricted map object")
        succ = {"A": swap(val, val_pairs, mA.apply(K_val[lA]), lB)["successes"]}
        succ["F"] = succ["A"] if same else swap(val, val_pairs, mF.apply(K_val[lA]), lB)["successes"]
        for v, m, info in (("A", mA, iA), ("F", mF, iF)):
            done[v][(lA, lB)] = {"layer_A": lA, "layer_B": lB, "acc": float(succ[v].mean()), "n": int(len(succ[v])), "s": float(m.s),
                                 "span_rank": int(info["rank"]), "same_map": same, "n_excluded": int(iA["n_excluded"]),
                                 "n_train_kept": int(iA["n_train_kept"]) if v == "A" else len(train)}
            frames[v].append(pd.DataFrame({"layer_A": lA, "layer_B": lB, "pair_idx": np.arange(len(succ[v])), "success": succ[v]}))
        if (n + 1) % 20 == 0 or n + 1 == len(todo):
            save()
            print(f"  cell {n + 1}/{len(todo)} (ℓA={lA}, ℓB={lB}) val acc A {succ['A'].mean():.3f} F {succ['F'].mean():.3f} "
                  f"(excluded {iA['n_excluded']})  {time.time() - t0:.0f}s", flush=True)
    sweep_seconds = time.time() - t0

    # ---- per map: selected cell and test ------------------------------------------------------------------------------
    chance = same_relation_chance_rate(pair.table)
    sel, test_res, maps_star, infos = {}, {}, {}, {}
    for v, run in runs.items():
        g = pd.DataFrame(list(done[v].values()))
        lA, lB = select_best_cell(g)
        m_star, info = fitter.fit(FIT_NAME[v], lA, lB)
        r = swap(test, test_pairs, m_star.apply(pair.keys("A", test, lA)[test_d]), lB)
        pd.DataFrame({"donor_fact_id": r["donor_fact_id"], "recipient_fact_id": r["recipient_fact_id"],
                      "continuation": r["continuations"], "success": r["successes"]}).to_parquet(run.path("test_outcomes.parquet"), index=False)
        sel[v] = {"layer_A": lA, "layer_B": lB, "depth_A": depth_fraction(lA, pair.n_layers_A), "depth_B": depth_fraction(lB, pair.n_layers_B),
                  "val_acc": float(done[v][(lA, lB)]["acc"]), "test": bootstrap_ci(r["successes"], n_boot=n_boot, seed=seed), "scale": float(m_star.s)}
        run.write_json("selected.json", sel[v])
        test_res[v], maps_star[v], infos[v] = r, m_star, info
        print(f"map {v}: selected ({lA},{lB}) val {sel[v]['val_acc']:.3f} test {sel[v]['test']['mean']:.3f} "
              f"[{sel[v]['test']['lo']:.3f}, {sel[v]['test']['hi']:.3f}] s {m_star.s:.4g}", flush=True)

    # ---- map A at its selected cell: controls, noise floor, seeded completion, self-swap at that layer ----------------
    lA, lB = sel["A"]["layer_A"], sel["A"]["layer_B"]
    mA, K_test = maps_star["A"], pair.keys("A", test, sel["A"]["layer_A"])[test_d]
    KA_tr, KB_tr = pair.keys("A", train, lA), pair.keys("B", train, lB)

    def ci(values, layer_B: int = lB) -> dict:
        return bootstrap_ci(swap(test, test_pairs, values, layer_B)["successes"], n_boot=n_boot, seed=seed)

    rand = [ci(random_rotation_map(mA, seed=seed + s).apply(K_test)) for s in range(int(cfg["n_random_seeds"]))]
    m_shuf, shuf_info = m3.fit_shuffled_map_A(KA_tr, KB_tr, mA, seed=seed, device=args.device)
    controls = {"random_rotation": {"per_seed": rand, "mean_acc": float(np.mean([c["mean"] for c in rand])),
                                    "max_acc": float(max(c["mean"] for c in rand))},
                "shuffled_procrustes": {**ci(m_shuf.apply(K_test)), "n_train_kept": shuf_info["n_train_kept"]},
                "recipient_mean": ci(np.tile(mA.mu_B, (len(test_pairs), 1))),
                "no_swap": ci(None)}
    best_control = max(controls["random_rotation"]["max_acc"], controls["shuffled_procrustes"]["mean"],
                       controls["recipient_mean"]["mean"], controls["no_swap"]["mean"])
    controls["best_control_acc"] = best_control
    controls["same_relation_chance_rate"] = chance
    controls["note"] = "random map and shuffled correspondences carry map A's means and scale; recipient mean = map A's mu_B"
    rA.write_json("controls.json", controls)

    alt = swap(test, test_pairs, mA.apply(K_test), lB, batch_size=int(cfg["noise_batch_size"]))
    noise = {**flip_share(test_res["A"]["successes"], alt["successes"]), "batch_size_main": bs,
             "batch_size_alt": int(cfg["noise_batch_size"]), "acc_main": test_res["A"]["acc"], "acc_alt": alt["acc"]}
    noise["flagged_over_2pct"] = bool(noise["flip_share"] > 0.02)
    rA.write_json("noise_floor.json", noise)

    m_seeded = fit_procrustes(KA_tr, KB_tr, method="span", device=args.device, completion_seed=int(cfg["completion_seed"]))
    seeded = {"reported_only": True, "map": "Registration 2 primary map: all training facts, seeded completion off the training span",
              "completion_seed": int(cfg["completion_seed"]), "device": args.device, "layer_A": lA, "layer_B": lB,
              "test": ci(m_seeded.apply(K_test)), "s": float(m_seeded.s)}
    rA.write_json("seeded_completion.json", seeded)

    # ---- H3: map A on test at the template-selected cell (T is frozen; the cell depends on T and the grid only) -----
    T = m3.load_template(cfg["template"])
    T_sha = m3.template_sha256(T)
    if T_sha != cfg["template_sha256"]:
        raise SystemExit(f"template sha256 {T_sha} differs from the configured {cfg['template_sha256']}")
    tA, tB = m3.template_cell(m3.template_surface(T, pair.n_layers_A, pair.n_layers_B, grid_A, grid_B))
    if (tA, tB) == (lA, lB):
        t_succ, t_reused = test_res["A"]["successes"], True
    else:
        m_t, _ = fitter.fit("A", tA, tB)
        t_succ, t_reused = swap(test, test_pairs, m_t.apply(pair.keys("A", test, tA)[test_d]), tB)["successes"], False
    template = {"template_sha256": T_sha, "layer_A": tA, "layer_B": tB, "depth_A": depth_fraction(tA, pair.n_layers_A),
                "depth_B": depth_fraction(tB, pair.n_layers_B), "val_acc": float(done["A"][(tA, tB)]["acc"]) if (tA, tB) in done["A"] else None,
                "test": bootstrap_ci(t_succ, n_boot=n_boot, seed=seed), "same_cell_as_validation_selected": t_reused,
                "note": "map A; when the template cell is the validation-selected cell its test outcomes are reused"}
    rA.write_json("template_cell.json", template)
    pd.DataFrame({"donor_fact_id": test_res["A"]["donor_fact_id"], "success": t_succ}).to_parquet(rA.path("template_cell_test_outcomes.parquet"), index=False)

    self_swap["test_at_selected_layer"] = bootstrap_ci(
        swap(test, test_pairs, pair.keys("B", test, lB)[test_d], lB)["successes"], n_boot=n_boot, seed=seed)
    rA.write_json("self_swap.json", self_swap)
    self_ref = self_swap["test_at_best_layer"]["mean"]

    # ---- summaries -----------------------------------------------------------------------------------------------
    common = {"donor": args.donor, "recipient": args.recipient, "label": cfg["label"], "shared_facts": sizes,
              "n_train_used": len(train), "n_val_pairs": len(val_pairs), "n_test_pairs": len(test_pairs),
              "grid_A": grid_A, "grid_B": grid_B, "n_cells": len(cells), "n_layers_A": pair.n_layers_A, "n_layers_B": pair.n_layers_B,
              "self_swap_reference_test": self_ref, "same_relation_chance_rate": chance["rate"],
              "sweep_seconds_both_maps": round(sweep_seconds, 1), "device": args.device}
    stop = pipeline_stop_reasons(controls, self_swap)
    for v, run in runs.items():
        g = pd.DataFrame(list(done[v].values()))
        outcomes = pd.concat(frames[v], ignore_index=True)
        surf = g[["layer_A", "layer_B", "acc"]].rename(columns={"acc": "value"})
        summary = {**common, "map": v, "map_dir": m3.MAP_DIRS[v], "selected": sel[v],
                   "map_at_selected": {"s": float(maps_star[v].s), "span_rank": int(infos[v]["rank"]),
                                       **({"n_excluded": infos[v]["n_excluded"], "n_train_kept": infos[v]["n_train_kept"],
                                           "excluded_fact_ids": train["fact_id"].to_numpy()[infos[v]["excluded_rows"]].tolist()} if v == "A" else {})},
                   "n_cells_same_map_as_other": int(g["same_map"].sum()),
                   "n_cells_with_excluded_keys": int((g["n_excluded"] > 0).sum()),
                   "peak": peak_centroid(surf, pair.n_layers_A, pair.n_layers_B),
                   "delta": p5_delta(outcomes, pair.n_layers_A, pair.n_layers_B, n_boot=n_boot, seed=seed)}
        if v == "A":
            summary.update({"best_control_acc": best_control,
                            "controls": {"random_map_per_seed": [c["mean"] for c in rand], "random_map_max": controls["random_rotation"]["max_acc"],
                                         "shuffled": controls["shuffled_procrustes"]["mean"], "recipient_mean": controls["recipient_mean"]["mean"],
                                         "no_swap": controls["no_swap"]["mean"]},
                            "criteria": replication_criteria(sel["A"]["test"]["mean"], best_control, self_ref),
                            "noise_floor": noise, "seeded_completion_test_at_A_cell": seeded["test"], "template_cell": template,
                            "map_F": {"selected": [sel["F"]["layer_A"], sel["F"]["layer_B"]], "val_acc": sel["F"]["val_acc"], "test": sel["F"]["test"]},
                            "flags": ([f"noise floor {noise['flip_share']:.1%} > 2%"] if noise["flagged_over_2pct"] else [])
                                     + (["fewer than 200 test facts"] if sizes["test"] < 200 else [])})
            if stop:
                summary["STOP"] = stop
        run.finish(summary)
    print(f"controls: random max {controls['random_rotation']['max_acc']:.3f}, shuffled {controls['shuffled_procrustes']['mean']:.3f}, "
          f"mean {controls['recipient_mean']['mean']:.3f}, no-swap {controls['no_swap']['mean']:.3f}; chance {chance['rate']:.4f}; "
          f"noise floor {noise['flip_share']:.1%}; seeded completion {seeded['test']['mean']:.3f}; self-swap {self_ref:.3f}", flush=True)
    print(f"per-pair criteria under map A: {replication_criteria(sel['A']['test']['mean'], best_control, self_ref)}", flush=True)
    if stop:
        print(f"STOP: {stop}", flush=True)
        if not args.ignore_stop_rules:
            raise SystemExit(3)


if __name__ == "__main__":
    main()
