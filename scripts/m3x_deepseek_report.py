#!/usr/bin/env python
"""Block I, step 3 (exploratory, after Milestone 3): DeepSeek with its configured start token, beside Milestone 3.

Reads saved runs only: Block H's (results/m3_recall, results/m3_sweep, cache/keys) and this step's
(results/m3x_deepseek_bos/{recall,keys,sweep,identity}, cache/keys_m3x_bos). For llama-3.1-8b -> deepseek-7b and
deepseek-7b -> llama-3.1-8b, under both tokenizations: DeepSeek recall, shared facts and test pairs, DeepSeek's
position-0 training facts, the facts map A drops at its selected cell, test transfer under maps A and F at their own
cells with CIs, the gain, delta and rho_T (Spearman of the frozen template T with map A's validation surface,
computed as in scripts/m3_cpu.py).

Output: results/m3x_deepseek_bos/compare/{compare.json, compare.csv, dropped.csv, compare.md}.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt import m3, m3x  # noqa: E402
from pkt.evaluate import load_pair  # noqa: E402
from pkt.pipeline import pair_splits, transfer_surface  # noqa: E402
from pkt.run import load_yaml, start_run  # noqa: E402
from pkt.scale import outlier_keys  # noqa: E402
from pkt.stats import spearman  # noqa: E402

LABEL = "exploratory (after Milestone 3)"
ROOT = "results/m3x_deepseek_bos"
PAIRS = ["llama-3.1-8b__to__deepseek-7b", "deepseek-7b__to__llama-3.1-8b"]
# tokenization -> (recall root, key cache, sweep root)
RUNS = {"default (no start token), Milestone 3": ("results/m3_recall", "cache/keys", "results/m3_sweep"),
        "start token prepended, Block I": (f"{ROOT}/recall", "cache/keys_m3x_bos", f"{ROOT}/sweep")}
FACTS = "results/m1_facts_v2/facts.parquet"


def rj(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def positions(cache_root: str, model: str) -> pd.DataFrame:
    d = os.path.join(cache_root, model)
    return pd.concat([pd.read_parquet(os.path.join(d, f))[["fact_id", "position"]]
                      for f in sorted(os.listdir(d)) if f.endswith(".index.parquet")], ignore_index=True)


def pos_of(facts: pd.DataFrame, pos: pd.DataFrame) -> np.ndarray:
    p = facts[["fact_id"]].merge(pos, on="fact_id", how="left", validate="one_to_one")["position"]
    if p.isna().any():
        raise RuntimeError("facts without a position in the key index")
    return p.to_numpy(dtype=np.int64)


if __name__ == "__main__":
    cfg = load_yaml("configs/m3x_bos_sweep.yaml")
    cap, seed = int(cfg["train_cap"]), int(cfg["seed"])
    run = start_run(f"{ROOT}/compare", {"step": "m3x_deepseek_report", "label": LABEL, "runs": {k: list(v) for k, v in RUNS.items()}, "pairs": PAIRS},
                    seed=seed, force=True)
    T = m3.load_template(cfg["template"])
    facts = pd.read_parquet(FACTS)
    primary_ids = set(facts.loc[facts["primary"], "fact_id"])
    recall, rows, drops = {}, [], []
    recalled_sets = {}
    for tokz, (recall_root, cache_root, sweep_root) in RUNS.items():
        rec = pd.read_parquet(os.path.join(recall_root, "deepseek-7b", "recall.parquet"))
        ids = set(rec.loc[rec["recalled"], "fact_id"]) & primary_ids
        recalled_sets[tokz] = ids
        pos_ds, pos_ll = positions(cache_root, "deepseek-7b"), positions(cache_root, "llama-3.1-8b")
        prim_pos = pos_ds[pos_ds["fact_id"].isin(ids)]
        recall[tokz] = {"n_primary": len(primary_ids), "n_recalled_primary": len(ids), "recall_pct": 100 * len(ids) / len(primary_ids),
                        "n_position_0_recalled_primary": int((prim_pos["position"] == 0).sum()), "min_position": int(prim_pos["position"].min())}
        for name in PAIRS:
            d, r = name.split("__to__")
            sA = rj(os.path.join(sweep_root, m3.MAP_DIRS["A"], name, "summary.json"))
            sF = rj(os.path.join(sweep_root, m3.MAP_DIRS["F"], name, "summary.json"))
            lA, lB = int(sA["selected"]["layer_A"]), int(sA["selected"]["layer_B"])
            gA = pd.read_parquet(os.path.join(sweep_root, m3.MAP_DIRS["A"], name, "val_grid.parquet"))
            gF = pd.read_parquet(os.path.join(sweep_root, m3.MAP_DIRS["F"], name, "val_grid.parquet"))
            tmpl = m3.template_surface(T, sA["n_layers_A"], sA["n_layers_B"], sA["grid_A"], sA["grid_B"])
            mg = tmpl.merge(transfer_surface(gA), on=["layer_A", "layer_B"], suffixes=("_t", "_s"))
            if len(mg) != len(gA):
                raise RuntimeError(f"{name}: template and surface cover different cells")
            pair = load_pair(cache_root, d, r, FACTS)
            train, _, _ = pair_splits(pair, cap, seed)
            pos = {"deepseek-7b": pos_ds, "llama-3.1-8b": pos_ll}
            pA, pB = pos_of(train, pos[d]), pos_of(train, pos[r])
            KA, KB = pair.keys("A", train, lA), pair.keys("B", train, lB)
            fA, fB, rA, rB = outlier_keys(KA), outlier_keys(KB), m3x.norm_ratios(KA), m3x.norm_ratios(KB)
            dropped = np.flatnonzero(fA | fB)
            if sorted(train["fact_id"].to_numpy()[dropped].tolist()) != sorted(sA["map_at_selected"]["excluded_fact_ids"]):
                raise RuntimeError(f"{name} ({tokz}): recomputed dropped facts differ from the sweep's")
            p_ds = pA if d == "deepseek-7b" else pB
            n_p0_drop = 0
            for i in dropped:
                p0 = bool((fA[i] and pA[i] == 0) or (fB[i] and pB[i] == 0))
                n_p0_drop += p0
                drops.append({"tokenization": tokz, "pair": name, "fact_id": train.iloc[i]["fact_id"], "subject": train.iloc[i]["subject"],
                              "relation": train.iloc[i]["relation"], "triggered_by": "both" if fA[i] and fB[i] else (d if fA[i] else r),
                              "position_donor": int(pA[i]), "position_recipient": int(pB[i]), "norm_ratio_donor": float(rA[i]),
                              "norm_ratio_recipient": float(rB[i]), "triggering_key_at_position_0": p0})
            cA = gA[(gA.layer_A == lA) & (gA.layer_B == lB)].iloc[0]
            cF = gF[(gF.layer_A == lA) & (gF.layer_B == lB)].iloc[0]
            tA, tF = sA["selected"]["test"], sF["selected"]["test"]
            rows.append({"tokenization": tokz, "pair": name, "shared_facts": int(sum(sA["shared_facts"].values())), "train_facts": int(sA["shared_facts"]["train"]),
                         "test_facts": int(sA["shared_facts"]["test"]), "test_pairs": int(sA["n_test_pairs"]), "val_pairs": int(sA["n_val_pairs"]),
                         "deepseek_position_0_train_facts": int((p_ds == 0).sum()), "n_dropped_by_A": int(len(dropped)), "n_dropped_position_0": int(n_p0_drop),
                         "A_cell": f"({lA}, {lB})", "A_val": 100 * sA["selected"]["val_acc"], "A_test": 100 * tA["mean"], "A_lo": 100 * tA["lo"], "A_hi": 100 * tA["hi"],
                         "F_cell": f"({sF['selected']['layer_A']}, {sF['selected']['layer_B']})", "F_val": 100 * sF["selected"]["val_acc"],
                         "F_test": 100 * tF["mean"], "F_lo": 100 * tF["lo"], "F_hi": 100 * tF["hi"],
                         "test_gain": 100 * (tA["mean"] - tF["mean"]), "val_gain_at_A_cell": 100 * (float(cA["acc"]) - float(cF["acc"])),
                         "n_cells_A_differs_from_F": int((~gA["same_map"]).sum()), "n_cells": int(len(gA)),
                         "delta": sA["delta"]["delta"], "delta_lo": sA["delta"]["lo"], "delta_hi": sA["delta"]["hi"],
                         "donor_peak_depth": sA["delta"]["donor_peak_depth"], "recipient_peak_depth": sA["delta"]["recipient_peak_depth"],
                         "rho_T": spearman(mg["value_t"], mg["value_s"]), "self_swap": 100 * sA["self_swap_reference_test"],
                         "best_control": 100 * sA["best_control_acc"], "random_map_max": 100 * sA["controls"]["random_map_max"],
                         "chance": 100 * sA["same_relation_chance_rate"], "criteria_pass": bool(sA["criteria"]["pass"]),
                         "noise_flipped": int(sA["noise_floor"]["n_flipped"]), "noise_n": int(sA["noise_floor"]["n"]),
                         "seeded_completion_test": 100 * sA["seeded_completion_test_at_A_cell"]["mean"],
                         "template_cell_test": 100 * sA["template_cell"]["test"]["mean"], "stop_flag": sA.get("STOP")})
    a, b = (recalled_sets[k] for k in RUNS)
    change = {"recalled_under_both": len(a & b), "lost_with_start_token": len(a - b), "gained_with_start_token": len(b - a)}
    ident = rj(f"{ROOT}/identity/deepseek-7b/summary.json")
    variant = rj(f"{ROOT}/tokenizer_variant.json")
    Tb, Dp = pd.DataFrame(rows), pd.DataFrame(drops)
    Tb.to_csv(run.path("compare.csv"), index=False)
    Dp.to_csv(run.path("dropped.csv"), index=False)
    run.write_json("compare.json", {"label": LABEL, "tokenizer_variant": variant, "identity_patch_check": {"pass": ident["pass"], "attention_to_use": ident["attention_to_use"]},
                                    "deepseek_recall": recall, "recall_change": change, "pairs": rows, "dropped": drops})

    L = [f"# DeepSeek with its configured start token — {LABEL}", "",
         f"Start token `{variant['bos_token']}` (id {variant['bos_token_id']}; {variant['source']}). Identity-patch check with the variant: "
         f"{'pass' if ident['pass'] else 'FAIL'} ({ident['attention_to_use']} attention).", "",
         "| DeepSeek tokenization | recalled primary facts | recall % | recalled facts at position 0 | smallest subject position |", "|---|---|---|---|---|"]
    for k, r in recall.items():
        L.append(f"| {k} | {r['n_recalled_primary']} of {r['n_primary']} | {r['recall_pct']:.1f} | {r['n_position_0_recalled_primary']} | {r['min_position']} |")
    L += ["", f"Recalled under both tokenizations: {change['recalled_under_both']}; lost with the start token: {change['lost_with_start_token']}; "
          f"gained: {change['gained_with_start_token']}.", "",
          "| pair | tokenization | shared facts | test pairs (facts) | DeepSeek position-0 training facts | dropped by A (position 0) | A: cell, test % [95% CI] | "
          "F: cell, test % [95% CI] | gain (points) | val gain at A's cell | Δ [95% CI] | ρ_T |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in PAIRS:
        for r in [x for x in rows if x["pair"] == name]:
            L.append(f"| {name} | {r['tokenization']} | {r['shared_facts']} | {r['test_pairs']} ({r['test_facts']}) | {r['deepseek_position_0_train_facts']} | "
                     f"{r['n_dropped_by_A']} ({r['n_dropped_position_0']}) | {r['A_cell']} {r['A_test']:.1f} [{r['A_lo']:.1f}, {r['A_hi']:.1f}] | "
                     f"{r['F_cell']} {r['F_test']:.1f} [{r['F_lo']:.1f}, {r['F_hi']:.1f}] | {r['test_gain']:+.1f} | {r['val_gain_at_A_cell']:+.1f} | "
                     f"{r['delta']:+.3f} [{r['delta_lo']:+.3f}, {r['delta_hi']:+.3f}] | {r['rho_T']:.3f} |")
    L += ["", "| pair | tokenization | self-swap ref. % | best control % | chance % | criteria | noise floor (batch 1) | seeded completion at A's cell % | template cell % | cells where A ≠ F |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for name in PAIRS:
        for r in [x for x in rows if x["pair"] == name]:
            L.append(f"| {name} | {r['tokenization']} | {r['self_swap']:.1f} | {r['best_control']:.1f} | {r['chance']:.1f} | {'pass' if r['criteria_pass'] else 'fail'} | "
                     f"{r['noise_flipped']} of {r['noise_n']} | {r['seeded_completion_test']:.1f} | {r['template_cell_test']:.1f} | {r['n_cells_A_differs_from_F']} of {r['n_cells']} |")
    L += ["", "Training facts map A drops at its selected cell:", "",
          "| pair | tokenization | fact | relation | triggered by | position (donor / recipient) | norm ratio (donor / recipient) |", "|---|---|---|---|---|---|---|"]
    for r in drops:
        L.append(f"| {r['pair']} | {r['tokenization']} | {r['subject']} | {r['relation']} | {r['triggered_by']} | {r['position_donor']} / {r['position_recipient']} | "
                 f"{r['norm_ratio_donor']:.1f} / {r['norm_ratio_recipient']:.1f} |")
    with open(run.path("compare.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    run.finish({"label": LABEL, "recall": recall, "gains": {f"{r['pair']} | {r['tokenization']}": r["test_gain"] for r in rows}})
    print("\n".join(L))
