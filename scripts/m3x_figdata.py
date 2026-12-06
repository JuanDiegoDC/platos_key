#!/usr/bin/env python
"""Block I, step 5: figure data for the paper, from saved runs only. Writes paper/data/*.csv and paper/data/README.md.

Milestone 3 rows (status "confirmatory, Registration 3") are copied from Block H's runs; Milestone 2 rows are the
map A sweeps of Block G (status "exploratory"). Nothing is recomputed from a model; the only derived values are
depths (layer + 1) / n_layers, gains (differences of saved accuracies) and the frozen template T interpolated on a
pair's grid (pkt.m3.template_surface). Percentages are in points (0-100).
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt import m3  # noqa: E402
from pkt.evaluate import depth_fraction, milestone2_pair_names  # noqa: E402
from pkt.run import git_commit, load_yaml  # noqa: E402

OUT = "paper/data"
M2A, M2F, M2SYM, M2SIM = "results/m2x/scale/A_outlier_excluded", "results/m2x/span_sweep", "results/m2x/scale/symmetry_A/symmetry.json", "results/m2_analysis/p1"
M3A, M3F, M3SIM, M3DEC = "results/m3_sweep/A_outlier_excluded", "results/m3_sweep/F_span_frobenius", "results/m3_similarity", "results/m3_decisions/decisions.json"
STATUS = {"M2": "exploratory", "M3": "confirmatory, Registration 3"}
SCORES = ("mknn/raw", "mknn/zscore", "cka/raw", "cka/zscore")


def rj(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def col(score: str) -> str:
    return score.replace("/", "_")


def pairs_table(T: np.ndarray) -> pd.DataFrame:
    models = {m["short"]: m["hf_id"] for g in load_yaml("configs/models.yaml").values() for m in g}
    start = {**{k: v["adds_start_token"] for k, v in rj("results/m3_start_tokens/start_tokens.json").items()},
             **{k: v["adds_start_token"] for k, v in rj("results/m3x_start_tokens_m2/start_tokens.json").items()}}
    dec = rj(M3DEC)
    sym = rj(M2SYM)["pairs"]
    m2_rho = {}  # Milestone 2: rho of each score with map A's validation surface, per direction (Block G symmetry run)
    for r in sym.values():
        for name, key in ((f"{r['X']}__to__{r['Y']}", "rho_xy"), (f"{r['Y']}__to__{r['X']}", "rho_yx")):
            m2_rho[name] = {s: r["scores"][s][key] for s in SCORES}
    m2_chance = {}
    for r in rj("results/m2x/chance/chance.json")["pairs"].values():
        m2_chance.update(r["controls_table_saved"])
    m2_rho_T = rj("results/m3_template/in_sample.json")["per_pair"]
    rows = []
    for ms, names, rootA, rootF in (("M2", milestone2_pair_names(), M2A, M2F), ("M3", m3.milestone3_pair_names(), M3A, M3F)):
        for name in names:
            d, r = name.split("__to__")
            sA, sF = rj(os.path.join(rootA, name, "summary.json")), rj(os.path.join(rootF, name, "summary.json"))
            sel, selF = sA["selected"], sF["selected"]
            nA, nB = int(sA["n_layers_A"]), int(sA["n_layers_B"])
            row = {"milestone": ms, "status": STATUS[ms], "map": "A", "pair": name, "donor": d, "recipient": r, "donor_hf_id": models[d], "recipient_hf_id": models[r],
                   "n_layers_donor": nA, "n_layers_recipient": nB, "layer_A": sel["layer_A"], "layer_B": sel["layer_B"],
                   "depth_A": sel["depth_A"], "depth_B": sel["depth_B"], "val_transfer": 100 * sel["val_acc"],
                   "test_transfer": 100 * sel["test"]["mean"], "test_lo": 100 * sel["test"]["lo"], "test_hi": 100 * sel["test"]["hi"], "n_test_pairs": sel["test"]["n"],
                   "self_swap_reference": 100 * sA["self_swap_reference_test"],
                   "best_control": 100 * (sA["best_control_acc"] if ms == "M3" else sA["controls"]["best_control_acc"]),
                   "chance": 100 * (sA["same_relation_chance_rate"] if ms == "M3" else m2_chance[name]),
                   "donor_peak_depth": sA["delta"]["donor_peak_depth"], "recipient_peak_depth": sA["delta"]["recipient_peak_depth"],
                   "delta": sA["delta"]["delta"], "delta_lo": sA["delta"]["lo"], "delta_hi": sA["delta"]["hi"]}
            if ms == "M3":
                h2, h3 = dec["H2"]["per_pair"][name], dec["H3"]["per_pair"][name]
                row.update({"rho_T": h2["rho_T"], "rho_T_note": "out of sample (T frozen before Milestone 3)",
                            "rho_mknn_raw": h2["rho_kNN"], "rho_mknn_zscore": h2["rho_kNN_zscore"], "rho_cka_raw": h2["rho_CKA"], "rho_cka_zscore": h2["rho_CKA_zscore"],
                            "template_layer_A": h3["template_cell"][0], "template_layer_B": h3["template_cell"][1],
                            "template_test_transfer": 100 * h3["template_test"], "template_test_lo": 100 * h3["template_lo"], "template_test_hi": 100 * h3["template_hi"]})
            else:
                row.update({"rho_T": m2_rho_T[name]["rho"], "rho_T_note": "in sample (T was fitted on the Milestone 2 surfaces)",
                            "rho_mknn_raw": m2_rho[name]["mknn/raw"], "rho_mknn_zscore": m2_rho[name]["mknn/zscore"],
                            "rho_cka_raw": m2_rho[name]["cka/raw"], "rho_cka_zscore": m2_rho[name]["cka/zscore"],
                            "template_layer_A": m2_rho_T[name]["template_cell"][0], "template_layer_B": m2_rho_T[name]["template_cell"][1],
                            "template_test_transfer": np.nan, "template_test_lo": np.nan, "template_test_hi": np.nan})
            row.update({"F_layer_A": selF["layer_A"], "F_layer_B": selF["layer_B"], "F_val_transfer": 100 * selF["val_acc"],
                        "F_test_transfer": 100 * selF["test"]["mean"], "F_test_lo": 100 * selF["test"]["lo"], "F_test_hi": 100 * selF["test"]["hi"],
                        "gain_A_minus_F": 100 * (sel["test"]["mean"] - selF["test"]["mean"]),
                        "n_train_dropped_by_A": sA["map_at_selected"]["n_excluded"],
                        "donor_adds_start_token": bool(start[d]), "recipient_adds_start_token": bool(start[r])})
            rows.append(row)
    return pd.DataFrame(rows)


def surfaces_table(T: np.ndarray) -> pd.DataFrame:
    frames = []
    for ms, names, rootA, sim_root in (("M2", milestone2_pair_names(), M2A, M2SIM), ("M3", m3.milestone3_pair_names(), M3A, M3SIM)):
        for name in names:
            s = rj(os.path.join(rootA, name, "summary.json"))
            nA, nB = int(s["n_layers_A"]), int(s["n_layers_B"])
            g = pd.read_parquet(os.path.join(rootA, name, "val_grid.parquet"))[["layer_A", "layer_B", "acc"]]
            tmpl = m3.template_surface(T, nA, nB, sorted(g["layer_A"].unique()), sorted(g["layer_B"].unique())).rename(columns={"value": "template_T"})
            out = g.merge(tmpl, on=["layer_A", "layer_B"], how="left", validate="one_to_one")
            if out["template_T"].isna().any():
                raise RuntimeError(f"{name}: template missing on some cells")
            sp = os.path.join(sim_root, name, "similarity_surfaces.parquet")
            if os.path.exists(sp):
                sim = pd.read_parquet(sp)
                sim = sim[sim["version"].isin(["raw", "zscore"]) & sim["measure"].isin(["mknn", "cka"])]
                wide = sim.assign(k=sim["measure"] + "_" + sim["version"]).pivot(index=["layer_A", "layer_B"], columns="k", values="value").reset_index()
                out = out.merge(wide, on=["layer_A", "layer_B"], how="left", validate="one_to_one")
            for c in ("mknn_raw", "mknn_zscore", "cka_raw", "cka_zscore"):
                if c not in out:
                    out[c] = np.nan
            out.insert(0, "pair", name)
            out.insert(0, "status", STATUS[ms])
            out.insert(0, "milestone", ms)
            out.insert(5, "depth_A", [depth_fraction(int(l), nA) for l in out["layer_A"]])
            out.insert(6, "depth_B", [depth_fraction(int(l), nB) for l in out["layer_B"]])
            out["val_transfer_A"] = 100 * out.pop("acc")
            frames.append(out[["milestone", "status", "pair", "layer_A", "layer_B", "depth_A", "depth_B", "val_transfer_A", "template_T",
                               "mknn_raw", "mknn_zscore", "cka_raw", "cka_zscore"]])
    return pd.concat(frames, ignore_index=True)


def peaks_table() -> pd.DataFrame:
    rows = []
    for key, r in rj(M2SYM)["pairs"].items():
        row = {"milestone": "M2", "status": STATUS["M2"], "X": r["X"], "Y": r["Y"],
               "both_included": bool(all(r["included"].values())),
               "XY_peak_depth_X": r["peak_xy"][0], "XY_peak_depth_Y": r["peak_xy"][1], "YX_peak_depth_X": r["peak_yx"][0], "YX_peak_depth_Y": r["peak_yx"][1],
               "D": r["distance_between_peaks"], "D_over_2": r["half_distance_bound"]}
        for s in SCORES:
            row.update({f"{col(s)}_peak_depth_X": r["scores"][s]["peak"][0], f"{col(s)}_peak_depth_Y": r["scores"][s]["peak"][1],
                        f"{col(s)}_miss": r["scores"][s]["mean_peak_distance"]})
        rows.append(row)
    for key, r in rj(M3DEC)["H4"]["per_unordered_pair"].items():
        X, Y = key.split("|")
        row = {"milestone": "M3", "status": STATUS["M3"], "X": X, "Y": Y, "both_included": bool(r["both_included"]),
               "XY_peak_depth_X": r["peak_xy_on_plane"][0], "XY_peak_depth_Y": r["peak_xy_on_plane"][1],
               "YX_peak_depth_X": r["peak_yx_on_plane"][0], "YX_peak_depth_Y": r["peak_yx_on_plane"][1], "D": r["D"], "D_over_2": r["floor_D_over_2"]}
        for s in SCORES:
            row.update({f"{col(s)}_peak_depth_X": r["misses"][s]["score_peak"][0], f"{col(s)}_peak_depth_Y": r["misses"][s]["score_peak"][1],
                        f"{col(s)}_miss": r["misses"][s]["mean_miss"]})
        rows.append(row)
    return pd.DataFrame(rows)


README = """# paper/data — figure data, generated by `scripts/m3x_figdata.py` from saved runs only

Generated at commit {commit}. Do not edit by hand; re-run the script. Percentages are in points (0–100); depth =
(layer + 1) / layers. Milestone 3 rows are **confirmatory (Registration 3, https://osf.io/d37us)** and are copies of
Block H's saved numbers. Milestone 2 rows are **exploratory**: map A was introduced after Milestone 2 (Block G).
`position0.csv`, `position0_dropped.csv`, `inflation*.csv`, `first_token.csv` and `deepseek_start_token*.csv` are
**exploratory (after Milestone 3)** (Block I).

## pairs.csv — one row per directed pair ({n_pairs} rows)

| column | meaning | source |
|---|---|---|
| milestone, status, map | M2 / M3; "exploratory" / "confirmatory, Registration 3"; primary map A | – |
| pair, donor, recipient, *_hf_id | directed pair | `configs/models.yaml` |
| n_layers_donor, n_layers_recipient | decoder blocks | summary.json of the map A sweep |
| layer_A, layer_B, depth_A, depth_B | validation-selected cell under map A | M3: `results/m3_sweep/A_outlier_excluded/<pair>/summary.json`; M2: `results/m2x/scale/A_outlier_excluded/<pair>/summary.json` |
| val_transfer, test_transfer, test_lo, test_hi, n_test_pairs | transfer at that cell; 95% bootstrap CI over test facts | same |
| self_swap_reference | self-swap at the recipient's best layer, test | same |
| best_control | largest of: random map (max of 5 seeds), shuffled, recipient mean, no swap | same |
| chance | within-relation chance rate without replacement | M3: same; M2: `results/m2x/chance/chance.json` (`controls_table_saved`) |
| donor_peak_depth, recipient_peak_depth, delta, delta_lo, delta_hi | peak-region centroid of the validation surface (cells ≥ 90% of the maximum); Δ = donor − recipient; 95% bootstrap CI over validation facts | summary.json (`delta`) |
| rho_T, rho_T_note | Spearman ρ of template T with the validation surface across cells | M3: `results/m3_decisions/decisions.json` (H2); M2: `results/m3_template/in_sample.json` (in sample: T was fitted on these surfaces) |
| rho_mknn_raw, rho_mknn_zscore, rho_cka_raw, rho_cka_zscore | Spearman ρ of each similarity surface with the map A validation surface | M3: `results/m3_decisions/decisions.json` (H2); M2: `results/m2x/scale/symmetry_A/symmetry.json` (`rho_xy`, `rho_yx`) |
| template_layer_A, template_layer_B, template_test_transfer, template_test_lo, template_test_hi | cell selected by T and map A's test transfer there | M3: decisions.json (H3). M2: the cell is from `results/m3_template/in_sample.json`; transfer at that cell was **not run** (empty) |
| F_layer_A, F_layer_B, F_val_transfer, F_test_transfer, F_test_lo, F_test_hi | map F (span-restricted, no fact dropped) at its own validation-selected cell | M3: `results/m3_sweep/F_span_frobenius/<pair>/summary.json`; M2: `results/m2x/span_sweep/<pair>/summary.json` |
| gain_A_minus_F | test_transfer − F_test_transfer | derived |
| n_train_dropped_by_A | training facts map A drops at its selected cell | map A summary.json (`map_at_selected.n_excluded`) |
| donor_adds_start_token, recipient_adds_start_token | the tokenizer prepends a start token | M3: `results/m3_start_tokens/start_tokens.json`; M2: `results/m3x_start_tokens_m2/start_tokens.json` |

Milestone 2 validation grids under map A were run with stacked batches (see `notes/m2x_scale_report.md`); test numbers use the standard batch of 64.

## surfaces.csv — one row per pair and grid cell ({n_cells} rows)

| column | meaning | source |
|---|---|---|
| milestone, status, pair, layer_A, layer_B, depth_A, depth_B | cell | `val_grid.parquet` of the map A sweep |
| val_transfer_A | validation transfer under map A | same |
| template_T | frozen template T (sha256 `{sha}`) interpolated on the pair's grid | `results/m3_template/template.json` through `pkt.m3.template_surface` |
| mknn_raw, mknn_zscore, cka_raw, cka_zscore | mutual kNN (k = 10, cosine) and linear CKA on validation facts, raw and z-scored keys | M3: `results/m3_similarity/<pair>/similarity_surfaces.parquet`; M2: `results/m2_analysis/p1/<pair>/similarity_surfaces.parquet` |

Similarity surfaces were saved for {n_sim} of the 24 pairs; they are empty for: {no_sim} (the three Milestone 2 pairs into Qwen2.5-7B were not included pairs under Registration 2, so step 06 did not save their surfaces).

## peaks.csv — one row per unordered pair ({n_peaks} rows)

X→Y and Y→X transfer peaks on the (X depth, Y depth) plane, their distance D, and for each similarity score its
peak-region centroid and miss (mean distance to the two transfer peaks; at least D/2 for a score that is the same
in both directions). M3: `results/m3_decisions/decisions.json` (H4 table). M2: `results/m2x/scale/symmetry_A/symmetry.json`
(Block G, map A surfaces; exploratory).

## Block I files (exploratory, after Milestone 3)

| file | content | source |
|---|---|---|
| position0.csv | per Milestone 3 model and grid layer: position-0 facts per split; min / median / max norm ratio of position-0 training keys (norm over the median norm of the model's training keys) | `results/m3x_position0/position0_by_layer.csv` |
| position0_dropped.csv | training facts map A drops at its selected cell, per Milestone 3 pair: which model's key triggered the drop, token positions, norm ratios | `results/m3x_position0/dropped_at_selected_cell.csv` |
| inflation.csv | per directed pair of both milestones: gain of A over F (validation at A's cell; test at own cells), flagged keys and Frobenius inflation per side at A's selected cell | `results/m3x_inflation/inflation_by_pair.csv` |
| inflation_by_model_layer.csv | per model and grid layer: flagged keys, how many at position 0, Frobenius inflation | `results/m3x_inflation/inflation_by_model_layer.csv` |
| first_token.csv | per Milestone 3 model and layer: norm at position 0 over the median norm of later positions (median / min / max over 256 prompts) | `results/m3x_first_token/<model>.csv` |
| deepseek_start_token.csv | Llama↔DeepSeek under DeepSeek's default tokenization (Milestone 3) and with its configured start token (Block I) | `results/m3x_deepseek_bos/compare/compare.csv` |
| deepseek_start_token_dropped.csv | facts map A drops at its selected cell in those four runs | `results/m3x_deepseek_bos/compare/dropped.csv` |
"""

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    T = m3.load_template()
    P, S, K = pairs_table(T), surfaces_table(T), peaks_table()
    if len(P) != 24 or P["pair"].duplicated().any():
        raise RuntimeError("pairs.csv must have 24 distinct directed pairs")
    P.to_csv(os.path.join(OUT, "pairs.csv"), index=False)
    S.to_csv(os.path.join(OUT, "surfaces.csv"), index=False)
    K.to_csv(os.path.join(OUT, "peaks.csv"), index=False)
    for src, dst in (("results/m3x_position0/position0_by_layer.csv", "position0.csv"),
                     ("results/m3x_position0/dropped_at_selected_cell.csv", "position0_dropped.csv"),
                     ("results/m3x_inflation/inflation_by_pair.csv", "inflation.csv"),
                     ("results/m3x_inflation/inflation_by_model_layer.csv", "inflation_by_model_layer.csv"),
                     ("results/m3x_deepseek_bos/compare/compare.csv", "deepseek_start_token.csv"),
                     ("results/m3x_deepseek_bos/compare/dropped.csv", "deepseek_start_token_dropped.csv")):
        shutil.copyfile(src, os.path.join(OUT, dst))
    pd.concat([pd.read_csv(f"results/m3x_first_token/{m}.csv") for m in m3.milestone3_models()], ignore_index=True).to_csv(os.path.join(OUT, "first_token.csv"), index=False)
    has_sim = S.groupby("pair")["mknn_raw"].apply(lambda x: x.notna().all())
    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as f:
        f.write(README.format(commit=git_commit()["commit"], n_pairs=len(P), n_cells=len(S), n_peaks=len(K), sha=m3.template_sha256(T),
                              n_sim=int(has_sim.sum()), no_sim=", ".join(has_sim.index[~has_sim]) or "none"))
    print(f"pairs {P.shape}, surfaces {S.shape}, peaks {K.shape}; similarity saved for {int(has_sim.sum())} pairs")
