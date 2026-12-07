#!/usr/bin/env python
"""Block K: direction without symmetry, and answer or address. Every table is "exploratory (after Milestone 3)";
nothing under results/m1_*, results/m2_* or results/m3_* is written. Definitions and readings are fixed in
notes/m3x_blockk_expectation.md (committed before any computation); helpers in pkt.m3x.

  lp        Step 2 (no model). Directional linear predictivity LP_{X->Y} on every cell of each pair's map A grid,
            24 directed pairs, four variants -> results/m3x_direction/
  answer    Steps 3 and 4 (GPU, one recipient model per call). The three "stored" checks on the recipient's
            donor-only facts, recipient keys for them, and per donor: reproduction of the saved test outcomes,
            transfer / self-swap / controls at map A's selected cell on donor-only facts, the row slice, and test
            transfer at the LP-selected cell -> results/m3x_answer/
  report    Step 5. The "Block K" section of notes/m3x_report.md, paper/data/{direction,direction_surfaces,answer,
            answer_slices}.csv and their README rows, from saved runs only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt import m3, m3x  # noqa: E402
from pkt.evaluate import depth_fraction, layer_grid, load_pair, milestone2_pair_names  # noqa: E402
from pkt.pipeline import model_keys, pair_splits, pairings  # noqa: E402
from pkt.run import git_commit, load_yaml, resolve_model, start_run  # noqa: E402
from pkt.scale import OUTLIER_FACTOR, outlier_keys  # noqa: E402
from pkt.stats import bootstrap_ci, flip_share, spearman  # noqa: E402
from pkt.surfaces import peak_centroid  # noqa: E402

LABEL = "exploratory (after Milestone 3)"
CFG = "configs/m3_sweep.yaml"
SWEEP_A = {"M2": "results/m2x/scale/A_outlier_excluded", "M3": "results/m3_sweep/A_outlier_excluded"}
DIRECTION, ANSWER, DATA, LOGS, NOTES = "results/m3x_direction", "results/m3x_answer", "paper/data", "results/m3x_logs", "notes/m3x_report.md"
EXPECTATION, PRE_K = "notes/m3x_blockk_expectation.md", "55536d6"  # the expectation and the commit that recorded it
ALPHAS = (0.01, 0.1, 1.0)
PRIMARY_ALPHA = 0.1
VARIANTS = ("lp", "lp_alpha_0.01", "lp_alpha_1", "lp_no_exclusion")  # primary first
CAP_SECONDS = int(1.5 * 3600)
RECALL = "results/m3_recall"
KEY_BATCH = 16          # configs/m3_keys.yaml: the batch size of the cached keys
MIN_NOT_STORED = 50     # a pair is evaluable with at least this many not-stored donor-only facts
SCORE_BATCH = 128


def rj(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pair_names(ms: str) -> list[str]:
    return milestone2_pair_names() if ms == "M2" else m3.milestone3_pair_names()


def settings() -> tuple[str, int, int]:
    cfg = load_yaml(CFG)
    return os.path.join(cfg["facts_run"], "facts.parquet"), int(cfg["train_cap"]), int(cfg["seed"])


def cell_value(g: pd.DataFrame, a: int, b: int, col: str = "acc") -> float:
    q = g[(g.layer_A == a) & (g.layer_B == b)]
    if len(q) != 1:
        raise RuntimeError(f"cell ({a}, {b}) not found exactly once")
    return float(q.iloc[0][col])


# =================================================================================================
# Step 2: directional linear predictivity
# =================================================================================================
def cmd_lp(cache_root: str, device: str) -> None:
    import torch

    facts_path, cap, seed = settings()
    run = start_run(DIRECTION, {"step": "m3x_blockk lp", "label": LABEL, "config": CFG, "cache_root": cache_root, "device": device, "alphas": list(ALPHAS),
                                "primary": {"alpha": PRIMARY_ALPHA, "fit": "training facts map A keeps at the cell", "eval": "validation facts with no key above 5 x the "
                                            "median training-key norm of the layer, on either side"},
                                "variants": list(VARIANTS), "outlier_factor": OUTLIER_FACTOR, "sweeps": SWEEP_A, "expectation": EXPECTATION,
                                "expectation_commit": PRE_K}, seed=seed, force=True)
    peaks_csv = pd.read_csv(os.path.join(DATA, "peaks.csv"))
    pairs_csv = pd.read_csv(os.path.join(DATA, "pairs.csv")).set_index("pair")
    frames, per_pair, seconds = [], {}, {}
    for ms, root in SWEEP_A.items():
        for name in pair_names(ms):
            t0 = time.time()
            d, r = name.split("__to__")
            s = rj(os.path.join(root, name, "summary.json"))
            g = pd.read_parquet(os.path.join(root, name, "val_grid.parquet")).sort_values(["layer_A", "layer_B"]).reset_index(drop=True)
            pair = load_pair(cache_root, d, r, facts_path)
            train, val, _ = pair_splits(pair, cap, seed)
            grid_A, grid_B = sorted(int(x) for x in g.layer_A.unique()), sorted(int(x) for x in g.layer_B.unique())
            if grid_A != layer_grid(pair.n_layers_A, 1.0) or grid_B != layer_grid(pair.n_layers_B, 1.0) or len(g) != len(grid_A) * len(grid_B):
                raise RuntimeError(f"{name}: the saved validation grid is not the full-depth grid of the cached keys")
            K = {}   # (side, layer) -> (training keys, validation keys) as float64 tensors on the device
            out, ev = {}, {}
            for side, grid in (("A", grid_A), ("B", grid_B)):
                for l in grid:
                    Ktr, Kva = pair.keys(side, train, l), pair.keys(side, val, l)
                    out[(side, l)] = outlier_keys(Ktr)
                    ev[(side, l)] = m3x.eval_keep_mask(Ktr, Kva)
                    K[(side, l)] = (torch.as_tensor(Ktr, device=device), torch.as_tensor(Kva, device=device))
            rows = []
            for lA in grid_A:
                XA, XAv = K[("A", lA)]
                groups: dict[bytes, list[int]] = {}
                for lB in grid_B:
                    groups.setdefault((~(out[("A", lA)] | out[("B", lB)])).tobytes(), []).append(lB)
                full = None  # the kernel of all training facts (variant without exclusion); shared with a group that drops nothing
                res: dict[int, dict] = {lB: {} for lB in grid_B}
                for key, lBs in groups.items():
                    keep = np.frombuffer(key, dtype=bool)
                    kt = torch.as_tensor(keep.copy(), device=device)
                    kernel = m3x.RidgeKernel(XA[kt], XAv, device)
                    if keep.all():
                        full = kernel
                    for lB in lBs:
                        YB, YBv = K[("B", lB)]
                        sse, sst = kernel.row_errors(YB[kt], YBv, ALPHAS)
                        mask = ev[("A", lA)] & ev[("B", lB)]
                        res[lB] = {"n_fit": int(keep.sum()), "n_eval": int(mask.sum()), "n_eval_left_out": int((~mask).sum()),
                                   **{v: m3x._r2(sse[i][mask], sst[mask]) for v, i in (("lp_alpha_0.01", 0), ("lp", 1), ("lp_alpha_1", 2))}}
                        if keep.all():
                            res[lB]["lp_no_exclusion"] = m3x._r2(sse[1], sst)
                todo = [lB for lB in grid_B if "lp_no_exclusion" not in res[lB]]
                if todo:
                    full = full or m3x.RidgeKernel(XA, XAv, device)
                    for lB in todo:
                        sse, sst = full.row_errors(K[("B", lB)][0], K[("B", lB)][1], [PRIMARY_ALPHA])
                        res[lB]["lp_no_exclusion"] = m3x._r2(sse[0], sst)
                for lB in grid_B:
                    rows.append({"milestone": ms, "pair": name, "layer_A": lA, "layer_B": lB, "depth_A": depth_fraction(lA, pair.n_layers_A),
                                 "depth_B": depth_fraction(lB, pair.n_layers_B), **{v: res[lB][v] for v in VARIANTS}, "n_fit": res[lB]["n_fit"],
                                 "n_eval": res[lB]["n_eval"], "n_eval_left_out": res[lB]["n_eval_left_out"], "n_val": int(len(val))})
            S = pd.DataFrame(rows).merge(g[["layer_A", "layer_B", "acc", "n_train_kept"]], on=["layer_A", "layer_B"], validate="one_to_one")
            if not (S["n_fit"] == S["n_train_kept"]).all():
                raise RuntimeError(f"{name}: the fit sets differ in size from the training facts map A kept in the sweep")
            S = S.drop(columns="n_train_kept").rename(columns={"acc": "val_transfer_A"})
            frames.append(S)
            del K
            torch.cuda.empty_cache() if device != "cpu" else None

            # ---- per-pair summary -------------------------------------------------------------------------------------
            nA, nB = pair.n_layers_A, pair.n_layers_B
            surf = lambda c: S[["layer_A", "layer_B", c]].rename(columns={c: "value"})  # noqa: E731
            t_peak = peak_centroid(surf("val_transfer_A"), nA, nB)
            if not np.isclose(t_peak["depth_A"], s["peak"]["depth_A"]) or not np.isclose(t_peak["depth_B"], s["peak"]["depth_B"]):
                raise RuntimeError(f"{name}: the transfer peak recomputed here differs from the sweep's")
            lp_peak = peak_centroid(surf("lp"), nA, nB)
            q = peaks_csv[((peaks_csv.X == d) & (peaks_csv.Y == r)) | ((peaks_csv.X == r) & (peaks_csv.Y == d))]
            if len(q) != 1:
                raise RuntimeError(f"{name}: unordered pair not found once in paper/data/peaks.csv")
            cA, cB = m3.template_cell(surf("lp"))  # argmax, ties to the lowest layers
            sel = s["selected"]
            pc = pairs_csv.loc[name]
            per_pair[name] = {
                "milestone": ms, "donor": d, "recipient": r, "n_layers_A": nA, "n_layers_B": nB, "n_cells": int(len(S)), "n_train": int(len(train)),
                "n_val": int(len(val)), "n_fit_min": int(S.n_fit.min()), "n_eval_left_out_max": int(S.n_eval_left_out.max()),
                "n_eval_left_out_at_lp_cell": int(cell_value(S, cA, cB, "n_eval_left_out")), "n_cells_with_eval_left_out": int((S.n_eval_left_out > 0).sum()),
                "rho_LP": {v: spearman(S[v], S["val_transfer_A"]) for v in VARIANTS},
                "rho_T": float(pc["rho_T"]), "rho_kNN_raw": float(pc["rho_mknn_raw"]), "rho_CKA_raw": float(pc["rho_cka_raw"]),
                "lp_max": {v: float(S[v].max()) for v in VARIANTS}, "lp_min": {v: float(S[v].min()) for v in VARIANTS},
                "lp_peak": lp_peak, "transfer_peak": t_peak,
                "miss": float(np.hypot(lp_peak["depth_A"] - t_peak["depth_A"], lp_peak["depth_B"] - t_peak["depth_B"])),
                "D": float(q.iloc[0]["D"]), "D_over_2": float(q.iloc[0]["D_over_2"]),
                "lp_cell": {"layer_A": cA, "layer_B": cB, "depth_A": depth_fraction(cA, nA), "depth_B": depth_fraction(cB, nB),
                            "lp": cell_value(S, cA, cB, "lp"), "val_transfer": cell_value(S, cA, cB, "val_transfer_A")},
                "validation_cell": {"layer_A": int(sel["layer_A"]), "layer_B": int(sel["layer_B"]), "val_transfer": float(sel["val_acc"]),
                                    "lp": cell_value(S, int(sel["layer_A"]), int(sel["layer_B"]), "lp")},
                "template_cell": {"layer_A": int(pc["template_layer_A"]), "layer_B": int(pc["template_layer_B"]),
                                  "val_transfer": cell_value(S, int(pc["template_layer_A"]), int(pc["template_layer_B"]), "val_transfer_A")},
                "val_transfer_max": float(S["val_transfer_A"].max())}
            seconds[name] = round(time.time() - t0, 1)
            print(f"{name}: rho_LP {per_pair[name]['rho_LP']['lp']:+.3f}, LP max {per_pair[name]['lp_max']['lp']:.3f}, LP peak "
                  f"({lp_peak['depth_A']:.2f}, {lp_peak['depth_B']:.2f}), transfer peak ({t_peak['depth_A']:.2f}, {t_peak['depth_B']:.2f}), "
                  f"miss {per_pair[name]['miss']:.3f} vs D/2 {per_pair[name]['D_over_2']:.3f}  [{seconds[name]} s]", flush=True)

    # ---- reverse direction on the same plane: LP_{Y->X} at (donor layer of Y, recipient layer of X) --------------------------
    S = pd.concat(frames, ignore_index=True)
    rev = S[["pair", "layer_A", "layer_B", "lp"]].copy()
    rev["pair"] = rev["pair"].map(lambda p: "__to__".join(reversed(p.split("__to__"))))
    rev = rev.rename(columns={"layer_A": "layer_B", "layer_B": "layer_A", "lp": "lp_reverse"})
    S = S.merge(rev, on=["pair", "layer_A", "layer_B"], how="left", validate="one_to_one")
    if S["lp_reverse"].isna().any():
        raise RuntimeError("a cell has no reverse-direction LP")
    S.to_parquet(run.path("surfaces.parquet"), index=False)
    unordered = {}
    for name, x in per_pair.items():
        back = per_pair[f"{x['recipient']}__to__{x['donor']}"]
        # the reverse peak on this pair's axes (donor depth of X, recipient depth of Y)
        x["reverse_lp_peak"] = {"depth_A": back["lp_peak"]["depth_B"], "depth_B": back["lp_peak"]["depth_A"], "undefined": back["lp_peak"]["undefined"]}
        x["distance_between_directional_lp_peaks"] = m3.direction_distance((x["lp_peak"]["depth_A"], x["lp_peak"]["depth_B"]),
                                                                           (back["lp_peak"]["depth_A"], back["lp_peak"]["depth_B"]))
        key = " | ".join(sorted([x["donor"], x["recipient"]]))
        unordered[key] = {"milestone": x["milestone"], "distance_between_directional_lp_peaks": x["distance_between_directional_lp_peaks"], "D": x["D"]}
    names = list(per_pair)
    readings = {v: m3x.q1_reading([per_pair[n]["rho_LP"][v] for n in names], [per_pair[n]["miss"] for n in names], [per_pair[n]["D_over_2"] for n in names])
                for v in ("lp",)}
    by_ms = {ms: m3x.q1_reading([per_pair[n]["rho_LP"]["lp"] for n in names if per_pair[n]["milestone"] == ms],
                                [per_pair[n]["miss"] for n in names if per_pair[n]["milestone"] == ms],
                                [per_pair[n]["D_over_2"] for n in names if per_pair[n]["milestone"] == ms]) for ms in SWEEP_A}
    med = {v: float(np.median([per_pair[n]["rho_LP"][v] for n in names])) for v in VARIANTS}
    summary = {"label": LABEL, "expectation_commit": PRE_K, "question_1": readings["lp"], "question_1_by_milestone_descriptive": by_ms,
               "median_rho_LP_by_variant": med,
               "median_rho": {k: float(np.median([per_pair[n][k] for n in names])) for k in ("rho_T", "rho_kNN_raw", "rho_CKA_raw")},
               "unordered_pairs": unordered, "pairs": per_pair, "seconds_per_pair": seconds, "seconds_total": round(sum(seconds.values()), 1),
               "device": device, "note": "miss here is the distance from the pair's own LP peak to its own transfer peak (one direction), as the expectation fixes"}
    run.finish(summary)
    print(json.dumps({k: summary[k] for k in ("question_1", "question_1_by_milestone_descriptive", "median_rho_LP_by_variant", "median_rho", "seconds_total")}, indent=1))


# =================================================================================================
# Steps 3 and 4: answer or address (one recipient model per call)
# =================================================================================================
MEASURES = ("transfer", "self_swap", "random_0", "random_1", "random_2", "random_3", "random_4", "shuffled", "recipient_mean", "no_swap")
CONTROLS = MEASURES[2:]


def recalled_sets() -> dict[str, set]:
    out = {}
    for m in m3.milestone3_models():
        df = pd.read_parquet(os.path.join(RECALL, m, "recall.parquet"))
        out[m] = set(df.loc[df["recalled"], "fact_id"])
    return out


def paraphrase_sources() -> tuple[dict, dict]:
    """(LRE relation name -> its JSON, CounterFact (relation, subject) -> record), from the pinned data files."""
    from pkt.data import load_counterfact

    rc = load_yaml("configs/relations.yaml")
    rel_dir = os.path.join("data", "relations_repo", "data", "factual")
    lre = {}
    for name in rc["primary"]:
        with open(os.path.join(rel_dir, f"{name}.json"), encoding="utf-8") as f:
            lre[name] = json.load(f)
    cf = rc["counterfact"]
    return lre, m3x.counterfact_index(load_counterfact(cf["path"], cf["sha256"]), dict(cf["relations"]))


def run_checks(model, tok, U: pd.DataFrame, primary: pd.DataFrame, pool: pd.DataFrame, index_of: dict, seed: int, mnt: int, recall_bs: int) -> pd.DataFrame:
    """Checks (a), (b), (c) on the recipient alone for every donor-only fact in U. One row per fact."""
    import torch

    from pkt.evaluate import starts_with_answer
    from pkt.patching import greedy_generate

    C = U[["fact_id", "relation", "split", "source", "subject", "object", "prompt"]].copy()
    recs = U.to_dict("records")
    # (a) three in-context examples
    fs = [m3x.few_shot_prompt(r, pool, seed=seed, index=index_of[r["fact_id"]]) for r in recs]
    have = [i for i, x in enumerate(fs) if x is not None]
    cont = greedy_generate(model, tok, [fs[i]["prompt"] for i in have], max_new_tokens=mnt, batch_size=recall_bs)
    C["a_skipped"] = [x is None for x in fs]
    C["a_prompt"] = [None if x is None else x["prompt"] for x in fs]
    C["a_examples"] = [None if x is None else " | ".join(x["example_fact_ids"]) for x in fs]
    C["a_continuation"] = None
    C["pass_a"] = False
    for i, c in zip(have, cont):
        C.iat[i, C.columns.get_loc("a_continuation")] = c
        C.iat[i, C.columns.get_loc("pass_a")] = starts_with_answer(c, recs[i]["object"])
    # (b) paraphrased prompt
    lre, cf_index = paraphrase_sources()
    pp = [m3x.paraphrase_prompt(r, lre, cf_index) for r in recs]
    have = [i for i, x in enumerate(pp) if x["prompt"] is not None]
    cont = greedy_generate(model, tok, [pp[i]["prompt"] for i in have], max_new_tokens=mnt, batch_size=recall_bs)
    C["b_skipped"] = [x["prompt"] is None for x in pp]
    C["b_skip_reason"] = [x["skip_reason"] for x in pp]
    C["b_prompt"] = [x["prompt"] for x in pp]
    C["b_counterfact_case_id"] = [x["case_id"] for x in pp]
    C["b_continuation"] = None
    C["pass_b"] = False
    for i, c in zip(have, cont):
        C.iat[i, C.columns.get_loc("b_continuation")] = c
        C.iat[i, C.columns.get_loc("pass_b")] = starts_with_answer(c, recs[i]["object"])
    # (c) ranking among up to 50 distinct answers of the relation
    answers = {rel: g["object"].tolist() for rel, g in primary.groupby("relation")}
    seqs, n_prompt, owner, flagged_n, n_cand = [], [], [], [0] * len(recs), []
    for i, r in enumerate(recs):
        cands = m3x.ranking_candidates(r["object"], answers[r["relation"]], seed=seed)
        n_cand.append(len(cands))
        for c in cands:
            ids, n, fl = m3x.candidate_ids(tok, r["prompt"], c)
            flagged_n[i] += int(fl)
            seqs.append(ids); n_prompt.append(n); owner.append(i)
    dev = next(model.parameters()).device
    ok = [k for k in range(len(seqs)) if flagged_n[owner[k]] == 0]   # facts with a flagged candidate are not scored (counted below)

    @torch.no_grad()
    def forward(ids, mask):
        return model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).logits

    scores = m3x.score_continuations(forward, [seqs[k] for k in ok], [n_prompt[k] for k in ok], pad_id=tok.pad_token_id, batch_size=SCORE_BATCH)
    by_fact: dict[int, list[float]] = {}
    for k, sc in zip(ok, scores):
        by_fact.setdefault(owner[k], []).append(float(sc))  # the correct answer is the first candidate of each fact
    C["c_n_candidates"] = n_cand
    C["c_flagged_candidates"] = flagged_n
    C["c_flagged"] = [n > 0 for n in flagged_n]
    C["c_rank"] = [m3x.rank_of_correct(by_fact[i][0], by_fact[i][1:]) if i in by_fact else None for i in range(len(recs))]
    C["c_score_correct"] = [by_fact[i][0] if i in by_fact else None for i in range(len(recs))]
    C["c_score_best_other"] = [max(by_fact[i][1:]) if i in by_fact and len(by_fact[i]) > 1 else None for i in range(len(recs))]
    C["pass_c"] = [i in by_fact and m3x.rank_of_correct(by_fact[i][0], by_fact[i][1:]) == 1 for i in range(len(recs))]
    return m3x.stored_split(C)


def group_stats(O: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """Measures on one group of donor-only pairs (rows of cell_outcomes), in fractions; margins in points."""
    if len(O) == 0:
        return {"n": 0}
    out: dict = {"n": int(len(O))}
    for m in ("transfer", "self_swap"):
        v = O[f"success_{m}"]
        out[m] = None if v.isna().any() else bootstrap_ci(v.to_numpy(dtype=np.float64), n_boot=n_boot, seed=seed)
    ctrl = {m: float(O[f"success_{m}"].mean()) for m in CONTROLS}
    out["controls"] = {"random_map_per_seed": [ctrl[f"random_{i}"] for i in range(5)], "random_map_max": max(ctrl[f"random_{i}"] for i in range(5)),
                       "shuffled": ctrl["shuffled"], "recipient_mean": ctrl["recipient_mean"], "no_swap": ctrl["no_swap"]}
    out["best_control"] = max(out["controls"]["random_map_max"], ctrl["shuffled"], ctrl["recipient_mean"], ctrl["no_swap"])
    t = out["transfer"]["mean"]
    out["transfer_minus_best_control_points"] = 100 * (t - out["best_control"])
    if out["self_swap"] is not None:
        diff = O["success_transfer"].to_numpy(dtype=np.float64) - O["success_self_swap"].to_numpy(dtype=np.float64)
        out["transfer_minus_self_swap"] = bootstrap_ci(diff, n_boot=n_boot, seed=seed)
        out["transfer_minus_max_self_swap_best_control_points"] = 100 * (t - max(out["self_swap"]["mean"], out["best_control"]))
    return out


def cmd_answer(cache_root: str, recipient: str, slice_mode: str, self_swap_stored: bool) -> None:
    import torch

    from pkt import scale
    from pkt.evaluate import run_swap
    from pkt.keys import extract_keys, to_float16_checked
    from pkt.maps import random_rotation_map
    from pkt.models import load_model_and_tokenizer

    cfg = load_yaml(CFG)
    facts_path, cap, seed = settings()
    bs, mnt, n_boot = int(cfg["batch_size"]), int(cfg["max_new_tokens"]), int(cfg["n_boot"])
    recall_bs = int(load_yaml("configs/m3_recall.yaml")["batch_size"])
    models = m3.milestone3_models()
    if recipient not in models:
        raise SystemExit(f"{recipient} is not a Milestone 3 model; Block K loads no other model")
    donors = [m for m in models if m != recipient]
    direction = rj(os.path.join(DIRECTION, "summary.json"))["pairs"]  # step 2 must be saved first (step 4 needs its cells)
    facts_all = pd.read_parquet(facts_path)
    index_of = {f: i for i, f in enumerate(facts_all["fact_id"])}
    primary = facts_all[facts_all["primary"]].reset_index(drop=True)
    rec = recalled_sets()
    pool = primary[primary["fact_id"].isin(rec[recipient])]
    U = m3x.donor_only_facts(primary, set().union(*[rec[d] for d in donors]), rec[recipient])
    t_start = time.time()
    entry = resolve_model("configs/models.yaml", recipient)
    model, tok = load_model_and_tokenizer(entry["hf_id"], device="cuda", dtype=torch.bfloat16, attn_implementation=entry.get("attn_implementation"))
    t_loaded = time.time()

    # ---- 1. checks ---------------------------------------------------------------------------------------------------------
    os.makedirs(os.path.join(ANSWER, "checks"), exist_ok=True)
    C = run_checks(model, tok, U, primary, pool, index_of, seed, mnt, recall_bs)
    C["donors_recalling"] = [" | ".join(d for d in donors if f in rec[d]) for f in C["fact_id"]]
    C.to_parquet(os.path.join(ANSWER, "checks", f"{recipient}.parquet"), index=False)
    checks_summary = {"label": LABEL, "recipient": recipient, "git": git_commit(), "seed": seed, "max_new_tokens": mnt, "batch_size_generation": recall_bs,
                      "batch_size_scoring": SCORE_BATCH, "n_donor_only_union": int(len(C)), "n_stored": int(C["stored"].sum()),
                      "share_stored": float(C["stored"].mean()), **{f"n_pass_{k}": int(C[f"pass_{k}"].sum()) for k in "abc"},
                      "n_skipped_a_fewer_than_3_examples": int(C["a_skipped"].sum()), "n_skipped_b": int(C["b_skipped"].sum()),
                      "b_skip_reasons": {str(k): int(v) for k, v in C.loc[C["b_skipped"], "b_skip_reason"].value_counts().items()},
                      "n_flagged_c": int(C["c_flagged"].sum()), "n_flagged_c_candidates": int(C["c_flagged_candidates"].sum()),
                      "by_source": {src: {"n": int(len(g)), "n_stored": int(g["stored"].sum())} for src, g in C.groupby("source")},
                      "seconds_model_load": round(t_loaded - t_start, 1), "seconds_checks": round(time.time() - t_loaded, 1)}
    with open(os.path.join(ANSWER, "checks", f"{recipient}.json"), "w", encoding="utf-8") as f:
        json.dump(checks_summary, f, indent=2)
    print(f"checks {recipient}: {len(C)} donor-only facts, stored {C['stored'].mean():.1%} (a {C['pass_a'].mean():.1%}, b {C['pass_b'].mean():.1%}, "
          f"c {C['pass_c'].mean():.1%}); skipped a {int(C['a_skipped'].sum())}, b {int(C['b_skipped'].sum())}; flagged c {int(C['c_flagged'].sum())}  "
          f"[load {t_loaded - t_start:.0f} s, checks {time.time() - t_loaded:.0f} s]", flush=True)
    stored_of = dict(zip(C["fact_id"], C["stored"]))
    passed_of = dict(zip(C["fact_id"], C["checks_passed"]))

    # ---- 2. recipient keys of its donor-only facts (the generate-prefill path of the cached keys) ---------------------------
    t0 = time.time()
    keys, _ = extract_keys(model, tok, U["prompt"].tolist(), list(zip(U["subj_start"].tolist(), U["subj_end"].tolist())), batch_size=KEY_BATCH)
    U_keys = to_float16_checked(keys)  # float16 exactly as the cache stores keys; read as float64 below
    del keys
    row_of = {f: i for i, f in enumerate(U["fact_id"])}
    print(f"recipient keys: {U_keys.shape}  [{time.time() - t0:.0f} s]", flush=True)

    def swap(facts, pairs, values, layer_B):
        return run_swap(model, tok, facts, pairs, values, layer_B=layer_B, batch_size=bs, max_new_tokens=mnt)

    # ---- 3. per donor ----------------------------------------------------------------------------------------------------
    for d in donors:
        t_pair = time.time()
        name = f"{d}__to__{recipient}"
        sweep_dir = os.path.join(SWEEP_A["M3"], name)
        s = rj(os.path.join(sweep_dir, "summary.json"))
        lA, lB = int(s["selected"]["layer_A"]), int(s["selected"]["layer_B"])
        run = start_run(os.path.join(ANSWER, name), {"step": "m3x_blockk answer", "label": LABEL, "config": CFG, "pair": name, "layer_A": lA, "layer_B": lB,
                                                     "batch_size": bs, "max_new_tokens": mnt, "n_boot": n_boot, "pairing_seed": seed, "control_seeds": [seed + i for i in range(5)],
                                                     "slice": slice_mode, "self_swap_on_stored_facts": self_swap_stored, "key_batch_size": KEY_BATCH,
                                                     "recipient_hf_id": entry["hf_id"], "expectation_commit": PRE_K}, seed=seed, force=True)
        run.record_runtime(model, tok, batch_size=bs)
        pair = load_pair(cache_root, d, recipient, facts_path)
        train, val, test = pair_splits(pair, cap, seed)
        _, test_pairs = pairings(val, test, seed)
        test_d = [a for a, _ in test_pairs]
        fitter = scale.VariantFitter(lambda l: pair.keys("A", train, l), lambda l: pair.keys("B", train, l), device="cuda")
        mA, info = fitter.fit("A", lA, lB)

        # reproduction of the sweep's saved per-fact test outcomes at the selected cell (as Block J)
        saved = pd.read_parquet(os.path.join(sweep_dir, "test_outcomes.parquet"))
        base = swap(test, test_pairs, mA.apply(pair.keys("A", test, lA)[test_d]), lB)
        if base["donor_fact_id"] != saved["donor_fact_id"].tolist() or base["recipient_fact_id"] != saved["recipient_fact_id"].tolist():
            raise RuntimeError(f"{name}: test pairs are not those of the sweep")
        repro = {**flip_share(saved["success"].to_numpy(), base["successes"]), "acc_saved": float(saved["success"].mean()), "acc_rerun": base["acc"],
                 "s_saved": float(s["map_at_selected"]["s"]), "s_rerun": float(mA.s)}
        run.write_json("reproduction.json", repro)
        print(f"{name}: reproduction at ({lA}, {lB}): rerun {base['acc']:.4f}, saved {repro['acc_saved']:.4f}, outcomes changed {repro['n_flipped']}", flush=True)
        if repro["n_flipped"] != 0:
            pd.DataFrame({"donor_fact_id": base["donor_fact_id"], "continuation": base["continuations"], "success": base["successes"]}
                         ).to_parquet(run.path("test_outcomes_rerun.parquet"), index=False)
            run.finish({"pair": name, "STOP": "the refitted map A does not reproduce the saved test outcomes", "reproduction": repro})
            raise SystemExit(5)

        # donor-only facts of this pair, their partners among the pair's shared facts of the same relation and split
        D = m3x.donor_only_facts(primary, rec[d], rec[recipient])
        cols = ["fact_id", "relation", "subject", "object", "prompt", "subj_start", "subj_end", "split"]
        R = pair.table[pair.table["split"].isin(["val", "test"])].reset_index(drop=True)
        cross, skipped = m3x.cross_pairing(D, R, seed)
        cat = pd.concat([D[cols], R[cols]], ignore_index=True)
        cat_pairs = [(i, len(D) + j) for i, j in cross]
        di = np.array([i for i, _ in cross])
        P = D.iloc[di].reset_index(drop=True)   # the paired donor-only facts, in pairing order
        P["stored"] = [bool(stored_of[f]) for f in P["fact_id"]]
        dk = model_keys(cache_root, d, facts_path)
        dtab = dk.table.set_index("fact_id")
        if not set(P["fact_id"]) <= set(dtab.index):
            raise RuntimeError(f"{name}: a donor-only fact has no cached donor key")
        dsub = dtab.loc[P["fact_id"]].reset_index()

        def donor_keys(layer: int) -> np.ndarray:
            return dk.keys("A", dsub, layer)

        KA_tr, KB_tr = pair.keys("A", train, lA), pair.keys("B", train, lB)
        Kd = donor_keys(lA)
        m_shuf, _ = m3.fit_shuffled_map_A(KA_tr, KB_tr, mA, seed=seed, device="cuda")
        values = {"transfer": mA.apply(Kd), "shuffled": m_shuf.apply(Kd), "recipient_mean": np.tile(mA.mu_B, (len(P), 1)), "no_swap": None,
                  **{f"random_{i}": random_rotation_map(mA, seed=seed + i).apply(Kd) for i in range(5)}}
        O = pd.DataFrame({"donor_fact_id": P["fact_id"], "recipient_fact_id": [cat.iloc[j]["fact_id"] for _, j in cat_pairs], "relation": P["relation"],
                          "split": P["split"], "object": P["object"], "stored": P["stored"], "checks_passed": [passed_of[f] for f in P["fact_id"]]})
        for m in MEASURES:
            if m == "self_swap":
                continue
            res = swap(cat, cat_pairs, values[m], lB)
            if res["donor_fact_id"] != O["donor_fact_id"].tolist():
                raise RuntimeError(f"{name}: outcome order differs from the pairing")
            O[f"success_{m}"], O[f"continuation_{m}"] = res["successes"], res["continuations"]
        # self-swap: the recipient's own key for the donor-only subject, same layer, same recipient prompt
        own = U_keys[[row_of[f] for f in P["fact_id"]], lB, :].astype(np.float64)
        rows = np.arange(len(P)) if self_swap_stored else np.flatnonzero(~P["stored"].to_numpy())
        O["success_self_swap"], O["continuation_self_swap"] = np.nan, None
        if len(rows):
            res = swap(cat, [cat_pairs[i] for i in rows], own[rows], lB)
            O.loc[rows, "success_self_swap"] = res["successes"].astype(np.float64)
            O.loc[rows, "continuation_self_swap"] = res["continuations"]
        O.to_parquet(run.path("cell_outcomes.parquet"), index=False)

        groups = {"not_stored": O[~O["stored"]], "stored": O[O["stored"]], "all": O}
        stats = {k: group_stats(g, n_boot, seed) for k, g in groups.items()}
        for k, g in groups.items():
            stats[k]["chance_within_relation"] = m3x.cross_chance_rate(P[P["fact_id"].isin(set(g["donor_fact_id"]))], pair.table)
        ns = stats["not_stored"]
        evaluable = ns["n"] >= MIN_NOT_STORED
        verdict = m3x.answer_verdict(100 * ns["transfer"]["mean"], 100 * ns["self_swap"]["mean"], 100 * ns["best_control"],
                                     100 * ns["transfer_minus_self_swap"]["lo"]) if evaluable else "not evaluable"
        print(f"{name}: donor-only {len(D)} (paired {len(P)}, no partner {len(skipped)}); not stored n {ns['n']}"
              + (f", transfer {ns['transfer']['mean']:.3f}, self-swap {ns['self_swap']['mean']:.3f}, best control {ns['best_control']:.3f}" if ns["n"] else "")
              + f" -> {verdict}; stored n {stats['stored']['n']}"
              + (f", transfer {stats['stored']['transfer']['mean']:.3f}, best control {stats['stored']['best_control']:.3f}" if stats["stored"]["n"] else ""), flush=True)

        # row slice: validation donor-only facts, transfer only, map A fitted at each cell of the selected recipient layer's row
        slice_rows, slice_summary = [], {"mode": slice_mode}
        grid_A = [int(x) for x in s["grid_A"]]
        if slice_mode != "none":
            keep = (P["split"] == "val").to_numpy() & (np.ones(len(P), dtype=bool) if slice_mode == "all" else ~P["stored"].to_numpy())
            rows = np.flatnonzero(keep)
            if len(rows):
                for a in grid_A:
                    m_, _ = fitter.fit("A", a, lB)
                    res = swap(cat, [cat_pairs[i] for i in rows], m_.apply(donor_keys(a)[rows]), lB)
                    slice_rows.append(pd.DataFrame({"layer_A": a, "layer_B": lB, "donor_fact_id": P["fact_id"].to_numpy()[rows],
                                                    "stored": P["stored"].to_numpy()[rows], "success": res["successes"]}))
        g_val = pd.read_parquet(os.path.join(sweep_dir, "val_grid.parquet"))
        shared_row = g_val[g_val.layer_B == lB].sort_values("layer_A")
        if shared_row["layer_A"].tolist() != grid_A:
            raise RuntimeError(f"{name}: the saved row of layer_B {lB} is not the donor grid")
        slice_summary["shared"] = {"n": int(s["n_val_pairs"]), "by_layer_A": {str(a): float(v) for a, v in zip(shared_row["layer_A"], shared_row["acc"])},
                                   "peak_donor_depth": m3x.row_peak_depth(shared_row["layer_A"], shared_row["acc"], pair.n_layers_A)}
        if slice_rows:
            SL = pd.concat(slice_rows, ignore_index=True)
            SL.to_parquet(run.path("row_slice.parquet"), index=False)
            for gname, flag in (("stored", True), ("not_stored", False)):
                q = SL[SL["stored"] == flag]
                if len(q):
                    by = q.groupby("layer_A")["success"].mean().reindex(grid_A)
                    slice_summary[gname] = {"n": int(q["donor_fact_id"].nunique()), "by_layer_A": {str(a): float(v) for a, v in by.items()},
                                            "peak_donor_depth": m3x.row_peak_depth(grid_A, by.to_numpy(), pair.n_layers_A)}
                else:
                    slice_summary[gname] = {"n": 0}

        # step 4: map A's test transfer on the shared test facts at the cell primary LP selects
        lp = direction[name]["lp_cell"]
        cA, cB = int(lp["layer_A"]), int(lp["layer_B"])
        tc = s["template_cell"]
        if (cA, cB) == (lA, lB):
            succ, reuse = saved["success"].to_numpy(), "same cell as the validation-selected cell: the sweep's saved test outcomes are reused"
        elif (cA, cB) == (int(tc["layer_A"]), int(tc["layer_B"])):
            succ = pd.read_parquet(os.path.join(sweep_dir, "template_cell_test_outcomes.parquet"))["success"].to_numpy()
            reuse = "same cell as the template-selected cell: the sweep's saved test outcomes are reused"
        else:
            m_, _ = fitter.fit("A", cA, cB)
            succ, reuse = swap(test, test_pairs, m_.apply(pair.keys("A", test, cA)[test_d]), cB)["successes"], None
        pd.DataFrame({"donor_fact_id": saved["donor_fact_id"], "success": succ}).to_parquet(run.path("lp_cell_test_outcomes.parquet"), index=False)
        lp_cell = {"layer_A": cA, "layer_B": cB, "lp": lp["lp"], "val_transfer": lp["val_transfer"], "test": bootstrap_ci(succ, n_boot=n_boot, seed=seed),
                   "reused": reuse, "validation_cell_test": s["selected"]["test"], "template_cell": {"layer_A": int(tc["layer_A"]), "layer_B": int(tc["layer_B"]), "test": tc["test"]}}
        print(f"{name}: LP cell ({cA}, {cB}) test {lp_cell['test']['mean']:.3f} (validation cell {s['selected']['test']['mean']:.3f}, template cell {tc['test']['mean']:.3f})"
              f"  [{time.time() - t_pair:.0f} s]", flush=True)
        run.finish({"label": LABEL, "pair": name, "donor": d, "recipient": recipient, "layer_A": lA, "layer_B": lB, "n_layers_A": pair.n_layers_A,
                    "n_layers_B": pair.n_layers_B, "n_donor_only": int(len(D)), "n_paired": int(len(P)), "n_skipped_no_partner": int(len(skipped)),
                    "n_paired_by_split": {k: int(v) for k, v in P["split"].value_counts().items()},
                    "map_at_cell": {"s": float(mA.s), "n_excluded": int(info["n_excluded"]), "n_train_kept": int(info["n_train_kept"])},
                    "reproduction": repro, "groups": stats, "evaluable": bool(evaluable), "verdict_not_stored": verdict,
                    "shared_test_transfer_at_cell": s["selected"]["test"], "shared_self_swap_test_at_selected_layer": rj(os.path.join(sweep_dir, "self_swap.json")).get("test_at_selected_layer"),
                    "shared_best_control": s["best_control_acc"], "slice": slice_summary, "lp_cell": lp_cell,
                    "self_swap_on_stored_facts": self_swap_stored, "seconds": round(time.time() - t_pair, 1)})


# =================================================================================================
# Step 5: report and figure data (saved runs only)
# =================================================================================================
# Choices the expectation left open and limits of the result; written by hand, the numbers are in the tables above.
FLAGS = [
    "Question 2 rests on few pairs, all with the same donor. The checks class most donor-only facts as stored, so only the pairs listed as evaluable have at least 50 "
    "not-stored facts, and in each of them Llama-3.1-8B is the donor. The reading is judged on those alone, as fixed in step 1; the not-evaluable pairs are in the table "
    "with their numbers and enter no verdict.",
    "\"Not stored\" means failing all three checks, nothing more. Check (c) is passed far more often than (a) or (b), and the stored shares here are well above the post's 56%. "
    "A fact that fails all three may still be partly represented in the recipient; the self-swap and the controls on the same facts are the guard against that.",
    "On stored facts the self-swap is far from zero (see the table): the recipient's own key for a fact it does not recall under the standard prompt often makes it produce "
    "the answer in another prompt. On those facts transfer is not clearly above self-swap in several pairs.",
    "Row slice: the expectation under \"answer\" (the not-stored row peaks at least as late as the shared row) is not met in the three evaluable pairs; the count over all pairs "
    "is in the slice section. Rows of the not-evaluable pairs hold very few facts.",
    "Check (c), my reading of \"drawn with seed 0\": the relation's sorted distinct primary answers are put in one seeded order (numpy default_rng(0)) and each fact takes the "
    "first 49 that are not its own answer, so the facts of a relation share their candidates. A fact with a flagged candidate would have counted as not passing (c); none was flagged.",
    "Check (a): a fact with fewer than three eligible training examples skips the check, which counts as not passed (the skips are in the checks table). Generation in the checks uses "
    "the recall filter's batch size (32); the swaps use batch 64 as the sweeps do.",
    "Chance rate for donor-only facts: the share of the pair's shared facts of the same relation (all splits) that have the donor-only fact's answer, averaged over the facts. "
    "This is my adaptation of the sweeps' within-relation rate to facts that are not themselves among the shared facts.",
    "The \"address\" reading's median of transfer minus best control on stored facts is taken over all pairs with stored facts; the value over evaluable pairs only is given beside it.",
    "Each row-slice cell is its own run on validation donor-only facts only, so its batches differ from the selected-cell run on validation and test facts together; "
    "the Question 2 table does not use the slice.",
    "LP without exclusions reaches large negative values in cells where a validation key has a massive norm (`lp_no_exclusion` in direction_surfaces.csv); "
    "its ρ is rank-based and is reported as fixed, but its values are not comparable with the primary variant's.",
    "Recipient keys of donor-only facts were extracted in this run (batch 16, the generate-prefill path, stored as float16 like the cache) and kept in memory only; they are not saved.",
    "The time table counts the logged steps (wall-clock, model loading included). Writing code, tests and this report between steps is not in it.",
]


def arrow(p: str) -> str:
    return p.replace("__to__", "→")


def pct(x, nd: int = 1) -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{nd}f}"


def ci(c, nd: int = 1, signed: bool = False) -> str:
    if c is None:
        return "not run"
    f = (lambda v: f"{100 * v:+.{nd}f}") if signed else (lambda v: f"{100 * v:.{nd}f}")
    return f"{f(c['mean'])} [{f(c['lo'])}, {f(c['hi'])}]"


def dep(p: dict) -> str:
    return "undefined" if p.get("undefined") else f"({p['depth_A']:.2f}, {p['depth_B']:.2f})"


def k_times() -> list[tuple[str, int, int]]:
    out = []
    with open(os.path.join(LOGS, "gpu_time.log"), encoding="utf-8") as f:
        for line in f:
            m = re.match(r"END (K\S+) rc=(\d+) seconds=(\d+)", line)
            if m:
                out.append((m.group(1), int(m.group(2)), int(m.group(3))))
    return out


def commit_of(run_dir: str) -> str:
    g = rj(os.path.join(run_dir, "meta.json"))["git"]
    return g["commit"][:7] + (" (dirty)" if g["dirty"] else "")


def answer_tables() -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """(answer.csv rows, answer_slices.csv rows, per-pair summaries, per-recipient check summaries)."""
    rows, srows, summ, checks = [], [], {}, {}
    for m in m3.milestone3_models():
        p = os.path.join(ANSWER, "checks", f"{m}.json")
        if os.path.exists(p):
            checks[m] = rj(p)
    for name in m3.milestone3_pair_names():
        p = os.path.join(ANSWER, name, "summary.json")
        if not os.path.exists(p):
            continue
        a = rj(p)
        if "STOP" in a:
            raise RuntimeError(f"{name}: {a['STOP']}")
        summ[name] = a
        for gname in ("not_stored", "stored", "all"):
            g = a["groups"][gname]
            row = {"pair": name, "donor": a["donor"], "recipient": a["recipient"], "layer_A": a["layer_A"], "layer_B": a["layer_B"], "facts": gname, "n": g["n"]}
            if g["n"]:
                t, ss, c = g["transfer"], g["self_swap"], g["controls"]
                d = g.get("transfer_minus_self_swap")
                row.update({"transfer": 100 * t["mean"], "transfer_lo": 100 * t["lo"], "transfer_hi": 100 * t["hi"],
                            "self_swap": None if ss is None else 100 * ss["mean"], "self_swap_lo": None if ss is None else 100 * ss["lo"],
                            "self_swap_hi": None if ss is None else 100 * ss["hi"],
                            "random_map_max": 100 * c["random_map_max"], "shuffled": 100 * c["shuffled"], "recipient_mean": 100 * c["recipient_mean"],
                            "no_swap": 100 * c["no_swap"], "best_control": 100 * g["best_control"],
                            "transfer_minus_best_control": g["transfer_minus_best_control_points"],
                            "transfer_minus_max_self_swap_best_control": g.get("transfer_minus_max_self_swap_best_control_points"),
                            "transfer_minus_self_swap": None if d is None else 100 * d["mean"], "diff_lo": None if d is None else 100 * d["lo"],
                            "diff_hi": None if d is None else 100 * d["hi"],
                            "chance_within_relation": None if g["chance_within_relation"]["rate"] is None else 100 * g["chance_within_relation"]["rate"]})
            row.update({"shared_test_transfer": 100 * a["shared_test_transfer_at_cell"]["mean"],
                        "verdict": a["verdict_not_stored"] if gname == "not_stored" else "", "evaluable": a["evaluable"] if gname == "not_stored" else "",
                        "source": os.path.join(ANSWER, name, "summary.json")})
            rows.append(row)
        for gname in ("shared", "stored", "not_stored"):
            g = a["slice"].get(gname)
            if not g or not g.get("n"):
                continue
            for l, v in g["by_layer_A"].items():
                srows.append({"pair": name, "layer_B": a["layer_B"], "layer_A": int(l), "depth_A": depth_fraction(int(l), a["n_layers_A"]), "facts": gname,
                              "n": g["n"], "transfer": 100 * v, "peak_donor_depth_of_row": g["peak_donor_depth"]})
    return pd.DataFrame(rows), pd.DataFrame(srows), summ, checks


def q2_summary(summ: dict) -> dict:
    ev = [n for n, a in summ.items() if a["evaluable"]]
    with_stored = [n for n, a in summ.items() if a["groups"]["stored"]["n"] > 0]
    margins = [summ[n]["groups"]["stored"]["transfer_minus_best_control_points"] for n in with_stored]
    out = m3x.q2_reading([summ[n]["verdict_not_stored"] for n in ev], margins)
    out.update({"evaluable_pairs": ev, "not_evaluable_pairs": [n for n in summ if n not in ev], "n_pairs_run": len(summ),
                "pairs_with_stored_facts": with_stored,
                "median_stored_margin_over_evaluable_pairs": float(np.median([summ[n]["groups"]["stored"]["transfer_minus_best_control_points"]
                                                                              for n in ev if summ[n]["groups"]["stored"]["n"] > 0])) if ev else None})
    return out


def pooled_profile(SL: pd.DataFrame) -> pd.DataFrame:
    """Mean over pairs of transfer in donor-depth bins of width 0.1 (a pair's bin value = the mean of its cells in the bin)."""
    if SL.empty:
        return pd.DataFrame()
    SL = SL.assign(bin=np.minimum(np.ceil(SL["depth_A"] * 10 - 1e-9).astype(int) - 1, 9))
    per_pair = SL.groupby(["facts", "pair", "bin"])["transfer"].mean().reset_index()
    return per_pair.groupby(["facts", "bin"]).agg(transfer=("transfer", "mean"), n_pairs=("pair", "nunique")).reset_index()


def section() -> list[str]:
    import subprocess

    dsum = rj(os.path.join(DIRECTION, "summary.json"))
    A, SL, summ, checks = answer_tables()
    q1, pairs = dsum["question_1"], dsum["pairs"]
    L = [f"## Block K — direction without symmetry, and answer or address ({LABEL})", "",
         "Two questions on saved keys and the four Milestone 3 models. Nothing under `results/m1_*`, `results/m2_*`, `results/m3_*`, no registration and no "
         f"`DEVIATIONS.md` entry was changed; the only models loaded were Milestone 3 models. Every table is **{LABEL}**. Generated by `scripts/m3x_blockk.py report`.", "",
         f"### Expectation, as committed before any Block K computation (`{EXPECTATION}`, commit {PRE_K})", ""]
    text = subprocess.check_output(["git", "show", f"{PRE_K}:{EXPECTATION}"], text=True).rstrip("\n").split("\n")
    L += ["> " + l if l else ">" for l in text]

    # ---- Question 1 ----------------------------------------------------------------------------------------------------------
    L += ["", "### Question 1 — directional linear predictivity (step 2)", "",
          f"Run: `{DIRECTION}/` (commit {commit_of(DIRECTION)}; float64 on the GPU, {dsum['seconds_total']:.0f} s for the 24 pairs, no model loaded). "
          "LP = primary variant (α = 0.1, map A's dropped training facts left out of the fit, validation facts with a key above 5× the layer's median "
          "training-key norm left out of the evaluation). ρ = Spearman across grid cells with the pair's map A validation transfer surface; ρ_T, ρ_kNN (raw) and "
          "ρ_CKA (raw) are copied from `paper/data/pairs.csv`. Peaks are (donor depth, recipient depth); miss = distance from the LP peak to the pair's own transfer peak.", "",
          "| milestone | pair | ρ_LP | ρ_LP α=0.01 | ρ_LP α=1 | ρ_LP no exclusion | ρ_T | ρ_kNN | ρ_CKA | LP max | LP peak | transfer peak | miss | D/2 | miss < D/2 | reverse LP peak (same plane) | distance between the two LP peaks |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, x in pairs.items():
        r = x["rho_LP"]
        L.append(f"| {x['milestone']} | {arrow(n)} | {r['lp']:+.2f} | {r['lp_alpha_0.01']:+.2f} | {r['lp_alpha_1']:+.2f} | {r['lp_no_exclusion']:+.2f} | {x['rho_T']:+.2f} | "
                 f"{x['rho_kNN_raw']:+.2f} | {x['rho_CKA_raw']:+.2f} | {x['lp_max']['lp']:.2f} | {dep(x['lp_peak'])} | {dep(x['transfer_peak'])} | {x['miss']:.2f} | {x['D_over_2']:.2f} | "
                 f"{'yes' if x['miss'] < x['D_over_2'] else 'no'} | {dep(x['reverse_lp_peak'])} | {x['distance_between_directional_lp_peaks']:.2f} |")
    med = dsum["median_rho_LP_by_variant"]
    L.append(f"| | **median (24)** | **{med['lp']:+.2f}** | {med['lp_alpha_0.01']:+.2f} | {med['lp_alpha_1']:+.2f} | {med['lp_no_exclusion']:+.2f} | {dsum['median_rho']['rho_T']:+.2f} | "
             f"{dsum['median_rho']['rho_kNN_raw']:+.2f} | {dsum['median_rho']['rho_CKA_raw']:+.2f} | | | | {np.median([x['miss'] for x in pairs.values()]):.2f} | "
             f"{np.median([x['D_over_2'] for x in pairs.values()]):.2f} | {q1['n_miss_below_half_D']} of {q1['n_pairs']} | | "
             f"{np.median([x['distance_between_directional_lp_peaks'] for x in pairs.values()]):.2f} |")
    L += ["", "Cells: the LP-selected cell (argmax of primary LP, ties to the lowest layers) beside the validation-selected and template-selected cells. Transfer in points; "
          "test transfer with 95% bootstrap CI over test facts (Milestone 3 only; step 4).", "",
          "| milestone | pair | LP cell | LP there | val transfer at LP cell | val-selected cell | val transfer there | template cell | val transfer there | test at LP cell | test at val-selected cell | test at template cell |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, x in pairs.items():
        c, v, t = x["lp_cell"], x["validation_cell"], x["template_cell"]
        a = summ.get(n)
        test = ("–", "–", "–") if x["milestone"] == "M2" else (("not run",) * 3 if a is None else
                                                               (ci(a["lp_cell"]["test"]) + (" (saved outcomes reused)" if a["lp_cell"]["reused"] else ""),
                                                                ci(a["lp_cell"]["validation_cell_test"]), ci(a["lp_cell"]["template_cell"]["test"])))
        L.append(f"| {x['milestone']} | {arrow(n)} | ({c['layer_A']}, {c['layer_B']}) | {c['lp']:.2f} | {pct(c['val_transfer'])} | ({v['layer_A']}, {v['layer_B']}) | {pct(v['val_transfer'])} | "
                 f"({t['layer_A']}, {t['layer_B']}) | {pct(t['val_transfer'])} | {test[0]} | {test[1]} | {test[2]} |")
    bm = dsum["question_1_by_milestone_descriptive"]
    lp_val = [100 * x["lp_cell"]["val_transfer"] for x in pairs.values()]
    sel_val = [100 * x["validation_cell"]["val_transfer"] for x in pairs.values()]
    m3_done = [n for n in pairs if n in summ]
    L += ["", f"**Reading for Question 1, judged as fixed in step 1: {q1['reading']}.**", "",
          f"- Median ρ_LP over the 24 pairs: {q1['median_rho_LP']:+.2f} (thresholds: at least 0.70 for \"direction suffices\", below 0.40 for \"geometry misses even with direction\"). "
          f"By milestone (descriptive): Milestone 2 {bm['M2']['median_rho_LP']:+.2f}, Milestone 3 {bm['M3']['median_rho_LP']:+.2f}. "
          f"ρ_LP is negative in {sum(x['rho_LP']['lp'] < 0 for x in pairs.values())} of 24 pairs.",
          f"- The miss is below D/2 in {q1['n_miss_below_half_D']} of {q1['n_pairs']} pairs and at least D/2 in {q1['n_miss_at_least_half_D']} "
          f"({100 * q1['share_miss_at_least_half_D']:.0f}%; threshold 75%); undefined in {q1['n_miss_undefined']}. By milestone: at least D/2 in "
          f"{bm['M2']['n_miss_at_least_half_D']} of {bm['M2']['n_pairs']} (Milestone 2) and {bm['M3']['n_miss_at_least_half_D']} of {bm['M3']['n_pairs']} (Milestone 3).",
          f"- Secondary variants, median ρ: α = 0.01 {med['lp_alpha_0.01']:+.2f}; α = 1 {med['lp_alpha_1']:+.2f}; α = 0.1 without exclusions {med['lp_no_exclusion']:+.2f}. "
          f"For comparison (saved): median ρ_T {dsum['median_rho']['rho_T']:+.2f}, ρ_kNN raw {dsum['median_rho']['rho_kNN_raw']:+.2f}, ρ_CKA raw {dsum['median_rho']['rho_CKA_raw']:+.2f}.",
          f"- Where LP peaks: median LP peak (donor depth, recipient depth) = ({np.median([x['lp_peak']['depth_A'] for x in pairs.values()]):.2f}, "
          f"{np.median([x['lp_peak']['depth_B'] for x in pairs.values()]):.2f}); median transfer peak = ({np.median([x['transfer_peak']['depth_A'] for x in pairs.values()]):.2f}, "
          f"{np.median([x['transfer_peak']['depth_B'] for x in pairs.values()]):.2f}). The two directional LP peaks of an unordered pair are a median "
          f"{np.median([u['distance_between_directional_lp_peaks'] for u in dsum['unordered_pairs'].values()]):.2f} apart on the plane (the two transfer peaks: median D "
          f"{np.median([u['D'] for u in dsum['unordered_pairs'].values()]):.2f}).",
          f"- Validation transfer at the LP-selected cell: median {np.median(lp_val):.1f} points over the 24 pairs, against {np.median(sel_val):.1f} at the validation-selected cell "
          "(the latter is the maximum of the surface by construction)."
          + (f" Milestone 3 test transfer (median over {len(m3_done)} pairs): {np.median([100 * summ[n]['lp_cell']['test']['mean'] for n in m3_done]):.1f} at the LP cell, "
             f"{np.median([100 * summ[n]['lp_cell']['validation_cell_test']['mean'] for n in m3_done]):.1f} at the validation-selected cell, "
             f"{np.median([100 * summ[n]['lp_cell']['template_cell']['test']['mean'] for n in m3_done]):.1f} at the template cell." if m3_done else ""),
          f"- Validation facts left out of the evaluation by the 5× rule: at most {max(x['n_eval_left_out_max'] for x in pairs.values())} in any cell; "
          + "; ".join(f"{arrow(n)} up to {x['n_eval_left_out_max']} of {x['n_val']} ({x['n_cells_with_eval_left_out']} cells)" for n, x in pairs.items() if x["n_eval_left_out_max"] > 0) + ".", ""]

    # ---- checks ----------------------------------------------------------------------------------------------------------------
    L += ["### Question 2 — stored or not stored (step 3, checks on the recipient alone)", "",
          "Donor-only facts of a recipient = primary validation and test facts it does not recall and at least one of the other three Milestone 3 models recalls. "
          "(a) three in-context examples; (b) paraphrased prompt; (c) the correct answer ranks strictly first among up to 50 answers of the relation. "
          "Stored = passes at least one. The post reports 56% of its misses as stored (context only; other models, other facts).", "",
          "| recipient | donor-only facts | stored | pass (a) | pass (b) | pass (c) | skipped (a): fewer than 3 examples | skipped (b) | flagged in (c) | stored, LRE / CounterFact |", "|---|---|---|---|---|---|---|---|---|---|"]
    for m, c in checks.items():
        n = c["n_donor_only_union"]
        bs_ = c["by_source"]
        L.append(f"| {m} | {n} | {c['n_stored']} ({100 * c['share_stored']:.1f}%) | {c['n_pass_a']} ({100 * c['n_pass_a'] / n:.1f}%) | {c['n_pass_b']} ({100 * c['n_pass_b'] / n:.1f}%) | "
                 f"{c['n_pass_c']} ({100 * c['n_pass_c'] / n:.1f}%) | {c['n_skipped_a_fewer_than_3_examples']} | {c['n_skipped_b']} | {c['n_flagged_c']} | "
                 + " / ".join(f"{bs_[k]['n_stored']} of {bs_[k]['n']}" if k in bs_ else "–" for k in ("lre", "counterfact")) + " |")
    reasons: dict[str, int] = {}
    for c in checks.values():
        for k, v in c["b_skip_reasons"].items():
            reasons[k] = reasons.get(k, 0) + v
    L += ["", "Per-fact results (which checks passed, prompts, continuations, rank of the correct answer): `results/m3x_answer/checks/<recipient>.parquet`. "
          + ("Reasons for skipping (b), summed over recipients: " + "; ".join(f"{k}: {v}" for k, v in reasons.items()) + "." if reasons else "No fact skipped check (b)."), ""]

    # ---- Question 2 table ----------------------------------------------------------------------------------------------------
    L += ["### Question 2 — transfer on donor-only facts at map A's validation-selected cell (step 3)", "",
          "Each donor-only fact's mapped key is inserted into a recipient prompt of another subject (a shared fact of the same relation and split with another answer; "
          "pairing seed 0); success = the recipient's continuation starts with the donor-only fact's answer. Points, 95% bootstrap CI over facts (1,000 resamples); "
          "the difference to self-swap is paired. Best control = largest of random map (max of 5 seeds), shuffled, recipient mean, no swap, on the same facts. "
          f"A pair is evaluable with at least {MIN_NOT_STORED} not-stored facts.", "",
          "| pair | cell | facts | n | transfer | self-swap | random max | shuffled | recipient mean | no swap | best control | transfer − max(self-swap, best control) | transfer − self-swap (paired) | chance | shared-fact test transfer at the cell | verdict |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, a in summ.items():
        for gname in ("not_stored", "stored"):
            g = a["groups"][gname]
            if not g["n"]:
                L.append(f"| {arrow(n)} | ({a['layer_A']}, {a['layer_B']}) | {gname.replace('_', ' ')} | 0 | – | – | – | – | – | – | – | – | – | – | {pct(a['shared_test_transfer_at_cell']['mean'])} | "
                         f"{a['verdict_not_stored'] if gname == 'not_stored' else ''} |")
                continue
            c = g["controls"]
            mg = g.get("transfer_minus_max_self_swap_best_control_points")
            L.append(f"| {arrow(n)} | ({a['layer_A']}, {a['layer_B']}) | {gname.replace('_', ' ')} | {g['n']} | {ci(g['transfer'])} | {ci(g['self_swap'])} | {pct(c['random_map_max'])} | "
                     f"{pct(c['shuffled'])} | {pct(c['recipient_mean'])} | {pct(c['no_swap'])} | {pct(g['best_control'])} | {'–' if mg is None else f'{mg:+.1f}'} | "
                     f"{ci(g.get('transfer_minus_self_swap'), signed=True)} | {pct(g['chance_within_relation']['rate'])} | {pct(a['shared_test_transfer_at_cell']['mean'])} | "
                     f"{a['verdict_not_stored'] if gname == 'not_stored' else ''} |")
    if summ:
        q2 = q2_summary(summ)
        ns = [a["groups"]["not_stored"] for a in summ.values() if a["groups"]["not_stored"]["n"]]
        st = [a["groups"]["stored"] for a in summ.values() if a["groups"]["stored"]["n"]]
        evs = [summ[n]["groups"]["not_stored"] for n in q2["evaluable_pairs"]]
        rep = [a["reproduction"] for a in summ.values()]
        L += ["", f"**Reading for Question 2, judged as fixed in step 1: {q2['reading']}.**", "",
              f"- Evaluable pairs (at least {MIN_NOT_STORED} not-stored donor-only facts): {q2['n_evaluable']} of {q2['n_pairs_run']}. Verdicts: answer carried {q2['n_answer_carried']}, "
              f"address only {q2['n_address_only']}, mixed {q2['n_mixed']}."
              + (" Not evaluable: " + ", ".join(f"{arrow(n)} ({summ[n]['groups']['not_stored']['n']} not-stored facts)" for n in q2["not_evaluable_pairs"]) + "." if q2["not_evaluable_pairs"] else ""),
              (f"- Not-stored facts, evaluable pairs (median over pairs): transfer {np.median([100 * g['transfer']['mean'] for g in evs]):.1f}, self-swap "
               f"{np.median([100 * g['self_swap']['mean'] for g in evs]):.1f}, best control {np.median([100 * g['best_control'] for g in evs]):.1f}, "
               f"transfer − max(self-swap, best control) {np.median([g['transfer_minus_max_self_swap_best_control_points'] for g in evs]):+.1f} points "
               f"(range {min(g['transfer_minus_max_self_swap_best_control_points'] for g in evs):+.1f} to {max(g['transfer_minus_max_self_swap_best_control_points'] for g in evs):+.1f}); "
               f"the paired CI of transfer − self-swap lies above zero in {sum(g['transfer_minus_self_swap']['lo'] > 0 for g in evs)} of {len(evs)}.") if evs else "- No evaluable pair.",
              f"- Stored facts (the post's dark-memory comparison; its figure is 18% with no control above 1.1%): median transfer {np.median([100 * g['transfer']['mean'] for g in st]):.1f} "
              f"(range {min(100 * g['transfer']['mean'] for g in st):.1f} to {max(100 * g['transfer']['mean'] for g in st):.1f}), median best control "
              f"{np.median([100 * g['best_control'] for g in st]):.1f}; median transfer − best control {q2['median_stored_transfer_minus_best_control']:+.1f} points over the "
              f"{len(q2['pairs_with_stored_facts'])} pairs with stored facts (the quantity the \"address\" reading requires to be at least 10)."
              + (f" Over the evaluable pairs only: {q2['median_stored_margin_over_evaluable_pairs']:+.1f}." if q2["median_stored_margin_over_evaluable_pairs"] is not None else ""),
              f"- For scale: shared-fact test transfer at the same cells, median {np.median([100 * a['shared_test_transfer_at_cell']['mean'] for a in summ.values()]):.1f}; "
              f"transfer on all donor-only facts, median {np.median([100 * a['groups']['all']['transfer']['mean'] for a in summ.values()]):.1f}.",
              f"- Donor-only facts without a partner (no shared fact of the same relation and split with another answer), skipped: "
              + "; ".join(f"{arrow(n)} {a['n_skipped_no_partner']} of {a['n_donor_only']}" for n, a in summ.items()) + ".",
              f"- Procedure check: map A refitted at the selected cell and re-run on the shared test facts reproduces the sweep's saved per-fact outcomes with "
              f"{sum(r['n_flipped'] for r in rep)} outcomes changed in total over {len(rep)} pairs ({sum(r['n'] for r in rep)} test pairs).", ""]

        # ---- slices ------------------------------------------------------------------------------------------------------------
        L += ["### Row slice — transfer along the selected recipient layer's row (validation donor-only facts)", "",
              "Map A fitted at each donor grid layer exactly as in the sweep; transfer only. Shared = the sweep's saved validation transfer on the same row. "
              "Peak donor depth = centroid of the row's cells with transfer at least 90% of the row's maximum.", "",
              "| pair | recipient layer | shared: n, peak donor depth, row max | stored: n, peak donor depth, row max | not stored: n, peak donor depth, row max | not-stored peak at least as late as shared |", "|---|---|---|---|---|---|"]
        later = []
        for n, a in summ.items():
            sl = a["slice"]

            def cell(k):
                g = sl.get(k)
                if not g or not g.get("n"):
                    return "not run" if (sl["mode"] == "none" or (sl["mode"] == "not_stored" and k == "stored")) else "no facts"
                return f"{g['n']}, {g['peak_donor_depth']:.2f}, {100 * max(g['by_layer_A'].values()):.1f}"
            g_ns, g_sh = sl.get("not_stored"), sl["shared"]
            ok = None if not g_ns or not g_ns.get("n") or np.isnan(g_ns["peak_donor_depth"]) else bool(g_ns["peak_donor_depth"] >= g_sh["peak_donor_depth"])
            if ok is not None:
                later.append(ok)
            L.append(f"| {arrow(n)} | {a['layer_B']} | {cell('shared')} | {cell('stored')} | {cell('not_stored')} | {'–' if ok is None else ('yes' if ok else 'no')} |")
        prof = pooled_profile(SL)
        if not prof.empty:
            L += ["", "Pooled profile: mean over pairs of transfer (points) in donor-depth bins of width 0.1 (a pair's bin value is the mean of its cells in the bin; "
                  "pairs with no facts in a group are left out of that group's mean).", "",
                  "| donor depth | " + " | ".join(f"{b / 10:.1f}–{(b + 1) / 10:.1f}" for b in range(10)) + " | pairs |", "|---|" + "---|" * 11]
            for k in ("shared", "stored", "not_stored"):
                q = prof[prof["facts"] == k].set_index("bin")
                if len(q):
                    L.append(f"| {k.replace('_', ' ')} | " + " | ".join(f"{q.loc[b, 'transfer']:.1f}" if b in q.index else "–" for b in range(10)) + f" | {int(q['n_pairs'].max())} |")
        L += ["", f"- The not-stored row peaks at a donor depth at least as late as the shared-fact row in {sum(later)} of {len(later)} pairs with not-stored validation facts "
              "(the expectation under \"answer\").", ""]

    # ---- plain statements, time, flags --------------------------------------------------------------------------------------------
    times = k_times()
    total = sum(t for _, _, t in times)
    L += ["### GPU time (Block K)", "", f"From `{LOGS}/gpu_time.log` (wall-clock seconds, model loading included); entries named `K…`.", "", "| run | seconds |", "|---|---|"]
    L += [f"| {n}{'' if rc == 0 else f' (rc={rc})'} | {t} |" for n, rc, t in times]
    L += [f"| **total** | **{total}** ({total / 60:.1f} min of the {CAP_SECONDS // 60} min cap) |", ""]
    L += ["### Flags (Block K)", ""] + [f"{i}. {t}" for i, t in enumerate(FLAGS, 1)]
    return L


README_K = """
## Block K files (exploratory, after Milestone 3)

Written by `scripts/m3x_blockk.py report` at commit {commit} from saved runs only. Definitions: `notes/m3x_blockk_expectation.md` (commit {pre}).
Transfer and controls are in points (0–100); LP and ρ are unitless; depth = (layer + 1) / layers.

| file | content | source |
|---|---|---|
| direction.csv | one row per directed pair of both milestones ({n_dir} rows): Spearman ρ across grid cells between each linear-predictivity variant (`rho_lp` = primary: α = 0.1 with map A's exclusions; `rho_lp_alpha_0.01`, `rho_lp_alpha_1`, `rho_lp_no_exclusion`) and the map A validation transfer surface; `rho_T`, `rho_mknn_raw`, `rho_cka_raw` copied from pairs.csv; LP peak and transfer peak (centroid of cells at least 90% of the maximum; donor depth, recipient depth); `miss` = distance between them, `D`, `D_over_2` from peaks.csv; the LP-selected cell with its LP and validation transfer; validation-selected and template-selected cells; for Milestone 3, test transfer at the three cells with 95% bootstrap CI (`lp_cell_test_reused` says when saved outcomes were reused); the reverse-direction LP peak on the same axes and the distance between the two directional LP peaks | `results/m3x_direction/summary.json`, `results/m3x_answer/<pair>/summary.json` (`lp_cell`) |
| direction_surfaces.csv | one row per pair and grid cell ({n_surf} rows): `lp` (primary), `lp_alpha_0.01`, `lp_alpha_1`, `lp_no_exclusion`, `lp_reverse` (LP of the opposite direction at the same pair of layers), `val_transfer_A` (fraction), `n_fit` (training facts in the fit), `n_eval`, `n_eval_left_out` (validation facts left out by the 5× rule), `n_val` | `results/m3x_direction/surfaces.parquet` |
| answer.csv | one row per Milestone 3 pair and group of donor-only facts (`not_stored`, `stored`, `all`): n, transfer, self-swap, the controls and the best control, transfer − max(self-swap, best control), the paired difference transfer − self-swap with its CI, the within-relation chance rate, the shared-fact test transfer at the same cell, and the verdict (not-stored rows) | `results/m3x_answer/<pair>/summary.json` |
| answer_slices.csv | per Milestone 3 pair, donor grid layer and group (`shared` = the sweep's validation facts, `stored`, `not_stored` = validation donor-only facts): transfer along the row of the selected recipient layer, with the row's peak donor depth | `results/m3x_answer/<pair>/summary.json` (`slice`), `results/m3_sweep/A_outlier_excluded/<pair>/val_grid.parquet` |
"""


def cmd_report() -> None:
    dsum = rj(os.path.join(DIRECTION, "summary.json"))
    A, SL, summ, _ = answer_tables()
    rows = []
    for n, x in dsum["pairs"].items():
        a = summ.get(n)
        r = x["rho_LP"]
        rows.append({"milestone": x["milestone"], "pair": n, "donor": x["donor"], "recipient": x["recipient"], "rho_lp": r["lp"], "rho_lp_alpha_0.01": r["lp_alpha_0.01"],
                     "rho_lp_alpha_1": r["lp_alpha_1"], "rho_lp_no_exclusion": r["lp_no_exclusion"], "rho_T": x["rho_T"], "rho_mknn_raw": x["rho_kNN_raw"],
                     "rho_cka_raw": x["rho_CKA_raw"], "lp_max": x["lp_max"]["lp"], "lp_peak_depth_A": x["lp_peak"]["depth_A"], "lp_peak_depth_B": x["lp_peak"]["depth_B"],
                     "transfer_peak_depth_A": x["transfer_peak"]["depth_A"], "transfer_peak_depth_B": x["transfer_peak"]["depth_B"], "miss": x["miss"], "D": x["D"],
                     "D_over_2": x["D_over_2"], "miss_below_D_over_2": bool(x["miss"] < x["D_over_2"]),
                     "lp_layer_A": x["lp_cell"]["layer_A"], "lp_layer_B": x["lp_cell"]["layer_B"], "lp_at_lp_cell": x["lp_cell"]["lp"],
                     "lp_cell_val_transfer": 100 * x["lp_cell"]["val_transfer"],
                     "val_layer_A": x["validation_cell"]["layer_A"], "val_layer_B": x["validation_cell"]["layer_B"], "val_cell_val_transfer": 100 * x["validation_cell"]["val_transfer"],
                     "lp_at_val_cell": x["validation_cell"]["lp"],
                     "template_layer_A": x["template_cell"]["layer_A"], "template_layer_B": x["template_cell"]["layer_B"],
                     "template_cell_val_transfer": 100 * x["template_cell"]["val_transfer"],
                     **({"lp_cell_test_transfer": 100 * a["lp_cell"]["test"]["mean"], "lp_cell_test_lo": 100 * a["lp_cell"]["test"]["lo"], "lp_cell_test_hi": 100 * a["lp_cell"]["test"]["hi"],
                         "lp_cell_test_reused": a["lp_cell"]["reused"] or "", "val_cell_test_transfer": 100 * a["lp_cell"]["validation_cell_test"]["mean"],
                         "template_cell_test_transfer": 100 * a["lp_cell"]["template_cell"]["test"]["mean"]} if a else {}),
                     "reverse_lp_peak_depth_A": x["reverse_lp_peak"]["depth_A"], "reverse_lp_peak_depth_B": x["reverse_lp_peak"]["depth_B"],
                     "distance_between_directional_lp_peaks": x["distance_between_directional_lp_peaks"], "n_eval_left_out_max": x["n_eval_left_out_max"]})
    Dr = pd.DataFrame(rows)
    Dr.to_csv(os.path.join(DATA, "direction.csv"), index=False)
    S = pd.read_parquet(os.path.join(DIRECTION, "surfaces.parquet"))
    S.to_csv(os.path.join(DATA, "direction_surfaces.csv"), index=False)
    A.to_csv(os.path.join(DATA, "answer.csv"), index=False)
    SL.to_csv(os.path.join(DATA, "answer_slices.csv"), index=False)
    if summ:
        with open(os.path.join(ANSWER, "readings.json"), "w", encoding="utf-8") as f:
            json.dump({"label": LABEL, "expectation_commit": PRE_K, "question_1": dsum["question_1"], "question_2": q2_summary(summ)}, f, indent=2)
    sec = section()
    with open(NOTES, encoding="utf-8") as f:
        text = f.read()
    head = re.split(r"^## Block K", text, maxsplit=1, flags=re.M)[0].rstrip("\n")
    with open(NOTES, "w", encoding="utf-8") as f:
        f.write(head + "\n\n" + "\n".join(sec) + "\n")
    rp = os.path.join(DATA, "README.md")
    with open(rp, encoding="utf-8") as f:
        readme = re.split(r"^## Block K files", f.read(), maxsplit=1, flags=re.M)[0].rstrip("\n") + "\n"
    with open(rp, "w", encoding="utf-8") as f:
        f.write(readme + README_K.format(commit=git_commit()["commit"], pre=PRE_K, n_dir=len(Dr), n_surf=len(S)))
    print(f"{NOTES}: Block K section, {len(sec)} lines; paper/data: direction.csv {len(Dr)}, direction_surfaces.csv {len(S)}, answer.csv {len(A)}, answer_slices.csv {len(SL)} rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["lp", "answer", "report"])
    ap.add_argument("--cache-root", default="cache/keys")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--recipient", default=None, help="answer: the Milestone 3 recipient model to load")
    ap.add_argument("--slice", default="all", choices=["all", "not_stored", "none"], help="answer: row slice on all validation donor-only facts, "
                    "on not-stored ones only, or not at all (the cap rule's first two drops)")
    ap.add_argument("--no-self-swap-stored", action="store_true", help="answer: skip the self-swap on stored facts (the cap rule's third drop)")
    args = ap.parse_args()
    if args.command == "lp":
        cmd_lp(args.cache_root, args.device)
    elif args.command == "answer":
        if not args.recipient:
            raise SystemExit("answer needs --recipient")
        cmd_answer(args.cache_root, args.recipient, args.slice, not args.no_self_swap_stored)
    else:
        cmd_report()
