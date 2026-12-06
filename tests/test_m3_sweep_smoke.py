"""End-to-end smoke test of scripts/m3_sweep.py on the tiny random Llama (CPU): the script runs through the grid,
both maps, test, controls, noise floor, seeded completion and summaries, and its outputs have the expected form.
The tiny model transfers nothing, so the numbers mean nothing; the stop rules are switched off for this run."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from conftest import ROOT, TINY_MODEL


@pytest.mark.hf
def test_m3_sweep_runs_end_to_end_on_the_tiny_model(tiny_model_and_tokenizer, tmp_path):
    from pkt.keys import extract_keys, to_float16_checked

    model, tok = tiny_model_and_tokenizer
    rng = np.random.default_rng(0)
    rows = []
    for rel in ("r1", "r2"):
        for i in range(45):
            subj = f"Subject{rel}{i}" if i % 9 else f"X{i}"
            prompt = f"{subj} is located in" if rel == "r1" else f"The capital city of {subj} is"
            start = prompt.index(subj)
            rows.append({"fact_id": f"{rel}::{subj}", "relation": rel, "subject": subj, "object": f"answer{i % 7}",
                         "split": ["train", "train", "train", "val", "test"][i % 5], "prompt": prompt,
                         "subj_start": start, "subj_end": start + len(subj), "primary": True, "source": "lre"})
    facts = pd.DataFrame(rows)
    (tmp_path / "facts").mkdir()
    facts.to_parquet(tmp_path / "facts" / "facts.parquet", index=False)
    for m in ("olmo-2-7b", "llama-3.1-8b"):
        d = tmp_path / "cache" / m
        d.mkdir(parents=True)
        for rel, sub in facts.groupby("relation"):
            sub = sub.reset_index(drop=True)
            keys, pos = extract_keys(model, tok, sub["prompt"].tolist(), list(zip(sub["subj_start"], sub["subj_end"])), batch_size=16)
            arr = to_float16_checked(keys)
            if m == "olmo-2-7b":  # a donor with a few very large keys, so that map A drops facts and differs from map F
                arr = arr.astype(np.float32)
                arr[::9] *= 40.0
                arr = arr.astype(np.float16)
            np.save(d / f"{rel}.npy", arr)
            sub[["fact_id", "subject", "object", "split"]].assign(row=range(len(sub)), position=pos.numpy()).to_parquet(
                d / f"{rel}.index.parquet", index=False)
    with open(os.path.join(ROOT, "configs", "m3_sweep.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.update(template=os.path.join(ROOT, cfg["template"]))
    cfg.update(facts_run=str(tmp_path / "facts"), cache_root=str(tmp_path / "cache"), out_root=str(tmp_path / "out"), n_boot=50)
    with open(tmp_path / "cfg.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "m3_sweep.py"), "--config", str(tmp_path / "cfg.yaml"), "--donor", "olmo-2-7b",
           "--recipient", "llama-3.1-8b", "--hf-id", TINY_MODEL, "--device", "cpu", "--ignore-stop-rules"]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    out = {v: tmp_path / "out" / d / "olmo-2-7b__to__llama-3.1-8b" for v, d in (("A", "A_outlier_excluded"), ("F", "F_span_frobenius"))}
    sA = json.load(open(out["A"] / "summary.json"))
    sF = json.load(open(out["F"] / "summary.json"))
    assert sA["n_cells"] == 4 and sA["grid_A"] == [0, 1] and sA["map"] == "A" and sF["map"] == "F"
    for key in ("selected", "criteria", "controls", "best_control_acc", "noise_floor", "seeded_completion_test_at_A_cell",
                "self_swap_reference_test", "same_relation_chance_rate", "template_cell", "peak", "delta", "map_F", "shared_facts"):
        assert key in sA, key
    assert len(sA["controls"]["random_map_per_seed"]) == 5
    assert [sA["template_cell"]["layer_A"], sA["template_cell"]["layer_B"]] == [1, 0]  # depths 1.0 and 0.5 on a 2-layer model
    assert sA["map_at_selected"]["n_excluded"] > 0 and sA["n_cells_with_excluded_keys"] == 4
    gA, gF = pd.read_parquet(out["A"] / "val_grid.parquet"), pd.read_parquet(out["F"] / "val_grid.parquet")
    assert len(gA) == 4 and len(gF) == 4 and not gA["same_map"].any()
    assert (gA["s"] != gF["s"]).all()  # the large keys inflate map F's Frobenius scale
    oA = pd.read_parquet(out["A"] / "val_outcomes.parquet")
    assert len(oA) == 4 * sA["n_val_pairs"]
    for name in ("self_swap.json", "controls.json", "noise_floor.json", "seeded_completion.json", "selected.json",
                 "test_outcomes.parquet", "val_pairs.parquet", "meta.json", "config.yaml"):
        assert (out["A"] / name).exists(), name
    assert (out["F"] / "test_outcomes.parquet").exists()
    # a second call resumes from the saved grid and reproduces the summary's selection
    res2 = subprocess.run(cmd + ["--resume"], cwd=ROOT, capture_output=True, text=True)
    assert res2.returncode == 0, res2.stdout[-2000:] + res2.stderr[-2000:]
    assert "resuming: 4 cells done" in res2.stdout
    assert json.load(open(out["A"] / "summary.json"))["selected"]["layer_A"] == sA["selected"]["layer_A"]
