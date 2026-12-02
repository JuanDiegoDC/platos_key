"""GPU, small: the random-rotation control stays below 3% on one pair. Needs cached keys from step 3 for
qwen2.5-1.5b and granite-3.1-2b and a CUDA device; skips otherwise."""
from __future__ import annotations

import os

import pytest
import torch

pytestmark = pytest.mark.gpu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache", "keys")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_random_rotation_control_below_3_percent():
    from pkt.evaluate import load_pair, make_pairing, run_swap
    from pkt.maps import fit_procrustes, random_rotation_map
    from pkt.models import load_model_and_tokenizer
    from pkt.run import resolve_model

    donor, recipient = "qwen2.5-1.5b", "granite-3.1-2b"
    if not (os.path.isdir(os.path.join(CACHE, donor)) and os.path.isdir(os.path.join(CACHE, recipient))):
        pytest.skip("cached keys for the pair not found; run steps 2-3 first")
    from pkt.run import load_yaml

    facts_run = load_yaml(os.path.join(ROOT, "configs", "m1_sweep.yaml"))["facts_run"]  # same facts as step 04
    pair = load_pair(CACHE, donor, recipient, os.path.join(ROOT, facts_run, "facts.parquet"))
    entry = resolve_model(os.path.join(ROOT, "configs", "models.yaml"), recipient)
    model, tok = load_model_and_tokenizer(entry["hf_id"], device="cuda")
    lA, lB = pair.n_layers_A // 4, pair.n_layers_B // 4
    train, val = pair.facts("train"), pair.facts("val")
    fitted = fit_procrustes(pair.keys("A", train, lA), pair.keys("B", train, lB))
    pairs = make_pairing(val, seed=0)[:200]
    ctrl = random_rotation_map(fitted, seed=0)
    values = ctrl.apply(pair.keys("A", val, lA)[[d for d, _ in pairs]])
    res = run_swap(model, tok, val, pairs, values, layer_B=lB, batch_size=32)
    assert res["acc"] < 0.03, res["acc"]
