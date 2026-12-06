#!/usr/bin/env python
"""Milestone 3, step 3: identity-patch check of one model on the GPU (Registration 3, Section 4, "Computation").

A model's own key, read at the last subject token with the block-output hook and written back at the same
position and layer, must leave the greedy continuation identical to the unpatched run. Checked on the three
prompts of tests/test_real_models.py and on a seeded sample of fact prompts, at every layer, in batches (left
padding) as the sweep runs them. Also: keys survive float16 storage exactly, and the hook reads the tensor
transformers exposes as hidden_states[layer + 1] (cosine > 0.999).

The default attention implementation is tried first; if the check fails, the model is reloaded with eager
attention and checked again. The outcome of each attempt is saved. Exit code 1 if both fail.
Output: results/m3_identity/<model>/summary.json, config.yaml, meta.json.
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time

import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.keys import extract_keys, to_float16_checked  # noqa: E402
from pkt.models import get_decoder_blocks, load_model_and_tokenizer  # noqa: E402
from pkt.patching import PatchSpec, greedy_generate  # noqa: E402
from pkt.positions import encode_batch  # noqa: E402
from pkt.run import resolve_model, start_run  # noqa: E402

FACTS = "results/m1_facts_v2/facts.parquet"
FIXED = [("The capital city of {} is", "France"), ("{} is headquartered in the city of", "AT&T"), ("{}'s father is named", "Barack Obama")]


def check(model, tok, prompts: list[str], spans: list[tuple[int, int]], batch_size: int) -> dict:
    n_layers = len(get_decoder_blocks(model))
    keys, _ = extract_keys(model, tok, prompts, spans, batch_size=batch_size)
    arr = to_float16_checked(keys)
    exact16 = bool((torch.from_numpy(arr.astype("float32")) == keys.float()).all())
    base = greedy_generate(model, tok, prompts, max_new_tokens=8, batch_size=batch_size)
    mismatches, hook_calls_ok = [], True
    for layer in range(n_layers):
        spec = PatchSpec(layer=layer, spans=spans, values=keys[:, layer])
        patched = greedy_generate(model, tok, prompts, max_new_tokens=8, batch_size=batch_size, patch=spec)
        n_batches = (len(prompts) + batch_size - 1) // batch_size
        hook_calls_ok &= spec.n_calls == n_batches
        bad = [i for i, (a, b) in enumerate(zip(patched, base)) if a != b]
        if bad:
            mismatches.append({"layer": layer, "n_differing": len(bad), "example": [prompts[bad[0]], base[bad[0]], patched[bad[0]]]})
    # the hook reads hidden_states[layer + 1] (first batch only; a plain forward pass may differ by bf16 rounding)
    b = min(batch_size, len(prompts))
    enc = encode_batch(tok, prompts[:b], spans[:b])
    dev = next(model.parameters()).device
    with torch.no_grad():
        out = model(input_ids=enc.input_ids.to(dev), attention_mask=enc.attention_mask.to(dev), output_hidden_states=True)
    rows = torch.arange(b)
    min_cos = min(float(torch.nn.functional.cosine_similarity(
        keys[:b, l].float(), out.hidden_states[l + 1][rows, enc.positions.to(dev)].float().cpu(), dim=1).min()) for l in range(n_layers - 1))
    ok = exact16 and not mismatches and hook_calls_ok and min_cos > 0.999 and any(c.strip() for c in base)
    return {"pass": bool(ok), "n_prompts": len(prompts), "n_layers_checked": n_layers, "float16_round_trip_exact": exact16,
            "layers_with_mismatch": mismatches, "hook_fired_once_per_batch": bool(hook_calls_ok),
            "min_cosine_with_hidden_states": min_cos, "example_unpatched": base[:3]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-facts", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out-root", default="results/m3_identity")
    args = ap.parse_args()
    entry = resolve_model("configs/models.yaml", args.model)
    run = start_run(os.path.join(args.out_root, args.model), {"step": "m3_identity_check", "model": args.model, "hf_id": entry["hf_id"],
                    "n_facts": args.n_facts, "batch_size": args.batch_size, "facts": FACTS}, seed=0, force=True)
    facts = pd.read_parquet(FACTS)
    facts = facts[facts["primary"]].sample(n=args.n_facts, random_state=0)
    fixed_p = [t.replace("{}", s, 1) for t, s in FIXED]
    fixed_s = [(t.index("{}"), t.index("{}") + len(s)) for t, s in FIXED]
    t0 = time.time()
    attempts = {}
    for attn in (None, "eager"):
        model, tok = load_model_and_tokenizer(entry["hf_id"], device="cuda", dtype=torch.bfloat16, attn_implementation=attn)
        used = getattr(model.config, "_attn_implementation", None)
        res = {"attn_implementation_requested": attn or "default", "attn_implementation_used": used,
               "fixed_prompts": check(model, tok, fixed_p, fixed_s, batch_size=3),
               "fact_sample": check(model, tok, facts["prompt"].tolist(), list(zip(facts["subj_start"].tolist(), facts["subj_end"].tolist())), args.batch_size)}
        res["pass"] = res["fixed_prompts"]["pass"] and res["fact_sample"]["pass"]
        attempts[attn or "default"] = res
        if attn is None:
            run.record_runtime(model, tok, batch_size=args.batch_size)
        print(f"{args.model} attention={attn or 'default'} ({used}): {'PASS' if res['pass'] else 'FAIL'}  "
              f"{res['fact_sample']['layers_with_mismatch'][:2]}  {time.time() - t0:.0f}s", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        if res["pass"]:
            break
    passed = [k for k, r in attempts.items() if r["pass"]]
    run.finish({"model": args.model, "hf_id": entry["hf_id"], "attempts": attempts, "pass": bool(passed),
                "attention_to_use": passed[0] if passed else None, "seconds": round(time.time() - t0, 1)})
    if not passed:
        raise SystemExit(1)
