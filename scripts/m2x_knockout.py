#!/usr/bin/env python
"""Block F (exploratory, after Milestone 2), step 2e(ii): attention knockout for one model, eager attention.

On the model's validation facts (primary facts it recalls, split val): block attention from every later position
(the rest of the prompt and every generated token) to the last subject token at every layer from ℓ upward, for
each ℓ on the model's grid, and score recall with the Registration 2 recall rule (greedy, 8 new tokens,
continuation starts with the answer). Secondary curve: block all subject tokens. Baseline: the same decoding with
no blocking (eager attention; the Milestone 2 recall filter ran three of the four models with the default
attention, so the baseline is re-measured here rather than assumed to be 100%).

Reading counts as finished at the lowest ℓ for which blocking from ℓ upward keeps at least 90% of normal recall.
Outputs in <out-root>/<model>/: curves.parquet (target, from_layer, recall, n), outcomes.parquet, summary.json.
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
from pkt.evaluate import depth_fraction, layer_grid, starts_with_answer  # noqa: E402
from pkt.m2x import knockout_generate, reading_finished_layer  # noqa: E402
from pkt.models import load_model_and_tokenizer  # noqa: E402
from pkt.patching import greedy_generate  # noqa: E402
from pkt.pipeline import model_keys  # noqa: E402
from pkt.run import load_yaml, resolve_model, start_run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m2_sweep.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-root", default="results/m2x/knockout")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    seed, bs, mnt = int(cfg["seed"]), int(cfg["batch_size"]), int(cfg["max_new_tokens"])
    entry = resolve_model("configs/models.yaml", args.model)
    run = start_run(os.path.join(args.out_root, args.model),
                    {**cfg, "step": "m2x_knockout", "label": "exploratory (after Milestone 2)", "model": args.model,
                     "attn_implementation": "eager"}, seed=seed, force=args.force)
    val = model_keys(cfg["cache_root"], args.model, os.path.join(cfg["facts_run"], "facts.parquet")).facts("val")
    prompts, answers = val["prompt"].tolist(), val["object"].tolist()
    spans = list(zip(val["subj_start"].tolist(), val["subj_end"].tolist()))
    model, tok = load_model_and_tokenizer(entry["hf_id"], device="cuda", dtype=torch.bfloat16, attn_implementation="eager")
    run.record_runtime(model, tok, batch_size=bs)
    n_layers = len(model.model.layers)
    grid = layer_grid(n_layers, 1.0)
    t0 = time.time()

    def score(conts) -> np.ndarray:
        return np.array([starts_with_answer(c, a) for c, a in zip(conts, answers)], dtype=bool)

    base_conts = knockout_generate(model, tok, prompts, spans, None, "last", mnt, bs)
    if base_conts != greedy_generate(model, tok, prompts, max_new_tokens=mnt, batch_size=bs):
        raise RuntimeError("knockout_generate without blocking differs from greedy_generate")
    base = score(base_conts)
    print(f"{args.model}: {len(val)} validation facts, normal recall (eager, no blocking) {base.mean():.3f}", flush=True)
    rows, frames = [], [pd.DataFrame({"target": "none", "from_layer": -1, "fact_id": val["fact_id"], "success": base})]
    for which in ("last", "all"):
        for l in grid:
            ok = score(knockout_generate(model, tok, prompts, spans, l, which, mnt, bs))
            rows.append({"target": which, "from_layer": l, "depth": depth_fraction(l, n_layers), "recall": float(ok.mean()),
                         "n": int(ok.size)})
            frames.append(pd.DataFrame({"target": which, "from_layer": l, "fact_id": val["fact_id"], "success": ok}))
            print(f"  block {which} from layer {l}: recall {ok.mean():.3f}  {time.time() - t0:.0f}s", flush=True)
    curves = pd.DataFrame(rows)
    curves.to_parquet(run.path("curves.parquet"), index=False)
    pd.concat(frames, ignore_index=True).to_parquet(run.path("outcomes.parquet"), index=False)
    fin = {}
    for which in ("last", "all"):
        c = curves[curves.target == which]
        l = reading_finished_layer(c["from_layer"], c["recall"], float(base.mean()))
        fin[which] = {"layer": l, "depth": None if l is None else depth_fraction(l, n_layers)}
    run.finish({"model": args.model, "label": "exploratory (after Milestone 2)", "n_layers": n_layers, "grid": grid,
                "n_val_facts": len(val), "normal_recall_eager": float(base.mean()), "reading_finished": fin,
                "seconds": round(time.time() - t0, 1)})
    print(f"reading finished: {fin}")


if __name__ == "__main__":
    main()
