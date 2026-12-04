#!/usr/bin/env python
"""Block F (exploratory, after Milestone 2): validity check for step 2e(ii), outside the Block F list.

The knockout runs use eager attention (the mask has to be edited). The Milestone 2 recall filter ran Qwen, Mistral
and Falcon with the default attention implementation. This script measures, for one model on its validation facts,
unblocked recall under the default and the eager implementation, each with the configured batch size (left padding)
and with batch size 1 (no padding), to show where a difference in normal recall comes from.
Output: <out-root>/<model>/recall.parquet (one row per fact and setting), summary.json.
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
from pkt.evaluate import starts_with_answer  # noqa: E402
from pkt.models import load_model_and_tokenizer  # noqa: E402
from pkt.patching import greedy_generate  # noqa: E402
from pkt.pipeline import model_keys  # noqa: E402
from pkt.run import load_yaml, resolve_model, start_run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m2_sweep.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-root", default="results/m2x/knockout_check")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    bs, mnt = int(cfg["batch_size"]), int(cfg["max_new_tokens"])
    entry = resolve_model("configs/models.yaml", args.model)
    run = start_run(os.path.join(args.out_root, args.model),
                    {**cfg, "step": "m2x_eager_check", "label": "exploratory (after Milestone 2)", "model": args.model},
                    seed=int(cfg["seed"]), force=args.force)
    val = model_keys(cfg["cache_root"], args.model, os.path.join(cfg["facts_run"], "facts.parquet")).facts("val")
    prompts, answers = val["prompt"].tolist(), val["object"].tolist()
    t0 = time.time()
    frames, summary = [], {}
    for attn in (None, "eager"):
        model, tok = load_model_and_tokenizer(entry["hf_id"], device="cuda", dtype=torch.bfloat16, attn_implementation=attn)
        if attn is None:
            run.record_runtime(model, tok, batch_size=bs)
        for b in (bs, 1):
            conts = greedy_generate(model, tok, prompts, max_new_tokens=mnt, batch_size=b)
            ok = [starts_with_answer(c, a) for c, a in zip(conts, answers)]
            name = f"{attn or 'default'}_bs{b}"
            frames.append(pd.DataFrame({"setting": name, "fact_id": val["fact_id"], "continuation": conts, "success": ok}))
            summary[name] = sum(ok) / len(ok)
            print(f"{args.model} {name}: recall {summary[name]:.3f}  {time.time() - t0:.0f}s", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    pd.concat(frames, ignore_index=True).to_parquet(run.path("recall.parquet"), index=False)
    run.finish({"model": args.model, "label": "exploratory (after Milestone 2)", "n_val_facts": len(val),
                "batch_size": bs, "recall": summary, "seconds": round(time.time() - t0, 1)})
