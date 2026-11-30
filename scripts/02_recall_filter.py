#!/usr/bin/env python
"""Step 2: per model, greedy-decode 8 new tokens for every fact prompt and mark recalled facts.

A fact is recalled if the continuation, stripped of leading whitespace and punctuation and lowercased,
starts with the lowercased object. Writes results/<out_root>/<model>/recall.parquet and summary.json.
Model forward passes: run on a GPU (ask before runs over ~1 GPU-hour).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.evaluate import starts_with_answer  # noqa: E402
from pkt.models import load_model_and_tokenizer, pick_device  # noqa: E402
from pkt.patching import greedy_generate  # noqa: E402
from pkt.run import load_yaml, resolve_model, start_run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m1_recall.yaml")
    ap.add_argument("--model", required=True, help="short model name from configs/models.yaml")
    ap.add_argument("--device", default=None, help="cuda | mps | cpu (default: auto)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N facts (smoke tests)")
    ap.add_argument("--hf-id", default=None, help="override the Hugging Face id (smoke tests only)")
    ap.add_argument("--out-root", default=None, help="override out_root from the config (smoke tests)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    entry = resolve_model(cfg["models_yaml"], args.model)
    hf_id = args.hf_id or entry["hf_id"]
    out_root = args.out_root or cfg["out_root"]
    facts = pd.read_parquet(os.path.join(cfg["facts_run"], "facts.parquet"))
    if args.limit is not None:
        facts = facts.head(args.limit)
    out_dir = os.path.join(out_root, args.model)
    run_cfg = {**cfg, "model": args.model, "hf_id": hf_id, "limit": args.limit, "device": args.device}
    run = start_run(out_dir, run_cfg, seed=int(cfg["seed"]), force=args.force)

    device = pick_device(args.device)
    dtype = torch.bfloat16 if device.type != "cpu" else torch.float32
    t0 = time.time()
    model, tok = load_model_and_tokenizer(hf_id, device=device, dtype=dtype, attn_implementation=entry.get("attn_implementation"))
    print(f"loaded {hf_id} on {device} ({dtype}) in {time.time() - t0:.0f}s; {len(facts)} prompts")

    continuations: list[str] = []
    bs = int(cfg["batch_size"])
    t0 = time.time()
    prompts = facts["prompt"].tolist()
    for start in range(0, len(prompts), bs):
        continuations.extend(greedy_generate(model, tok, prompts[start : start + bs], max_new_tokens=int(cfg["max_new_tokens"]), batch_size=bs))
        if (start // bs) % 20 == 0:
            done = min(start + bs, len(prompts))
            print(f"  {done}/{len(prompts)}  {time.time() - t0:.0f}s", flush=True)
    facts = facts.assign(continuation=continuations)
    facts["recalled"] = [starts_with_answer(c, o) for c, o in zip(facts["continuation"], facts["object"])]
    facts.to_parquet(run.path("recall.parquet"), index=False)

    per_relation = {
        r: {"n": int(n), "n_recalled": int(k), "recall": round(float(k / n), 4)}
        for r, (n, k) in facts.groupby("relation")["recalled"].agg(["size", "sum"]).iterrows()
    }
    summary = {
        "model": args.model,
        "hf_id": hf_id,
        "n_facts": len(facts),
        "n_recalled": int(facts["recalled"].sum()),
        "recall": round(float(facts["recalled"].mean()), 4),
        "per_relation": per_relation,
        "device": str(device),
        "dtype": str(dtype),
        "generation_seconds": round(time.time() - t0, 1),
    }
    run.finish(summary)
    print(f"recalled {summary['n_recalled']}/{summary['n_facts']} ({summary['recall']:.1%}) -> {run.out_dir}")
    for r, c in per_relation.items():
        print(f"  {r:28s} {c['n_recalled']:5d}/{c['n']:5d}  {c['recall']:.1%}")


if __name__ == "__main__":
    main()
