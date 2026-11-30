#!/usr/bin/env python
"""Step 2: per model, greedy-decode 8 new tokens for every fact prompt and mark recalled facts.

A fact is recalled if the continuation, stripped of leading whitespace and punctuation and lowercased,
starts with the lowercased object. Writes results/<out_root>/<model>/recall.parquet and summary.json.
Model forward passes: run on a GPU (ask before runs over ~1 GPU-hour).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.evaluate import format_pair_counts_md, pair_count_report, starts_with_answer  # noqa: E402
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
    run.record_runtime(model, tok, batch_size=int(cfg["batch_size"]))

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
    write_pair_counts(out_root, os.path.join(cfg["facts_run"], "facts.parquet"))


def write_pair_counts(out_root: str, facts_path: str) -> dict:
    """Count report over every model with a finished recall run under out_root: pair_counts.json / .md."""
    facts = pd.read_parquet(facts_path)
    recalls = {}
    for name in sorted(os.listdir(out_root)):
        path = os.path.join(out_root, name, "recall.parquet")
        if os.path.isfile(path):
            recalls[name] = pd.read_parquet(path)
    report = pair_count_report(recalls, facts, min_shared=1500, min_test=200)
    with open(os.path.join(out_root, "pair_counts.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(out_root, "pair_counts.md"), "w", encoding="utf-8") as f:
        f.write(format_pair_counts_md(report))
    for p, r in report["pairs"].items():
        flag = f"  FLAG: {' '.join(r['flags'])}" if r["flags"] else ""
        print(f"  pair {p:40s} shared {r['n_shared']:5d}  test {r['per_split']['test']:4d}{flag}")
    return report


if __name__ == "__main__":
    main()
