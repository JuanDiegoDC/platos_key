#!/usr/bin/env python
"""Step 3: per model, one forward pass per prompt; store the key at the last subject token for every layer.

Keys go to cache/keys/<model>/<relation>.npy as float16 [n_facts, n_layers, d] with an index file
<relation>.index.parquet (row, fact_id, subject, object, split, position). Only facts the model recalls
(from step 2) are extracted unless --all is given. Layer ℓ = output of decoder block ℓ (0-indexed).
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
from pkt.keys import extract_keys, to_float16_checked  # noqa: E402
from pkt.models import get_decoder_blocks, load_model_and_tokenizer, pick_device  # noqa: E402
from pkt.run import load_yaml, resolve_model, start_run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m1_keys.yaml")
    ap.add_argument("--model", required=True, help="short model name from configs/models.yaml")
    ap.add_argument("--device", default=None)
    ap.add_argument("--all", action="store_true", help="extract for all facts, not only recalled ones")
    ap.add_argument("--limit", type=int, default=None, help="only the first N facts per relation (smoke tests)")
    ap.add_argument("--hf-id", default=None, help="override the Hugging Face id (smoke tests only)")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--cache-root", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    entry = resolve_model(cfg["models_yaml"], args.model)
    hf_id = args.hf_id or entry["hf_id"]
    out_root = args.out_root or cfg["out_root"]
    cache_root = args.cache_root or cfg["cache_root"]
    facts = pd.read_parquet(os.path.join(cfg["facts_run"], "facts.parquet"))
    if not args.all:
        recall = pd.read_parquet(os.path.join(cfg["recall_root"], args.model, "recall.parquet"))
        recalled_ids = set(recall.loc[recall["recalled"], "fact_id"])
        facts = facts[facts["fact_id"].isin(recalled_ids)].reset_index(drop=True)
        print(f"{len(facts)} facts recalled by {args.model} (of {len(recall)})")

    run_cfg = {**cfg, "model": args.model, "hf_id": hf_id, "all": args.all, "limit": args.limit, "device": args.device}
    run = start_run(os.path.join(out_root, args.model), run_cfg, seed=int(cfg["seed"]), force=args.force)
    device = pick_device(args.device)
    dtype = torch.bfloat16 if device.type != "cpu" else torch.float32
    model, tok = load_model_and_tokenizer(hf_id, device=device, dtype=dtype, attn_implementation=entry.get("attn_implementation"))
    n_layers, d = len(get_decoder_blocks(model)), int(model.config.hidden_size)
    run.record_runtime(model, tok, batch_size=int(cfg["batch_size"]))
    cache_dir = os.path.join(cache_root, args.model)
    os.makedirs(cache_dir, exist_ok=True)

    per_relation: dict[str, dict] = {}
    t_all = time.time()
    for relation, sub in facts.groupby("relation", sort=True):
        if args.limit is not None:
            sub = sub.head(args.limit)
        sub = sub.reset_index(drop=True)
        t0 = time.time()
        spans = list(zip(sub["subj_start"].tolist(), sub["subj_end"].tolist()))
        keys, positions = extract_keys(model, tok, sub["prompt"].tolist(), spans, batch_size=int(cfg["batch_size"]))
        arr = to_float16_checked(keys)
        assert arr.shape == (len(sub), n_layers, d), arr.shape
        np.save(os.path.join(cache_dir, f"{relation}.npy"), arr)
        index = sub[["fact_id", "subject", "object", "split"]].copy()
        index.insert(0, "row", np.arange(len(sub)))
        index["position"] = positions.numpy()
        index.to_parquet(os.path.join(cache_dir, f"{relation}.index.parquet"), index=False)
        per_relation[relation] = {
            "n": len(sub),
            "shape": list(arr.shape),
            "max_abs": float(np.abs(arr.astype(np.float32)).max()),
            "seconds": round(time.time() - t0, 1),
        }
        print(f"  {relation:28s} {len(sub):5d} facts  max|key|={per_relation[relation]['max_abs']:.1f}  {per_relation[relation]['seconds']}s", flush=True)

    summary = {
        "model": args.model,
        "hf_id": hf_id,
        "n_layers": n_layers,
        "hidden_size": d,
        "dtype_model": str(dtype),
        "dtype_stored": "float16",
        "n_facts": int(sum(r["n"] for r in per_relation.values())),
        "per_relation": per_relation,
        "cache_dir": cache_dir,
        "device": str(device),
        "seconds": round(time.time() - t_all, 1),
    }
    run.finish(summary)
    print(f"{summary['n_facts']} keys x {n_layers} layers x {d} -> {cache_dir}")


if __name__ == "__main__":
    main()
