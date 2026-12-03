#!/usr/bin/env python
"""Step 3b: per model, the unembedding vector of the first answer token of every primary fact (answer probes).

The first token is that of " " + object with no special tokens (the answer follows the prompt after a space).
Writes cache/unembed/<model>.npz with token_ids [n_tok] and vectors [n_tok, d] (float32, rows of the output
embedding = lm_head weight), and results/<out_root>/<model>/answers.parquet (fact_id, relation, object,
first_token_id). Loads the model on the CPU in bfloat16; no forward pass.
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
from pkt.models import load_model_and_tokenizer  # noqa: E402
from pkt.probes import first_token_ids  # noqa: E402
from pkt.run import load_yaml, resolve_model, start_run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m1_keys.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-root", default="results/m1_exploratory/unembed")
    ap.add_argument("--cache-root", default="cache/unembed")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    entry = resolve_model(cfg["models_yaml"], args.model)
    out_dir = os.path.join(args.out_root, args.model)
    run = start_run(out_dir, {**cfg, "model": args.model, "hf_id": entry["hf_id"]}, seed=int(cfg["seed"]), force=args.force)
    facts = pd.read_parquet(os.path.join(cfg["facts_run"], "facts.parquet"))
    facts = facts[facts["primary"]].reset_index(drop=True)
    t = time.time()
    model, tok = load_model_and_tokenizer(entry["hf_id"], device="cpu", dtype=torch.bfloat16,
                                          attn_implementation=entry.get("attn_implementation"))
    ids = first_token_ids(tok, facts["object"].tolist())
    answers = facts[["fact_id", "relation", "object"]].assign(first_token_id=ids)
    answers.to_parquet(run.path("answers.parquet"), index=False)
    uniq = np.array(sorted(set(ids)), dtype=np.int64)
    W = model.get_output_embeddings().weight  # (vocab, d)
    vec = W[torch.from_numpy(uniq)].float().numpy()
    os.makedirs(args.cache_root, exist_ok=True)
    np.savez(os.path.join(args.cache_root, f"{args.model}.npz"), token_ids=uniq, vectors=vec)
    # answers sharing a first token with another answer of the same relation are indistinguishable to the probe
    shared = answers.groupby(["relation", "first_token_id"])["object"].nunique()
    run.finish({"model": args.model, "n_facts": len(answers), "n_unique_first_tokens": int(uniq.size), "d": int(vec.shape[1]),
                "n_relation_token_collisions": int((shared > 1).sum()),
                "share_facts_with_colliding_first_token": float(
                    answers.merge(shared.rename("n_obj").reset_index(), on=["relation", "first_token_id"])
                    .eval("n_obj > 1").mean()),
                "seconds": round(time.time() - t, 1)})
    print(f"{args.model}: {uniq.size} unique first tokens, d={vec.shape[1]}")


if __name__ == "__main__":
    main()
