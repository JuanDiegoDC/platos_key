#!/usr/bin/env python
"""Block I, step 5 (exploratory, after Milestone 3): start-token status of the four Milestone 2 tokenizers, for the
`start-token status` column of paper/data/pairs.csv. Tokenizers only (pkt.models.load_tokenizer); no model weights.
Same rule as scripts/m3_start_tokens.py: a tokenizer adds a start token when the first token of every prompt is a
special token with an empty character span. Output: results/m3x_start_tokens_m2/start_tokens.json.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.models import load_tokenizer  # noqa: E402
from pkt.run import load_yaml, start_run  # noqa: E402

OUT, FACTS = "results/m3x_start_tokens_m2", "results/m1_facts_v2/facts.parquet"

if __name__ == "__main__":
    models = load_yaml("configs/models.yaml")["milestone_2"]
    run = start_run(OUT, {"step": "m3x_start_tokens_m2", "label": "exploratory (after Milestone 3)", "facts": FACTS, "models": models}, seed=0, force=True)
    prompts = pd.read_parquet(FACTS)["prompt"].tolist()
    out = {}
    for m in models:
        tok = load_tokenizer(m["hf_id"])
        enc = tok(prompts, return_offsets_mapping=True)
        special = [ids[0] in tok.all_special_ids and off[0][0] == off[0][1] for ids, off in zip(enc["input_ids"], enc["offset_mapping"])]
        if sum(special) not in (0, len(prompts)):
            raise RuntimeError(f"{m['short']}: a start token on {sum(special)} of {len(prompts)} prompts; expected all or none")
        out[m["short"]] = {"hf_id": m["hf_id"], "adds_start_token": sum(special) == len(prompts), "n_prompts": len(prompts),
                           "example_first_tokens": tok.convert_ids_to_tokens(enc["input_ids"][0][:4])}
        print(m["short"], out[m["short"]]["adds_start_token"], out[m["short"]]["example_first_tokens"], flush=True)
    run.write_json("start_tokens.json", out)
    run.finish({k: v["adds_start_token"] for k, v in out.items()})
