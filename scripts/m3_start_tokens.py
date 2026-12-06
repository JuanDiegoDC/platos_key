#!/usr/bin/env python
"""Milestone 3, step 2 (Registration 3, H5): start-token status of the four Milestone 3 tokenizers, read from each
tokenizer's output on the prompts before any recall run. Loads tokenizers only (pkt.models.load_tokenizer, the
loader every later step uses); no model weights.

For each model: every prompt of the facts file is tokenized with the tokenizer's default special tokens; the
tokenizer "adds a start token" when the first token of every prompt is a special token that is not part of the
prompt text (empty character span). Also counted, for all facts (before recall): prompts whose last subject token
is the first token of the sequence (position 0).

Output: results/m3_start_tokens/start_tokens.json, start_tokens.md, config.yaml, meta.json.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.models import load_tokenizer  # noqa: E402
from pkt.positions import last_subject_token_index  # noqa: E402
from pkt.run import load_yaml, start_run  # noqa: E402

OUT = "results/m3_start_tokens"
FACTS = "results/m1_facts_v2/facts.parquet"

if __name__ == "__main__":
    models = load_yaml("configs/models.yaml")["milestone_3"]
    run = start_run(OUT, {"step": "m3_start_tokens", "facts": FACTS, "models": models}, seed=0, force=True)
    facts = pd.read_parquet(FACTS)
    out = {}
    for m in models:
        tok = load_tokenizer(m["hf_id"])
        enc = tok(facts["prompt"].tolist(), return_offsets_mapping=True)
        first_ids = {ids[0] for ids in enc["input_ids"]}
        first_special = [ids[0] in tok.all_special_ids and off[0][0] == off[0][1] for ids, off in zip(enc["input_ids"], enc["offset_mapping"])]
        n_special = int(sum(first_special))
        if n_special not in (0, len(facts)):
            raise RuntimeError(f"{m['short']}: a start token on {n_special} of {len(facts)} prompts; expected all or none")
        pos = [last_subject_token_index(off, int(s), int(e)) for off, s, e in zip(enc["offset_mapping"], facts["subj_start"], facts["subj_end"])]
        p0 = pd.Series([p == 0 for p in pos])
        out[m["short"]] = {
            "hf_id": m["hf_id"], "tokenizer_class": type(tok).__name__, "bos_token": tok.bos_token, "bos_token_id": tok.bos_token_id,
            "adds_start_token": n_special == len(facts),
            "first_token_of_every_prompt": tok.convert_ids_to_tokens(next(iter(first_ids))) if len(first_ids) == 1 else None,
            "n_prompts": len(facts), "n_prompts_starting_with_special_token": n_special,
            "example_first_tokens": tok.convert_ids_to_tokens(enc["input_ids"][0][:4]),
            "n_prompts_last_subject_token_at_position_0_all_facts": int(p0.sum()),
            "n_prompts_last_subject_token_at_position_0_primary_facts": int(p0[facts["primary"].to_numpy()].sum()),
        }
    run.write_json("start_tokens.json", out)
    L = ["# Start-token status of the Milestone 3 tokenizers (read before any recall run)", "",
         "| model | adds a start token | token | position-0 prompts, all facts (primary) | first tokens of the first prompt |", "|---|---|---|---|---|"]
    for k, r in out.items():
        L.append(f"| {r['hf_id']} | {'yes' if r['adds_start_token'] else 'no'} | {r['first_token_of_every_prompt'] if r['adds_start_token'] else '–'} | "
                 f"{r['n_prompts_last_subject_token_at_position_0_all_facts']} ({r['n_prompts_last_subject_token_at_position_0_primary_facts']}) | "
                 f"`{' '.join(r['example_first_tokens'])}` |")
    L += ["", f"Prompts: {len(facts)} facts of {FACTS} (before recall). Position 0 = the last subject token is the first token of the sequence."]
    with open(run.path("start_tokens.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    run.finish({k: r["adds_start_token"] for k, r in out.items()})
    print("\n".join(L))
