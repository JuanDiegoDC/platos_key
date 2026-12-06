#!/usr/bin/env python
"""Block I, step 3 (exploratory, after Milestone 3): run an unchanged pipeline script with DeepSeek's tokenizer
replaced by the variant that prepends its configured start token.

Usage: python scripts/m3x_bos_run.py <script.py> [the script's own arguments]

pkt.models.load_tokenizer is wrapped for this process only: for deepseek-ai/deepseek-llm-7b-base it returns
pkt.m3x.with_start_token(tokenizer, token, id), with the token and its id read from the model's own files
(pkt.m3x.configured_start_token); every other model's tokenizer is returned as is. The script given
(02_recall_filter.py, 03_extract_keys.py, m3_identity_check.py, m3_sweep.py) then runs as __main__, byte for byte
the code of Block H, so recall, positions, keys, patching and the sweep follow the same procedure. The variant is
written to results/m3x_deepseek_bos/tokenizer_variant.json; the configs of these runs carry a `tokenizer_variant`
key and write under results/m3x_deepseek_bos/ and cache/keys_m3x_bos/ only.
"""
from __future__ import annotations

import json
import os
import runpy
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import pkt.models as models  # noqa: E402
from pkt import m3x  # noqa: E402
from pkt.run import resolve_model  # noqa: E402

OUT = "results/m3x_deepseek_bos"

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    hf_id = resolve_model("configs/models.yaml", "deepseek-7b")["hf_id"]
    start = m3x.configured_start_token(hf_id)
    original = models.load_tokenizer

    def load_tokenizer(name: str):
        tok = original(name)
        if name != hf_id:
            return tok
        var = m3x.with_start_token(tok, start["bos_token"], start["bos_token_id"])
        print(f"[m3x_bos_run] {name}: start token {start['bos_token']!r} (id {start['bos_token_id']}) prepended", flush=True)
        return var

    models.load_tokenizer = load_tokenizer  # load_model_and_tokenizer looks the name up in pkt.models at call time
    os.makedirs(OUT, exist_ok=True)
    plain, var = original(hf_id), load_tokenizer(hf_id)
    example = "The capital city of France is"
    record = {**start, "label": "exploratory (after Milestone 3)", "example_prompt": example,
              "tokens_default": plain.convert_ids_to_tokens(plain(example)["input_ids"]),
              "tokens_variant": var.convert_ids_to_tokens(var(example)["input_ids"]),
              "model_config_bos_token_id": json.load(open(__import__("huggingface_hub").hf_hub_download(hf_id, "config.json"), encoding="utf-8")).get("bos_token_id"),
              "generation_config_bos_token_id": json.load(open(__import__("huggingface_hub").hf_hub_download(hf_id, "generation_config.json"), encoding="utf-8")).get("bos_token_id")}
    with open(os.path.join(OUT, "tokenizer_variant.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
