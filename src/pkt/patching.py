"""Greedy decoding with an optional prefill-only patch of the hidden state at the last subject token.

The patch hook is registered on one decoder block, fires exactly once (the prefill pass over the whole
prompt), replaces the block output at each prompt's last subject token, and removes itself. Decoding then
continues with the KV cache and no hook, so later positions are never patched.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch

from pkt.models import block_output_to_tensor, get_decoder_blocks, replace_block_output
from pkt.positions import encode_batch


@dataclass
class PatchSpec:
    layer: int
    spans: Sequence[tuple[int, int]]  # subject char span per prompt, used to locate the position
    values: torch.Tensor  # [n_prompts, d] vectors to insert (any float dtype; cast to the model's dtype)
    n_calls: int = field(default=0, init=False)  # number of times the hook fired (diagnostic)


@torch.no_grad()
def greedy_generate(
    model,
    tokenizer,
    prompts: Sequence[str],
    max_new_tokens: int,
    batch_size: int,
    patch: PatchSpec | None = None,
) -> list[str]:
    """Greedy-decode `max_new_tokens` new tokens per prompt, left-padded batches. Returns new text only."""
    if patch is not None:
        if len(patch.spans) != len(prompts):
            raise ValueError("patch.spans must have one span per prompt")
        if patch.values.shape[0] != len(prompts) or patch.values.ndim != 2:
            raise ValueError(f"patch.values must be [n_prompts, d], got {tuple(patch.values.shape)}")
    blocks = get_decoder_blocks(model)
    device = next(model.parameters()).device
    outputs: list[str] = []
    for start in range(0, len(prompts), batch_size):
        batch_prompts = list(prompts[start : start + batch_size])
        if patch is None:
            enc = tokenizer(batch_prompts, padding=True, return_tensors="pt")
            input_ids, attention_mask = enc["input_ids"], enc["attention_mask"]
            handle = None
        else:
            enc = encode_batch(tokenizer, batch_prompts, list(patch.spans[start : start + batch_size]))
            input_ids, attention_mask = enc.input_ids, enc.attention_mask
            handle = _register_one_shot_patch(
                blocks[patch.layer], enc.positions.to(device), patch.values[start : start + batch_size], patch,
                seq_len=input_ids.shape[1],
            )
        try:
            gen = model.generate(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
        finally:
            if handle is not None:
                handle.remove()  # no-op if the hook already removed itself
        if handle is not None and handle.id in blocks[patch.layer]._forward_hooks:
            raise RuntimeError("patch hook still registered after generation")
        new_tokens = gen[:, input_ids.shape[1] :]
        outputs.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False))
    return outputs


def _register_one_shot_patch(block, positions: torch.Tensor, values: torch.Tensor, spec: PatchSpec, seq_len: int):
    """Hook that overwrites block output at `positions` during the prefill pass, then removes itself."""
    state: dict = {}

    def hook(module, args, output):
        h = block_output_to_tensor(output)
        if h.shape[1] != seq_len:
            raise RuntimeError(
                f"patch hook saw sequence length {h.shape[1]} but prefill length is {seq_len}; "
                "patching must happen only during the prefill pass"
            )
        rows = torch.arange(h.shape[0], device=h.device)
        h = h.clone()
        h[rows, positions] = values.to(device=h.device, dtype=h.dtype)
        spec.n_calls += 1
        state["handle"].remove()
        return replace_block_output(output, h)

    state["handle"] = block.register_forward_hook(hook)
    return state["handle"]
