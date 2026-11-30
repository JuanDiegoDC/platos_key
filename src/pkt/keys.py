"""Extract the key (residual-stream state at the last subject token) at every decoder block output."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from pkt.models import block_output_to_tensor, get_decoder_blocks
from pkt.positions import encode_batch

FP16_MAX = float(np.finfo(np.float16).max)


@torch.no_grad()
def extract_keys(
    model, tokenizer, prompts: Sequence[str], spans: Sequence[tuple[int, int]], batch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (keys [n, n_layers, d] in the model's dtype on CPU, positions [n] in the unpadded sequence).

    Keys are read with forward hooks on every decoder block during the *prefill pass of model.generate*
    (max_new_tokens=1), i.e. the same numerical path used when patching. A plain forward pass is not
    bit-identical to generate's prefill for some models in bfloat16 (Granite-3.1-2B: about half the elements
    differ by a rounding step, enough to change greedy continuations), which broke the self-patch identity
    check. Hooks capture only the first (full-sequence) call and are removed in a finally block.
    """
    if len(prompts) != len(spans):
        raise ValueError("prompts and spans must have the same length")
    blocks = get_decoder_blocks(model)
    device = next(model.parameters()).device
    all_keys: list[torch.Tensor] = []
    all_pos: list[torch.Tensor] = []
    for start in range(0, len(prompts), batch_size):
        batch_prompts = list(prompts[start : start + batch_size])
        batch_spans = list(spans[start : start + batch_size])
        enc = encode_batch(tokenizer, batch_prompts, batch_spans)
        seq_len = enc.input_ids.shape[1]
        rows = torch.arange(len(batch_prompts), device=device)
        positions = enc.positions.to(device)
        captured: dict[int, torch.Tensor] = {}

        def make_hook(layer: int):
            def hook(module, args, output):
                if layer in captured:  # decode step after the prefill: nothing to read
                    return None
                h = block_output_to_tensor(output)
                if h.shape[1] != seq_len:
                    raise RuntimeError(f"layer {layer}: expected prefill output of length {seq_len}, got {tuple(h.shape)}")
                captured[layer] = h[rows, positions].detach().to("cpu")
                return None

            return hook

        handles = [block.register_forward_hook(make_hook(i)) for i, block in enumerate(blocks)]
        try:
            model.generate(
                input_ids=enc.input_ids.to(device),
                attention_mask=enc.attention_mask.to(device),
                max_new_tokens=1,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
        finally:
            for h in handles:
                h.remove()
        for h, block in zip(handles, blocks):
            if h.id in block._forward_hooks:  # transformers may keep its own hooks here; ours must be gone
                raise RuntimeError("key-extraction hook still registered after forward pass")
        if len(captured) != len(blocks):
            raise RuntimeError(f"captured {len(captured)} layers, expected {len(blocks)}")
        all_keys.append(torch.stack([captured[i] for i in range(len(blocks))], dim=1))
        n_pad = enc.attention_mask.shape[1] - enc.attention_mask.sum(dim=1)
        all_pos.append(enc.positions - n_pad)
    return torch.cat(all_keys, dim=0), torch.cat(all_pos, dim=0)


def to_float16_checked(keys: torch.Tensor) -> np.ndarray:
    """Convert to float16 for storage, failing loudly on NaN/Inf or values outside the float16 range.

    bfloat16 values inside the float16 range convert exactly (float16 has more mantissa bits), so storage is
    lossless for bfloat16 models unless a massive activation overflows, in which case we stop rather than clip.
    """
    x = keys.detach().to("cpu").to(torch.float32)
    if not torch.isfinite(x).all():
        raise ValueError("keys contain NaN or Inf")
    max_abs = x.abs().max().item()
    if max_abs > FP16_MAX:
        raise ValueError(f"max |key| = {max_abs:.3g} exceeds float16 range; store as float32 instead")
    return x.numpy().astype(np.float16)
