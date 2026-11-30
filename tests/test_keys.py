"""Key extraction via block-output hooks on a tiny model (CPU)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from pkt.keys import extract_keys, to_float16_checked
from pkt.models import block_output_to_tensor, get_decoder_blocks
from pkt.positions import encode_batch

PROMPTS = [
    ("The capital city of {} is", "France"),
    ("The capital city of {} is", "São Tomé and Príncipe"),
    ("{} is headquartered in the city of", "AT&T"),
    ("{}'s father is named", "Mötley Crüe"),
    ("For university, {} attended", "Dr. Dre"),
]


def _prompts_spans():
    prompts, spans = [], []
    for t, s in PROMPTS:
        start = t.index("{}")
        prompts.append(t.replace("{}", s, 1))
        spans.append((start, start + len(s)))
    return prompts, spans


@pytest.mark.hf
def test_shape_and_dtype(tiny_model_and_tokenizer):
    model, tok = tiny_model_and_tokenizer
    prompts, spans = _prompts_spans()
    keys, positions = extract_keys(model, tok, prompts, spans, batch_size=2)
    n_layers = len(get_decoder_blocks(model))
    assert keys.shape == (len(prompts), n_layers, model.config.hidden_size)
    assert keys.dtype == model.dtype
    assert positions.shape == (len(prompts),)


@pytest.mark.hf
def test_hook_matches_output_hidden_states_except_last_layer(tiny_model_and_tokenizer):
    """Block ℓ output == hidden_states[ℓ+1] for ℓ < L-1 (float32 tiny model; keys come from generate's prefill,
    hidden_states from a plain forward). The last entry of hidden_states is post-final-norm, which is exactly why
    we do not use output_hidden_states for keys."""
    model, tok = tiny_model_and_tokenizer
    prompts, spans = _prompts_spans()
    keys, _ = extract_keys(model, tok, prompts, spans, batch_size=len(prompts))
    enc = encode_batch(tok, prompts, spans)
    with torch.no_grad():
        out = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, output_hidden_states=True)
    hs = out.hidden_states
    n_layers = len(get_decoder_blocks(model))
    assert len(hs) == n_layers + 1
    rows = torch.arange(len(prompts))
    for layer in range(n_layers - 1):
        ref = hs[layer + 1][rows, enc.positions]
        assert torch.allclose(keys[:, layer], ref, atol=1e-4), layer
    last_ref = hs[n_layers][rows, enc.positions]
    assert not torch.allclose(keys[:, n_layers - 1], last_ref, atol=1e-3), "last hidden_state should be post-norm"


@pytest.mark.hf
def test_batched_left_padded_equals_single(tiny_model_and_tokenizer):
    model, tok = tiny_model_and_tokenizer
    prompts, spans = _prompts_spans()
    batched, _ = extract_keys(model, tok, prompts, spans, batch_size=len(prompts))
    for i in range(len(prompts)):
        single, _ = extract_keys(model, tok, prompts[i : i + 1], spans[i : i + 1], batch_size=1)
        assert torch.allclose(batched[i], single[0], atol=1e-4, rtol=1e-4), prompts[i]


@pytest.mark.hf
def test_no_hooks_left_behind(tiny_model_and_tokenizer):
    model, tok = tiny_model_and_tokenizer
    prompts, spans = _prompts_spans()
    # transformers 5 keeps its own output-capturing hook on blocks after output_hidden_states=True; we only
    # require that extraction adds nothing to whatever was there before.
    before = [set(block._forward_hooks) for block in get_decoder_blocks(model)]
    extract_keys(model, tok, prompts, spans, batch_size=2)
    after = [set(block._forward_hooks) for block in get_decoder_blocks(model)]
    assert before == after


@pytest.mark.hf
def test_block_output_to_tensor_handles_tuple_and_tensor(tiny_model_and_tokenizer):
    model, tok = tiny_model_and_tokenizer
    x = torch.zeros(1, 2, model.config.hidden_size)
    assert block_output_to_tensor(x) is x
    assert block_output_to_tensor((x, None)) is x
    with pytest.raises(TypeError):
        block_output_to_tensor("not a tensor")


def test_to_float16_checked():
    x = torch.tensor([[1.0, -2.5, 60000.0]], dtype=torch.bfloat16)
    y = to_float16_checked(x)
    assert y.dtype == np.float16
    assert np.allclose(y.astype(np.float32), x.float().numpy())
    with pytest.raises(ValueError):
        to_float16_checked(torch.tensor([70000.0], dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        to_float16_checked(torch.tensor([float("nan")]))
