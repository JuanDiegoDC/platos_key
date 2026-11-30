"""Prefill-only patching: a model's own key at its own position and layer must not change the greedy output,
and the hook must be gone afterwards. Runs on a tiny random model on CPU."""
from __future__ import annotations

import pytest
import torch

from pkt.keys import extract_keys
from pkt.models import get_decoder_blocks
from pkt.patching import PatchSpec, greedy_generate

PROMPTS = [
    ("The capital city of {} is", "France"),
    ("The capital city of {} is", "São Tomé and Príncipe"),
    ("{} is headquartered in the city of", "AT&T"),
    ("{}'s father is named", "Mötley Crüe"),
    ("For university, {} attended", "Dr. Dre"),
    ("{} works as a", "Yahoo!"),
]


def _prompts_spans():
    prompts, spans = [], []
    for t, s in PROMPTS:
        start = t.index("{}")
        prompts.append(t.replace("{}", s, 1))
        spans.append((start, start + len(s)))
    return prompts, spans


@pytest.mark.hf
def test_greedy_generate_returns_new_text_only(tiny_model_and_tokenizer):
    model, tok = tiny_model_and_tokenizer
    prompts, spans = _prompts_spans()
    out = greedy_generate(model, tok, prompts, max_new_tokens=4, batch_size=4)
    assert len(out) == len(prompts)
    assert all(isinstance(s, str) for s in out)
    # batching must not change greedy output
    single = [greedy_generate(model, tok, [p], max_new_tokens=4, batch_size=1)[0] for p in prompts]
    assert out == single


@pytest.mark.hf
def test_self_patch_is_identity_at_every_layer(tiny_model_and_tokenizer):
    model, tok = tiny_model_and_tokenizer
    prompts, spans = _prompts_spans()
    keys, _ = extract_keys(model, tok, prompts, spans, batch_size=3)
    base = greedy_generate(model, tok, prompts, max_new_tokens=6, batch_size=3)
    for layer in range(len(get_decoder_blocks(model))):
        spec = PatchSpec(layer=layer, spans=spans, values=keys[:, layer])
        patched = greedy_generate(model, tok, prompts, max_new_tokens=6, batch_size=3, patch=spec)
        assert patched == base, layer


@pytest.mark.hf
def test_patch_actually_changes_output_when_key_differs(tiny_model_and_tokenizer):
    """Guard against a hook that silently does nothing: inserting a wildly different vector must matter."""
    model, tok = tiny_model_and_tokenizer
    prompts, spans = _prompts_spans()
    keys, _ = extract_keys(model, tok, prompts, spans, batch_size=3)
    base = greedy_generate(model, tok, prompts, max_new_tokens=6, batch_size=3)
    layer = 0
    spec = PatchSpec(layer=layer, spans=spans, values=keys[:, layer] * 1000.0 + 50.0)
    patched = greedy_generate(model, tok, prompts, max_new_tokens=6, batch_size=3, patch=spec)
    assert patched != base


@pytest.mark.hf
def test_hook_removed_after_prefill_and_fires_once(tiny_model_and_tokenizer):
    model, tok = tiny_model_and_tokenizer
    prompts, spans = _prompts_spans()
    keys, _ = extract_keys(model, tok, prompts, spans, batch_size=6)
    spec = PatchSpec(layer=1, spans=spans, values=keys[:, 1])
    before = [set(block._forward_hooks) for block in get_decoder_blocks(model)]
    greedy_generate(model, tok, prompts, max_new_tokens=5, batch_size=6, patch=spec)
    after = [set(block._forward_hooks) for block in get_decoder_blocks(model)]
    assert before == after  # our one-shot hook is gone; pre-existing library hooks untouched
    assert spec.n_calls == 1  # one batch, one prefill


@pytest.mark.hf
def test_patch_rejects_mismatched_shapes(tiny_model_and_tokenizer):
    model, tok = tiny_model_and_tokenizer
    prompts, spans = _prompts_spans()
    bad = torch.zeros(len(prompts) - 1, model.config.hidden_size)
    with pytest.raises(ValueError):
        greedy_generate(model, tok, prompts, max_new_tokens=2, batch_size=6,
                        patch=PatchSpec(layer=0, spans=spans, values=bad))
