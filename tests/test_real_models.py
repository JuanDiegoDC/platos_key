"""Identity-patch and key-extraction checks on the real Milestone 1 and Milestone 2 models (3 prompts, 3 layers).
Select models with -k, e.g. `-k "Qwen2.5-7B or Mistral or gemma or Falcon3"` for the Milestone 2 set.

Slow and memory-hungry (downloads weights). Enabled with PKT_REAL_MODEL_TESTS=1; device from PKT_TEST_DEVICE
(default: cuda if available, else cpu; MPS crashes in torch 2.15.0 on macOS 14.6). Gemma-2-9B (18 GB in bf16,
attn_implementation="eager") runs only on CUDA unless PKT_REAL_MODEL_GEMMA_CPU=1. Gated models skip without
a working Hub token.
"""
from __future__ import annotations

import os

import pytest
import torch

from pkt.keys import extract_keys, to_float16_checked
from pkt.models import get_decoder_blocks, load_model_and_tokenizer
from pkt.patching import PatchSpec, greedy_generate
from pkt.positions import encode_batch
from conftest import attn_implementations, hub_skip, milestone1_model_ids, milestone2_model_ids, milestone3_model_ids

pytestmark = pytest.mark.realmodel
if not os.environ.get("PKT_REAL_MODEL_TESTS"):
    pytest.skip("set PKT_REAL_MODEL_TESTS=1 to run real-model tests", allow_module_level=True)

PROMPTS = [
    ("The capital city of {} is", "France"),
    ("{} is headquartered in the city of", "AT&T"),
    ("{}'s father is named", "Barack Obama"),
]


REAL_MODELS = milestone1_model_ids() + milestone2_model_ids() + milestone3_model_ids()
ATTN = attn_implementations()  # Gemma-2 must run with eager attention (CLAUDE.md)
assert ATTN.get("google/gemma-2-9b") == "eager"


def _device() -> str:
    forced = os.environ.get("PKT_TEST_DEVICE")
    if forced:
        return forced
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module", params=REAL_MODELS)
def real_model(request):
    device = _device()
    big = request.param in milestone2_model_ids() + milestone3_model_ids()  # 7-9B models: 15-18 GB in bf16
    if big and device != "cuda" and not os.environ.get("PKT_REAL_MODEL_GEMMA_CPU"):
        pytest.skip("7-9B real-model checks run on CUDA (set PKT_REAL_MODEL_GEMMA_CPU=1 to force CPU)")
    try:
        model, tok = load_model_and_tokenizer(request.param, device=device, dtype=torch.bfloat16,
                                              attn_implementation=ATTN.get(request.param))
    except Exception as exc:  # noqa: BLE001
        hub_skip(exc, request.param)
    assert model.config._attn_implementation == ATTN.get(request.param, model.config._attn_implementation)
    yield request.param, model, tok
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _prompts_spans():
    prompts, spans = [], []
    for t, s in PROMPTS:
        start = t.index("{}")
        prompts.append(t.replace("{}", s, 1))
        spans.append((start, start + len(s)))
    return prompts, spans


def _three_layers(n_layers: int) -> list[int]:
    return [0, n_layers // 3, (2 * n_layers) // 3]


def test_identity_patch_and_extraction_on_real_model(real_model):
    name, model, tok = real_model
    prompts, spans = _prompts_spans()
    n_layers, d = len(get_decoder_blocks(model)), model.config.hidden_size

    keys, _ = extract_keys(model, tok, prompts, spans, batch_size=3)
    assert keys.shape == (3, n_layers, d) and keys.dtype == torch.bfloat16
    arr = to_float16_checked(keys)  # float16 storage must be exact for these bf16 values
    assert (torch.from_numpy(arr.astype("float32")) == keys.float()).all(), "float16 round trip not exact"

    base = greedy_generate(model, tok, prompts, max_new_tokens=8, batch_size=3)
    print(f"\n[{name}] unpatched: {base}")
    assert any(c.strip() for c in base), "a real base model should produce non-empty continuations"
    for layer in _three_layers(n_layers):
        spec = PatchSpec(layer=layer, spans=spans, values=keys[:, layer])
        patched = greedy_generate(model, tok, prompts, max_new_tokens=8, batch_size=3, patch=spec)
        assert patched == base, (name, layer, patched, base)
        assert spec.n_calls == 1

    # The hook reads the same tensor transformers exposes as hidden_states[ℓ+1] (ℓ < last layer).
    enc = encode_batch(tok, prompts, spans)
    dev = next(model.parameters()).device
    with torch.no_grad():
        out = model(input_ids=enc.input_ids.to(dev), attention_mask=enc.attention_mask.to(dev), output_hidden_states=True)
    rows = torch.arange(3)
    for layer in _three_layers(n_layers):
        ref = out.hidden_states[layer + 1][rows, enc.positions.to(dev)].float().cpu()
        cos = torch.nn.functional.cosine_similarity(keys[:, layer].float(), ref, dim=1)
        assert (cos > 0.999).all(), (name, layer, cos)

    # Batched (left-padded) and single-prompt keys agree closely in bfloat16.
    for i in range(3):
        single, _ = extract_keys(model, tok, prompts[i : i + 1], spans[i : i + 1], batch_size=1)
        for layer in _three_layers(n_layers):
            cos = torch.nn.functional.cosine_similarity(keys[i, layer].float(), single[0, layer].float(), dim=0)
            assert cos > 0.999, (name, layer, i, cos)
