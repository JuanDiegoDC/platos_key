"""Shared fixtures. Hub-dependent fixtures skip with a clear reason when the Hub is unreachable."""
from __future__ import annotations

import os

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TINY_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def _models_yaml() -> dict:
    with open(os.path.join(ROOT, "configs", "models.yaml")) as f:
        return yaml.safe_load(f)


def milestone1_model_ids() -> list[str]:
    return [m["hf_id"] for m in _models_yaml()["milestone_1"]]


def milestone2_model_ids() -> list[str]:
    return [m["hf_id"] for m in _models_yaml()["milestone_2"]]


def milestone3_model_ids() -> list[str]:
    return [m["hf_id"] for m in _models_yaml()["milestone_3"]]


def attn_implementations() -> dict[str, str]:
    """hf_id -> attn_implementation for the models that need one (Gemma-2: eager), from configs/models.yaml."""
    return {m["hf_id"]: m["attn_implementation"] for g in _models_yaml().values() for m in g if "attn_implementation" in m}


def position_test_model_ids() -> list[str]:
    """Tokenizers checked by the position tests: every Milestone 1, 2 and 3 model."""
    return milestone1_model_ids() + milestone2_model_ids() + milestone3_model_ids()


def hub_skip(exc: Exception, what: str) -> None:
    """Skip a Hub-dependent test with a message that says what to do, instead of failing opaquely."""
    msg = str(exc)
    if "401" in msg or "403" in msg or "gated" in msg.lower() or "GatedRepo" in type(exc).__name__:
        pytest.skip(f"{what}: gated repository; set HF_TOKEN with granted access ({type(exc).__name__})")
    if "Connection" in msg or "offline" in msg.lower() or "Max retries" in msg or "resolve" in msg.lower():
        pytest.skip(f"{what}: Hugging Face Hub unreachable ({type(exc).__name__})")
    raise exc


@pytest.fixture(scope="session")
def tiny_model_and_tokenizer():
    """A tiny random Llama (2 layers, width 16) for CPU tests of hooks, patching and generation."""
    import torch

    from pkt.models import load_model_and_tokenizer

    try:
        return load_model_and_tokenizer(TINY_MODEL, device="cpu", dtype=torch.float32)
    except Exception as exc:  # noqa: BLE001 - converted to a skip with reason, re-raised otherwise
        hub_skip(exc, TINY_MODEL)


@pytest.fixture(scope="session", params=position_test_model_ids())
def m1_tokenizer(request):
    from pkt.models import load_tokenizer

    try:
        return request.param, load_tokenizer(request.param)
    except Exception as exc:  # noqa: BLE001
        hub_skip(exc, request.param)
