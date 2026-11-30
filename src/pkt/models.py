"""Model and tokenizer loading, decoder-block access, and block-output handling.

Layer ℓ in this project means the output of decoder block ℓ (0-indexed) = model.model.layers[ℓ], read and
written with the same forward hook. We do not use output_hidden_states (its last entry is post-final-norm).
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_tokenizer(hf_id: str):
    """Fast tokenizer with default special tokens, left padding, and a pad token (eos if none is defined)."""
    tok = AutoTokenizer.from_pretrained(hf_id)
    if not tok.is_fast:
        raise TypeError(f"{hf_id}: fast tokenizer required for offset mappings")
    tok.padding_side = "left"
    if tok.pad_token is None:
        if tok.eos_token is None:
            raise ValueError(f"{hf_id}: tokenizer has neither pad nor eos token")
        tok.pad_token = tok.eos_token
    return tok


def pick_device(requested: str | None = None) -> torch.device:
    if requested is not None:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model_and_tokenizer(
    hf_id: str,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str | None = None,
):
    """Load a causal LM in eval mode. Gemma-2 must be loaded with attn_implementation='eager'."""
    tok = load_tokenizer(hf_id)
    kwargs: dict = {"dtype": dtype}
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(hf_id, **kwargs)
    model.to(pick_device(device))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    get_decoder_blocks(model)  # fail early on unsupported architectures
    return model, tok


def get_decoder_blocks(model) -> torch.nn.ModuleList:
    """The list of decoder blocks (model.model.layers for Llama, Qwen2, Granite, Mistral, Gemma-2, Falcon3)."""
    inner = getattr(model, "model", None)
    layers = getattr(inner, "layers", None)
    if not isinstance(layers, torch.nn.ModuleList):
        raise TypeError(f"cannot find decoder blocks at model.model.layers for {type(model).__name__}")
    return layers


def block_output_to_tensor(output) -> torch.Tensor:
    """Decoder blocks return a tensor or a tuple whose first element is the hidden state (varies by version)."""
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, tuple) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"unexpected decoder block output type: {type(output).__name__}")


def replace_block_output(output, new_hidden: torch.Tensor):
    """Return `output` with its hidden state replaced, preserving the tuple/tensor form."""
    if isinstance(output, torch.Tensor):
        return new_hidden
    return (new_hidden,) + tuple(output[1:])
