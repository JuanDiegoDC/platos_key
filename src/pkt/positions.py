"""Last-subject-token index from the fast tokenizer's offset mapping, before and after left padding."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


def last_subject_token_index(offsets: Sequence[tuple[int, int]], subj_start: int, subj_end: int) -> int:
    """Index of the last token whose character span overlaps [subj_start, subj_end).

    Special and padding tokens have the empty span (0, 0) and never overlap. A token that starts exactly at
    subj_end does not overlap. A token that straddles the subject's end does (it holds the subject's last
    character), which is the right choice for the key.
    """
    if subj_end <= subj_start:
        raise ValueError(f"empty subject span ({subj_start}, {subj_end})")
    hit = -1
    for i, (s, e) in enumerate(offsets):
        if e > s and s < subj_end and e > subj_start:
            hit = i
    if hit < 0:
        raise ValueError(f"no token overlaps subject span ({subj_start}, {subj_end}); offsets={list(offsets)}")
    return hit


@dataclass
class Encoded:
    input_ids: torch.Tensor  # [B, T], left-padded
    attention_mask: torch.Tensor  # [B, T]
    positions: torch.Tensor  # [B] index of the last subject token in the padded sequence


def encode_batch(tokenizer, prompts: Sequence[str], spans: Sequence[tuple[int, int]]) -> Encoded:
    """Tokenize with the tokenizer's default special tokens, left-pad, and locate the last subject token.

    Positions are computed on the padded offset mapping (padding tokens have span (0, 0)), which equals the
    unpadded position plus the number of pads; tests check this against single-prompt tokenization.
    """
    if len(prompts) != len(spans):
        raise ValueError("prompts and spans must have the same length")
    if not tokenizer.is_fast:
        raise TypeError("a fast tokenizer is required for offset mappings")
    if tokenizer.padding_side != "left":
        raise ValueError("tokenizer.padding_side must be 'left' (set in pkt.models.load_tokenizer)")
    enc = tokenizer(list(prompts), return_offsets_mapping=True, padding=True, return_tensors="pt")
    positions = []
    for i, (s, e) in enumerate(spans):
        offs = [(int(a), int(b)) for a, b in enc["offset_mapping"][i].tolist()]
        pos = last_subject_token_index(offs, s, e)
        if enc["attention_mask"][i, pos].item() != 1:
            raise RuntimeError(f"selected position {pos} falls on padding for prompt {prompts[i]!r}")
        positions.append(pos)
    return Encoded(
        input_ids=enc["input_ids"],
        attention_mask=enc["attention_mask"],
        positions=torch.tensor(positions, dtype=torch.long),
    )
