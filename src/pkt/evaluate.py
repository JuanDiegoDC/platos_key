"""Success criterion shared by the recall filter and the swap evaluation.

A continuation counts as the answer if, stripped of leading whitespace and punctuation and lowercased, it
starts with the lowercased answer. Transfer accuracy, self-swap and controls are added in Milestone 1 step 4.
"""
from __future__ import annotations

import unicodedata


def _is_leading_junk(ch: str) -> bool:
    return ch.isspace() or unicodedata.category(ch).startswith("P")


def normalize_continuation(text: str) -> str:
    """Strip leading whitespace and (unicode) punctuation, then lowercase. Trailing text is untouched."""
    i = 0
    while i < len(text) and _is_leading_junk(text[i]):
        i += 1
    return text[i:].lower()


def starts_with_answer(continuation: str, answer: str) -> bool:
    target = answer.strip().lower()
    if not target:
        raise ValueError("empty answer")
    return normalize_continuation(continuation).startswith(target)
