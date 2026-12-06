"""Last-subject-token index: pure-logic tests on synthetic offsets, then every Milestone 1 tokenizer."""
from __future__ import annotations

import os
import unicodedata

import pytest

from pkt.positions import encode_batch, last_subject_token_index

# ---------------------------------------------------------------------------------------------
# Pure logic (no downloads)
# ---------------------------------------------------------------------------------------------


def test_last_overlapping_token_is_chosen():
    # "The capital city of France is": France spans chars [20, 26)
    offsets = [(0, 3), (3, 11), (11, 16), (16, 19), (19, 26), (26, 29)]
    assert last_subject_token_index(offsets, 20, 26) == 4


def test_multi_token_subject_picks_last_piece():
    # subject "Côte d'Ivoire" at [0, 13) split into several tokens; token 5 is the last piece
    offsets = [(0, 0), (0, 2), (2, 4), (4, 6), (6, 9), (9, 13), (13, 16)]
    assert last_subject_token_index(offsets, 0, 13) == 5


def test_special_and_pad_tokens_with_zero_span_never_match():
    # BOS at (0,0) and subject starting at char 0: BOS must not be selected
    offsets = [(0, 0), (0, 5), (5, 8)]
    assert last_subject_token_index(offsets, 0, 5) == 1
    # left padding: many (0,0) entries before the real tokens
    offsets = [(0, 0), (0, 0), (0, 0), (0, 5), (5, 8)]
    assert last_subject_token_index(offsets, 0, 5) == 3


def test_token_starting_exactly_at_subject_end_does_not_match():
    offsets = [(0, 4), (4, 7)]  # "AT&T" then " is"
    assert last_subject_token_index(offsets, 0, 4) == 0


def test_token_straddling_subject_end_is_still_the_last_subject_token():
    # last subject char merged with following chars into one token: that token holds the subject's end
    offsets = [(0, 3), (3, 6), (6, 10)]
    assert last_subject_token_index(offsets, 0, 7) == 2


def test_no_overlap_raises():
    with pytest.raises(ValueError):
        last_subject_token_index([(0, 0), (10, 12)], 0, 5)


# ---------------------------------------------------------------------------------------------
# Real tokenizers (Hub)
# ---------------------------------------------------------------------------------------------

TRICKY_SUBJECTS = [
    "France",
    "Côte d'Ivoire",
    "São Tomé and Príncipe",
    "AT&T",
    "Mötley Crüe",
    "Yahoo!",
    "Panic! at the Disco",
    "Washington, D.C.",
    "Dr. Dre",
    "Cristiano Ronaldo",
    "Pokémon",
    "Jay-Z",
    "Ægir",
    "Eevee",
]
TEMPLATES = [
    "The capital city of {} is",  # subject in the middle
    "{} is headquartered in the city of",  # subject at the start
    "{}'s father is named",  # apostrophe glued to the subject
    "For university, {} attended",  # subject after a comma
]


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _text_up_to(tok, prompt: str, enc, pos: int) -> tuple[str, str]:
    """Text spelled by the tokens up to and including `pos`, and up to but excluding it (NFC).

    Normally the decoded ids. Some tokenizers cannot decode their own ids for a few characters:
    deepseek-llm-7b-base stores 13 accented letters (ö, ü, ú, ...) as added tokens that its ByteLevel decoder turns
    into U+FFFD (DEVIATIONS.md 2026-12-06). When the decoded text holds U+FFFD, the text is rebuilt from the
    character offsets instead (the quantity positions are computed from)."""
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    with_pos = tok.decode(ids[: pos + 1], skip_special_tokens=True)
    without_pos = tok.decode(ids[:pos], skip_special_tokens=True)
    if "\ufffd" in with_pos and "\ufffd" not in prompt:
        ends = [e for s, e in offs[:pos] if e > s]
        with_pos, without_pos = prompt[: offs[pos][1]], prompt[: max(ends)] if ends else ""
    return _nfc(with_pos), _nfc(without_pos)


@pytest.mark.hf
@pytest.mark.parametrize("template", TEMPLATES)
@pytest.mark.parametrize("subject", TRICKY_SUBJECTS)
def test_real_tokenizer_position_decodes_to_subject(m1_tokenizer, template, subject):
    """The chosen token is the last one needed to spell out the subject, and not one token later."""
    name, tok = m1_tokenizer
    start = template.index("{}")
    prompt = template.replace("{}", subject, 1)
    end = start + len(subject)
    enc = tok(prompt, return_offsets_mapping=True)
    pos = last_subject_token_index(enc["offset_mapping"], start, end)
    ids = enc["input_ids"]
    with_pos, without_pos = _text_up_to(tok, prompt, enc, pos)
    # Decoding up to and including the chosen token spells the whole subject (the token may also carry
    # the subject's trailing character merged with what follows, so compare on a prefix-cleaned basis).
    assert _nfc(subject) in with_pos, (name, prompt, pos, with_pos)
    # The token before must NOT already complete the subject (position is not too late).
    assert not without_pos.endswith(_nfc(subject)), (name, prompt, pos, without_pos)
    # And the chosen token must not start after the subject (position is not too late by overlap).
    s, e = enc["offset_mapping"][pos]
    assert s < end and e > start, (name, prompt, pos, (s, e))


@pytest.mark.hf
def test_batch_positions_match_single_after_left_padding(m1_tokenizer):
    """Positions computed on the left-padded batch equal the single-prompt position plus the pad count."""
    name, tok = m1_tokenizer
    prompts, spans = [], []
    for template in TEMPLATES:
        for subject in ["France", "São Tomé and Príncipe", "AT&T"]:
            start = template.index("{}")
            prompts.append(template.replace("{}", subject, 1))
            spans.append((start, start + len(subject)))
    enc = encode_batch(tok, prompts, spans)
    assert enc.input_ids.shape[0] == len(prompts)
    max_len = enc.input_ids.shape[1]
    for i, (prompt, (s, e)) in enumerate(zip(prompts, spans)):
        single = tok(prompt, return_offsets_mapping=True)
        pos_single = last_subject_token_index(single["offset_mapping"], s, e)
        n_pad = max_len - len(single["input_ids"])
        assert enc.positions[i].item() == pos_single + n_pad, (name, prompt)
        # the selected token is a real token, not padding, and is the same token id as in the single encoding
        assert enc.attention_mask[i, enc.positions[i]].item() == 1
        assert enc.input_ids[i, enc.positions[i]].item() == single["input_ids"][pos_single]


@pytest.mark.hf
def test_tokenizer_keeps_default_special_tokens(m1_tokenizer):
    """We never force BOS on or off: Llama adds one, Qwen does not. Positions are computed afterwards."""
    name, tok = m1_tokenizer
    ids = tok("The capital city of France is")["input_ids"]
    if tok.bos_token_id is not None and ("llama" in name.lower() or "gemma" in name.lower()):
        assert ids[0] == tok.bos_token_id
    if "qwen" in name.lower():
        assert ids[0] != tok.bos_token_id or tok.bos_token_id is None


# ---------------------------------------------------------------------------------------------
# Real CounterFact prompts (templates vary per record; subject may open the prompt or sit before a comma)
# ---------------------------------------------------------------------------------------------

_CF_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "counterfact", "counterfact.json")


def _counterfact_sample(n_per_relation: int = 40):
    """A seeded sample of kept CounterFact facts per relation, plus every fact whose subject has non-ASCII
    characters or ends in punctuation (the cases most likely to break offset mapping)."""
    import numpy as np
    import yaml

    from pkt.data import build_counterfact_facts, load_counterfact

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "configs", "relations.yaml")) as f:
        cfg = yaml.safe_load(f)
    facts, _ = build_counterfact_facts(load_counterfact(_CF_PATH), cfg["counterfact"]["relations"], [])
    rng = np.random.default_rng(0)
    out = []
    by_rel: dict[str, list] = {}
    for f in facts:
        by_rel.setdefault(f.relation, []).append(f)
    for rel, fs in sorted(by_rel.items()):
        idx = rng.choice(len(fs), size=min(n_per_relation, len(fs)), replace=False)
        out.extend(fs[i] for i in sorted(idx))
    tricky = [f for f in facts if (not f.subject.isascii()) or (not f.subject[-1].isalnum())]
    seen = {f.fact_id for f in out}
    out.extend(f for f in tricky if f.fact_id not in seen)
    return out


@pytest.mark.hf
@pytest.mark.skipif(not os.path.isfile(_CF_PATH), reason="run scripts/00_download_data.sh first")
def test_real_tokenizer_positions_on_counterfact_prompts(m1_tokenizer):
    """Same criteria as the tricky-subject test, on real CounterFact prompts, single and left-padded batch."""
    name, tok = m1_tokenizer
    facts = _counterfact_sample()
    assert len(facts) > 400
    failures = []
    for f in facts:
        enc = tok(f.prompt, return_offsets_mapping=True)
        pos = last_subject_token_index(enc["offset_mapping"], f.subj_start, f.subj_end)
        ids = enc["input_ids"]
        with_pos, without_pos = _text_up_to(tok, f.prompt, enc, pos)
        if _nfc(f.subject) not in with_pos or without_pos.endswith(_nfc(f.subject)):
            failures.append((f.prompt, pos, with_pos))
    assert not failures, (name, len(failures), failures[:5])
    # batched positions agree with single-prompt positions after left padding
    batch = facts[:64]
    enc_b = encode_batch(tok, [f.prompt for f in batch], [(f.subj_start, f.subj_end) for f in batch])
    for i, f in enumerate(batch):
        single = tok(f.prompt, return_offsets_mapping=True)
        p = last_subject_token_index(single["offset_mapping"], f.subj_start, f.subj_end)
        n_pad = enc_b.input_ids.shape[1] - len(single["input_ids"])
        assert enc_b.positions[i].item() == p + n_pad, (name, f.prompt)
