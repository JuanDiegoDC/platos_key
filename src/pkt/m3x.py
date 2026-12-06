"""Block I: exploratory follow-ups to Milestone 3 (after Registration 3's confirmatory results).

Pure helpers, tested in tests/test_m3x.py. Nothing here enters a confirmatory number.

Map A (pkt.scale) drops a training fact when its key norm, on the donor side or on the recipient side, is above
5 x the median norm of the pair's training keys at that layer. "Flagged" below always means that rule
(pkt.scale.outlier_keys), applied to whatever set of training keys is passed in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pkt.scale import OUTLIER_FACTOR, outlier_keys


def norm_ratios(K: np.ndarray) -> np.ndarray:
    """[n]: each key's L2 norm over the median norm of these keys."""
    K = np.asarray(K, dtype=np.float64)
    if K.ndim != 2:
        raise ValueError(f"need a [n, d] key matrix, got shape {K.shape}")
    norms = np.linalg.norm(K, axis=1)
    return norms / np.median(norms)


def frobenius_inflation(K: np.ndarray, flagged: np.ndarray | None = None, factor: float = OUTLIER_FACTOR) -> dict:
    """Frobenius inflation of a set of training keys: ‖K − mean(K)‖_F over ‖K' − mean(K')‖_F, where K' is K without
    the flagged keys (each matrix centred on its own mean, as the map's Frobenius scale does). `flagged` defaults to
    map A's rule on these keys. 1.0 when nothing is flagged."""
    K = np.asarray(K, dtype=np.float64)
    if K.ndim != 2:
        raise ValueError(f"need a [n, d] key matrix, got shape {K.shape}")
    flagged = outlier_keys(K, factor) if flagged is None else np.asarray(flagged, dtype=bool)
    if flagged.shape != (len(K),):
        raise ValueError(f"flag vector has shape {flagged.shape}, expected ({len(K)},)")
    if flagged.all():
        raise ValueError("every key is flagged; nothing to compare against")
    if not flagged.any():
        return {"n_flagged": 0, "inflation": 1.0}
    kept = K[~flagged]
    den = float(np.linalg.norm(kept - kept.mean(axis=0)))
    if den == 0:
        raise ValueError("the kept keys have zero centred Frobenius norm")
    return {"n_flagged": int(flagged.sum()), "inflation": float(np.linalg.norm(K - K.mean(axis=0)) / den)}


def measured_h5(gains: dict[str, float], n_flagged: dict[str, tuple[int, int]], min_gain: float = 5.0,
                max_abs_gain: float = 2.0) -> dict:
    """H5(b) and H5(c) with "affected" re-defined by measurement (exploratory; Registration 3's H5 is unchanged).

    gains: pair -> test gain of map A over map F in percentage points. n_flagged: pair -> (donor side, recipient
    side) number of the pair's training keys map A's rule flags at the cell. A side is affected when its count is
    at least 1. (b) median gain over pairs with an affected side, against >= 5 points; (c) median |gain| over
    pairs with nothing flagged on either side, against <= 2 points. A part with no pair is None."""
    if set(gains) != set(n_flagged):
        raise ValueError("gains and flag counts must cover the same pairs")
    b_pairs = [p for p in gains if n_flagged[p][0] > 0 or n_flagged[p][1] > 0]
    c_pairs = [p for p in gains if n_flagged[p][0] == 0 and n_flagged[p][1] == 0]
    med_b = float(np.median([gains[p] for p in b_pairs])) if b_pairs else None
    med_c = float(np.median([abs(gains[p]) for p in c_pairs])) if c_pairs else None
    return {"b_pairs": b_pairs, "b_median_gain": med_b, "b_median_gain_ge_5_points": None if med_b is None else bool(med_b >= min_gain),
            "c_pairs": c_pairs, "c_median_abs_gain": med_c,
            "c_median_abs_gain_le_2_points": None if med_c is None else bool(med_c <= max_abs_gain)}


def unpaired_facts(facts: pd.DataFrame, pairs: list[tuple[int, int]]) -> pd.DataFrame:
    """Facts of one split that pkt.evaluate.make_pairing left without a recipient prompt, with the reason.

    make_pairing skips a donor fact only when no other fact of the same relation in the split has a different
    answer; the two ways that happens are told apart here. Rows keep the order of `facts`."""
    paired = {d for d, _ in pairs}
    rel, obj = facts["relation"].to_numpy(), facts["object"].to_numpy()
    rows = []
    for i in range(len(facts)):
        if i in paired:
            continue
        same_rel = int((rel == rel[i]).sum())
        other_answer = int(((rel == rel[i]) & (obj != obj[i])).sum())
        if other_answer != 0:
            raise RuntimeError(f"fact {facts.iloc[i]['fact_id']} is unpaired although {other_answer} candidates exist")
        reason = "only fact of its relation in the split" if same_rel == 1 else \
            "every other fact of its relation in the split has the same answer"
        rows.append({**{c: facts.iloc[i][c] for c in facts.columns if c in ("fact_id", "relation", "subject", "object")},
                     "n_same_relation_in_split": same_rel, "n_with_other_answer": other_answer, "reason": reason})
    return pd.DataFrame(rows, columns=[c for c in ("fact_id", "relation", "subject", "object") if c in facts.columns]
                        + ["n_same_relation_in_split", "n_with_other_answer", "reason"])


# -------------------------------------------------------------------------------------------------
# Block J: sensitivity to the 5x threshold, cells map F could move to
# -------------------------------------------------------------------------------------------------


def threshold_gap(ratios: np.ndarray, flagged: np.ndarray) -> dict:
    """The two norm ratios nearest to map A's threshold on a set of keys: the largest among unflagged keys and the
    smallest among flagged keys (NaN when nothing is flagged). `flagged` is the rule's own mask (outlier_keys)."""
    r, flagged = np.asarray(ratios, dtype=np.float64), np.asarray(flagged, dtype=bool)
    if r.ndim != 1 or flagged.shape != r.shape:
        raise ValueError(f"need matching 1-d ratios and flags, got {r.shape} and {flagged.shape}")
    if flagged.all():
        raise ValueError("every key is flagged")
    return {"n_flagged": int(flagged.sum()), "max_unflagged": float(r[~flagged].max()),
            "min_flagged": float(r[flagged].min()) if flagged.any() else float("nan")}


def dropped_rows(K_A: np.ndarray, K_B: np.ndarray, factor: float) -> np.ndarray:
    """Rows (training facts) map A's rule drops with `factor` in place of 5: key norm above factor x the median norm
    of these training keys, on the donor side or on the recipient side (pkt.scale.keep_mask). Sorted."""
    from pkt.scale import keep_mask

    return np.flatnonzero(~keep_mask(K_A, K_B, float(factor)))


def useful_cells(grid: pd.DataFrame, share: float = 0.5) -> pd.DataFrame:
    """Cells of a validation grid (layer_A, layer_B, acc) whose accuracy is at least `share` of the grid's maximum."""
    top = float(grid["acc"].max())
    if not top > 0:
        raise ValueError("the grid's maximum accuracy is not positive")
    return grid[grid["acc"] >= share * top].sort_values(["layer_A", "layer_B"]).reset_index(drop=True)


# -------------------------------------------------------------------------------------------------
# Step 3: a tokenizer variant that prepends the model's configured start token
# -------------------------------------------------------------------------------------------------


def configured_start_token(hf_id: str) -> dict:
    """The start token a model's own files name, and its id: `bos_token` of tokenizer_config.json, looked up among
    the added tokens of tokenizer.json. Nothing is hard-coded; a missing or ambiguous entry fails."""
    import json

    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(hf_id, "tokenizer_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    with open(hf_hub_download(hf_id, "tokenizer.json"), encoding="utf-8") as f:
        tj = json.load(f)
    bos = cfg.get("bos_token")
    token = bos.get("content") if isinstance(bos, dict) else bos
    if not isinstance(token, str) or not token:
        raise ValueError(f"{hf_id}: tokenizer_config.json names no bos_token")
    ids = [int(t["id"]) for t in tj.get("added_tokens", []) if t["content"] == token]
    if len(ids) != 1:
        raise ValueError(f"{hf_id}: bos_token {token!r} appears {len(ids)} times among the added tokens of tokenizer.json")
    return {"hf_id": hf_id, "bos_token": token, "bos_token_id": ids[0], "add_bos_token_in_tokenizer_config": cfg.get("add_bos_token"),
            "source": "bos_token of tokenizer_config.json; id from added_tokens of tokenizer.json"}


def with_start_token(tok, bos_token: str, bos_token_id: int):
    """A copy of a fast tokenizer that prepends `bos_token` to every sequence (the original is not changed).

    The tokenizer's own post-processor is kept and a template "<bos> $A" is run after it, so every other token and
    its character offsets stay as they were; the start token has the empty span (0, 0), which
    pkt.positions.last_subject_token_index never selects. Padding side and pad token are those of `tok`.
    Refuses a token/id pair the tokenizer does not hold, and a tokenizer that already starts with that token."""
    import copy

    from tokenizers import processors

    if tok.convert_tokens_to_ids(bos_token) != bos_token_id:
        raise ValueError(f"token {bos_token!r} has id {tok.convert_tokens_to_ids(bos_token)} in this tokenizer, not {bos_token_id}")
    probe = tok("a b")["input_ids"]
    if probe and probe[0] == bos_token_id:
        raise ValueError(f"this tokenizer already starts every sequence with {bos_token!r}")
    out = copy.deepcopy(tok)
    template = processors.TemplateProcessing(single=f"{bos_token} $A", pair=f"{bos_token} $A $B", special_tokens=[(bos_token, bos_token_id)])
    old = out._tokenizer.post_processor
    out._tokenizer.post_processor = template if old is None else processors.Sequence([old, template])
    check = out("a b")["input_ids"]
    if check != [bos_token_id] + probe:
        raise RuntimeError(f"the variant gives {check}, expected {[bos_token_id] + probe}")
    return out
