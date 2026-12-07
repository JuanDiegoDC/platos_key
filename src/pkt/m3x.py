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


# =================================================================================================
# Block K, Question 1: directional linear predictivity (definitions: notes/m3x_blockk_expectation.md)
# =================================================================================================


def _t64(x, device):
    """float64 torch tensor on `device` from a numpy array or a tensor (tensors are not copied through numpy)."""
    import torch

    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=torch.float64)
    return torch.as_tensor(np.asarray(x, dtype=np.float64), device=device)


class RidgeKernel:
    """Dual ridge from one fit set of X keys, reusable for every Y layer and every α.

    X_fit [n, d_X] are the training keys of the fit set, X_eval [m, d_X] the keys to predict from. With
    X_c = X_fit − mean(X_fit) and K = X_c X_cᵀ = Q Λ Qᵀ (one eigendecomposition), the prediction for α is
        ŷ = μ_Y + (x − μ_X) X_cᵀ (K + λ I)⁻¹ Y_c,   λ = α · tr(K) / n,
    which is P · diag(1 / (Λ + λ)) · (Qᵀ Y_c) with P = (X_eval − μ_X) X_cᵀ Q. float64 throughout (torch, CPU or GPU).
    """

    def __init__(self, X_fit, X_eval, device: str | None = None):
        import torch

        self.device = torch.device(device or "cpu")
        X, Xe = _t64(X_fit, self.device), _t64(X_eval, self.device)
        if X.ndim != 2 or Xe.ndim != 2 or X.shape[1] != Xe.shape[1] or X.shape[0] < 2:
            raise ValueError(f"need X_fit [n >= 2, d] and X_eval [m, d], got {tuple(X.shape)} and {tuple(Xe.shape)}")
        mu = X.mean(dim=0)
        Xc = X - mu
        K = Xc @ Xc.T
        self.n, self.m = X.shape[0], Xe.shape[0]
        self.lam_unit = float(torch.trace(K)) / self.n  # λ for α = 1
        if not self.lam_unit > 0:
            raise ValueError("the fit keys have zero variance")
        evals, Q = torch.linalg.eigh(K)
        self.evals = evals.clamp_min(0.0)  # K is positive semi-definite; rounding can leave tiny negative values
        self.Q = Q
        self.P = (Xe - mu) @ Xc.T @ Q

    def row_errors(self, Y_fit, Y_eval, alphas) -> tuple[np.ndarray, np.ndarray]:
        """(sse [n_alpha, m], sst [m]): per evaluation row, ‖y − ŷ‖² for each α and ‖y − μ_Y‖² (μ_Y = fit mean)."""
        import torch

        Y, Ye = _t64(Y_fit, self.device), _t64(Y_eval, self.device)
        if Y.ndim != 2 or Y.shape[0] != self.n or Ye.ndim != 2 or Ye.shape != (self.m, Y.shape[1]):
            raise ValueError(f"need Y_fit [{self.n}, d] and Y_eval [{self.m}, d], got {tuple(Y.shape)} and {tuple(Ye.shape)}")
        mu = Y.mean(dim=0)
        G = self.Q.T @ (Y - mu)
        R0 = Ye - mu
        sst = (R0 ** 2).sum(dim=1)
        sse = [((R0 - (self.P / (self.evals + float(a) * self.lam_unit)) @ G) ** 2).sum(dim=1) for a in alphas]
        return torch.stack(sse).cpu().numpy(), sst.cpu().numpy()


def _r2(sse: np.ndarray, sst: np.ndarray) -> float:
    den = float(sst.sum())
    if not den > 0:
        raise ValueError("the evaluation keys do not vary around the training mean; R² is undefined")
    return 1.0 - float(sse.sum()) / den


def ridge_predictivity(X_fit, Y_fit, X_eval, Y_eval, alpha: float, device: str | None = None) -> float:
    """LP as defined in the Block K expectation: R² = 1 − Σ‖y − ŷ‖² / Σ‖y − μ_Y‖² over the evaluation rows, ŷ the
    dual-ridge prediction fitted on (X_fit, Y_fit) with λ = α · tr(X_c X_cᵀ) / n, μ_Y the mean of Y_fit."""
    sse, sst = RidgeKernel(X_fit, X_eval, device).row_errors(Y_fit, Y_eval, [alpha])
    return _r2(sse[0], sst)


def ridge_predictivity_batched(X_fit, X_eval, Y_fits, Y_evals, alphas, eval_masks=None, device: str | None = None) -> np.ndarray:
    """R² [n_Y_layers, n_alpha] for one donor layer and one fit set: one eigendecomposition of the donor kernel serves
    every recipient layer and every α. eval_masks: one bool [m] per recipient layer (rows kept in both sums)."""
    if len(Y_fits) != len(Y_evals) or (eval_masks is not None and len(eval_masks) != len(Y_fits)):
        raise ValueError("need one Y_fit, one Y_eval and (if given) one mask per recipient layer")
    kernel = RidgeKernel(X_fit, X_eval, device)
    out = np.empty((len(Y_fits), len(alphas)), dtype=np.float64)
    for i, (Y, Ye) in enumerate(zip(Y_fits, Y_evals)):
        sse, sst = kernel.row_errors(Y, Ye, alphas)
        keep = np.ones(kernel.m, dtype=bool) if eval_masks is None else np.asarray(eval_masks[i], dtype=bool)
        if keep.shape != (kernel.m,):
            raise ValueError(f"mask {i} has shape {keep.shape}, expected ({kernel.m},)")
        out[i] = [_r2(sse[a][keep], sst[keep]) for a in range(len(alphas))]
    return out


def eval_keep_mask(K_train: np.ndarray, K_eval: np.ndarray, factor: float = OUTLIER_FACTOR) -> np.ndarray:
    """Bool [m]: evaluation keys whose norm is not above factor x the median norm of the training keys (the median
    map A's rule uses at the layer, pkt.scale.outlier_keys: strictly above is out)."""
    med = float(np.median(np.linalg.norm(np.asarray(K_train, dtype=np.float64), axis=1)))
    return ~(np.linalg.norm(np.asarray(K_eval, dtype=np.float64), axis=1) > factor * med)


def q1_reading(rho: list[float], miss: list[float], half_D: list[float], hi: float = 0.70, lo: float = 0.40, share: float = 0.75) -> dict:
    """Question 1's reading as fixed in the expectation. An undefined miss counts neither as below nor as at least D/2."""
    r, m, h = (np.asarray(x, dtype=np.float64) for x in (rho, miss, half_D))
    if not (r.shape == m.shape == h.shape) or r.size == 0:
        raise ValueError("need one rho, one miss and one D/2 per pair")
    med = float(np.median(r))  # NaN if any rho is undefined: then neither threshold is met
    below, at_least = m < h, m >= h
    if med >= hi and below.mean() >= share:
        reading = "direction suffices"
    elif med < lo or at_least.mean() >= share:
        reading = "geometry misses even with direction"
    else:
        reading = "partial"
    return {"reading": reading, "n_pairs": int(r.size), "median_rho_LP": med, "n_rho_undefined": int(np.isnan(r).sum()),
            "n_miss_below_half_D": int(below.sum()), "n_miss_at_least_half_D": int(at_least.sum()), "n_miss_undefined": int(np.isnan(m).sum()),
            "share_miss_below_half_D": float(below.mean()), "share_miss_at_least_half_D": float(at_least.mean())}


# =================================================================================================
# Block K, Question 2: donor-only facts, the three "stored" checks, verdicts
# =================================================================================================


def donor_only_facts(facts: pd.DataFrame, donor_recalled: set, recipient_recalled: set, splits: tuple = ("val", "test")) -> pd.DataFrame:
    """Primary facts of `splits` that the donor recalls and the recipient does not, in the order of `facts`."""
    keep = facts["primary"] & facts["split"].isin(splits) & facts["fact_id"].isin(donor_recalled) & ~facts["fact_id"].isin(recipient_recalled)
    return facts[keep].reset_index(drop=True)


def cross_pairing(donor_rows: pd.DataFrame, recipient_rows: pd.DataFrame, seed: int) -> tuple[list[tuple[int, int]], list[int]]:
    """For each donor-only fact (row d of donor_rows) a recipient prompt (row r of recipient_rows): same relation, same
    split, different answer, drawn with one numpy default_rng(seed) in row order (as pkt.evaluate.make_pairing).
    Returns (pairs, skipped): donor rows without an eligible partner are skipped and listed."""
    rng = np.random.default_rng(seed)
    rel, spl, obj = (recipient_rows[c].to_numpy() for c in ("relation", "split", "object"))
    pairs, skipped = [], []
    for d, (r_, s_, o_) in enumerate(zip(donor_rows["relation"], donor_rows["split"], donor_rows["object"])):
        cand = np.flatnonzero((rel == r_) & (spl == s_) & (obj != o_))
        if cand.size == 0:
            skipped.append(d)
            continue
        pairs.append((d, int(rng.choice(cand))))
    return pairs, skipped


def cross_chance_rate(donor_rows: pd.DataFrame, shared: pd.DataFrame) -> dict:
    """Chance that a fact of the same relation drawn from the pair's shared facts (all splits) has the donor-only
    fact's answer, averaged over the donor-only facts (the sweeps' within-relation chance rate, for facts that are not
    themselves among the shared facts)."""
    counts = shared.groupby(["relation", "object"]).size().to_dict()
    totals = shared.groupby("relation").size().to_dict()
    rates = [counts.get((r, o), 0) / totals[r] for r, o in zip(donor_rows["relation"], donor_rows["object"]) if totals.get(r, 0) > 0]
    return {"rate": float(np.mean(rates)) if rates else None, "n": len(rates), "n_without_shared_fact_in_relation": int(len(donor_rows) - len(rates))}


def few_shot_prompt(query, pool: pd.DataFrame, seed: int, index: int, n_examples: int = 3) -> dict | None:
    """Check (a): the query prompt preceded by three examples, each written as its prompt, " " + its answer, a newline.

    Examples: facts of `pool` (the facts the recipient recalls) in the training split, of the query's relation, with
    another answer than the query's and another fact_id; drawn without replacement with default_rng([seed, index])
    (index = the fact's row in facts.parquet). None when fewer than n_examples are eligible."""
    ok = (pool["split"] == "train") & (pool["relation"] == query["relation"]) & (pool["object"] != query["object"]) & (pool["fact_id"] != query["fact_id"])
    elig = pool[ok]
    if len(elig) < n_examples:
        return None
    pick = np.random.default_rng([int(seed), int(index)]).choice(len(elig), size=n_examples, replace=False)
    ex = elig.iloc[pick]
    prefix = "".join(f"{p} {o}\n" for p, o in zip(ex["prompt"], ex["object"]))
    return {"prompt": prefix + query["prompt"], "example_fact_ids": ex["fact_id"].tolist(), "prefix_chars": len(prefix)}


def lre_paraphrase_template(templates_zs: list[str], own_template: str) -> str | None:
    """The relation's first prompt_templates_zs entry that differs from the template the fact's prompt uses."""
    for t in templates_zs:
        if t != own_template:
            return t
    return None


def counterfact_index(records: list[dict], relations: dict[str, str]) -> dict[tuple[str, str], dict]:
    """(relation name, subject) -> the CounterFact record a fact was built from: within a relation, the first record
    by case_id with that (stripped) subject, which is pkt.data.build_counterfact_facts's rule."""
    out: dict[tuple[str, str], dict] = {}
    for r in sorted(records, key=lambda r: r["case_id"]):
        rw = r["requested_rewrite"]
        if rw["relation_id"] in relations:
            out.setdefault((relations[rw["relation_id"]], rw["subject"].strip()), r)
    return out


def paraphrase_prompt(fact, lre_relations: dict[str, dict], cf_index: dict[tuple[str, str], dict]) -> dict:
    """Check (b)'s prompt for one fact: {"prompt", "subj_start", "subj_end", "skip_reason", "case_id", "template"}.

    LRE: the relation's first zero-shot template that differs from the fact's own template (the entry of
    prompt_templates that produces fact["prompt"]). CounterFact: the first paraphrase prompt of the fact's record.
    prompt is None (with a reason) when the relation has no other template, the record has no paraphrase, or the
    paraphrase does not contain the subject."""
    from pkt.data import build_prompt

    subject = fact["subject"]
    out = {"prompt": None, "subj_start": None, "subj_end": None, "skip_reason": None, "case_id": None, "template": None}
    if fact["source"] == "lre":
        rel = lre_relations[fact["relation"]]
        own = [t for t in rel["prompt_templates"] if build_prompt(t, subject)[0] == fact["prompt"]]
        if not own:
            raise ValueError(f"{fact['fact_id']}: no prompt_templates entry of {fact['relation']} produces its prompt")
        t = lre_paraphrase_template(rel["prompt_templates_zs"], own[0])
        if t is None:
            return {**out, "skip_reason": "no zero-shot template differs from the fact's template"}
        prompt, s, e = build_prompt(t, subject)
        return {**out, "prompt": prompt, "subj_start": s, "subj_end": e, "template": t}
    if fact["source"] != "counterfact":
        raise ValueError(f"{fact['fact_id']}: unknown source {fact['source']!r}")
    rec = cf_index[(fact["relation"], subject)]
    out["case_id"] = int(rec["case_id"])
    para = rec.get("paraphrase_prompts") or []
    if not para:
        return {**out, "skip_reason": "the CounterFact record has no paraphrase prompt"}
    if subject not in para[0]:
        return {**out, "skip_reason": "the first paraphrase prompt does not contain the subject"}
    s = para[0].rindex(subject)
    return {**out, "prompt": para[0], "subj_start": s, "subj_end": s + len(subject)}


def ranking_candidates(correct: str, relation_answers, seed: int = 0, max_candidates: int = 50) -> list[str]:
    """Check (c)'s candidates: the correct answer plus up to max_candidates − 1 other distinct answers of the relation.
    The relation's sorted distinct answers are put in one seeded order (default_rng(seed).permutation); the others are
    the first of that order that are not the correct answer, so every fact of a relation draws from the same order."""
    distinct = sorted(set(relation_answers))
    if correct not in distinct:
        raise ValueError(f"the correct answer {correct!r} is not among the relation's answers")
    order = [distinct[i] for i in np.random.default_rng(seed).permutation(len(distinct))]
    return [correct] + [a for a in order if a != correct][: max_candidates - 1]


def candidate_ids(tokenizer, prompt: str, candidate: str) -> tuple[list[int], int, bool]:
    """(token ids of prompt + " " + candidate, number of prompt tokens, flagged). Flagged: the prompt's tokens are not
    a proper prefix of the full sequence, so "the tokens of the answer after the prompt" are not defined."""
    p = list(tokenizer(prompt)["input_ids"])
    full = list(tokenizer(prompt + " " + candidate)["input_ids"])
    return full, len(p), bool(len(full) <= len(p) or full[: len(p)] != p)


def score_continuations(forward, sequences: list[list[int]], n_prompt: list[int], pad_id: int, batch_size: int) -> np.ndarray:
    """Teacher-forced log-probability of each sequence's tokens after its first n_prompt tokens: Σ_t log p(ids[t] | ids[:t]).
    forward(input_ids, attention_mask) -> logits [B, T, V]; batches are left-padded (as everywhere in the project)."""
    import torch

    if len(sequences) != len(n_prompt):
        raise ValueError("need one prompt length per sequence")
    for s, n in zip(sequences, n_prompt):
        if not 1 <= n < len(s):
            raise ValueError(f"a sequence of {len(s)} tokens has no token after a prompt of {n} (or the prompt is empty)")
    out = np.empty(len(sequences), dtype=np.float64)
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start : start + batch_size]
        T = max(len(s) for s in batch)
        ids = torch.full((len(batch), T), int(pad_id), dtype=torch.long)
        mask = torch.zeros((len(batch), T), dtype=torch.long)
        for i, s in enumerate(batch):
            ids[i, T - len(s):] = torch.tensor(s, dtype=torch.long)
            mask[i, T - len(s):] = 1
        logits = forward(ids, mask)
        for i, s in enumerate(batch):
            n, off = n_prompt[start + i], T - len(s)
            pos = torch.arange(off + n - 1, T - 1, device=logits.device)                  # positions that predict the answer tokens
            lp = torch.log_softmax(logits[i, pos].double(), dim=-1)
            tgt = torch.tensor(s[n:], dtype=torch.long, device=logits.device)
            out[start + i] = float(lp[torch.arange(len(tgt), device=logits.device), tgt].sum())
    return out


def rank_of_correct(correct_score: float, other_scores) -> int:
    """1 + the number of other candidates whose score is at least the correct answer's (rank 1 = strictly the highest)."""
    return 1 + int((np.asarray(other_scores, dtype=np.float64) >= correct_score).sum())


def stored_split(checks: pd.DataFrame) -> pd.DataFrame:
    """Adds `stored` (passes at least one of pass_a, pass_b, pass_c) and `checks_passed` ("a+c", "" ...). A skipped
    check must be recorded as False (not missing) by the caller, next to its own skip column. One row per fact."""
    if checks["fact_id"].duplicated().any():
        raise ValueError("a fact appears twice in the checks")
    cols = ["pass_a", "pass_b", "pass_c"]
    if checks[cols].isna().any().any():
        raise ValueError("a check outcome is missing; record a skipped check as False and count the skip")
    P = checks[cols].astype(bool).to_numpy()
    out = checks.copy()
    out["stored"] = P.any(axis=1)
    out["checks_passed"] = ["+".join(n for n, p in zip("abc", row) if p) for row in P]
    return out


def row_peak_depth(layers, values, n_layers: int, frac: float = 0.90) -> float:
    """Peak donor depth along one row of a surface: the mean depth (layer + 1) / n_layers of the cells whose value is at
    least frac x the row's maximum; NaN when the maximum is not positive."""
    l, v = np.asarray(layers, dtype=np.float64), np.asarray(values, dtype=np.float64)
    if l.shape != v.shape or v.size == 0 or np.isnan(v).any():
        raise ValueError("need one defined value per layer")
    if not v.max() > 0:
        return float("nan")
    return float(((l[v >= frac * v.max()] + 1) / n_layers).mean())


def answer_verdict(transfer: float, self_swap: float, best_control: float, diff_lo: float, carried: float = 10.0, address: float = 5.0) -> str:
    """Per-pair verdict on not-stored donor-only facts (all in points): "answer carried" if transfer exceeds
    max(self-swap, best control) by at least 10 points and the paired CI of transfer − self-swap lies above zero;
    "address only" if it exceeds the maximum by less than 5 points; "mixed" otherwise."""
    margin = transfer - max(self_swap, best_control)
    if margin < address:
        return "address only"
    if margin >= carried and diff_lo > 0:
        return "answer carried"
    return "mixed"


def q2_reading(verdicts: list[str], stored_margins: list[float], share: float = 0.75, min_stored_margin: float = 10.0) -> dict:
    """Question 2's reading. verdicts: one per evaluable pair. stored_margins: per pair, transfer on stored facts minus
    its own best control, in points (the median over these pairs enters "address")."""
    n = len(verdicts)
    med = float(np.median(stored_margins)) if len(stored_margins) else float("nan")
    out = {"n_evaluable": n, "n_answer_carried": verdicts.count("answer carried"), "n_address_only": verdicts.count("address only"),
           "n_mixed": verdicts.count("mixed"), "median_stored_transfer_minus_best_control": med}
    if n == 0:
        return {**out, "reading": "undefined (no evaluable pair)"}
    if out["n_answer_carried"] / n >= share:
        reading = "answer"
    elif out["n_address_only"] / n >= share and med >= min_stored_margin:
        reading = "address"
    else:
        reading = "mixed"
    return {**out, "reading": reading}
