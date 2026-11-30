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


# -------------------------------------------------------------------------------------------------
# Layer grid and depth
# -------------------------------------------------------------------------------------------------


def depth_fraction(layer: int, n_layers: int) -> float:
    """Fraction of blocks applied at the output of block `layer` (0-indexed): (layer + 1) / n_layers."""
    return (layer + 1) / n_layers


def layer_grid(n_layers: int, max_depth: float = 0.70) -> list[int]:
    """Every layer for models with <= 28 layers, every second layer otherwise, within the first 70% of depth."""
    step = 1 if n_layers <= 28 else 2
    return [l for l in range(0, n_layers, step) if depth_fraction(l, n_layers) <= max_depth + 1e-12]


# -------------------------------------------------------------------------------------------------
# Donor/recipient pairing and selection
# -------------------------------------------------------------------------------------------------


def make_pairing(facts, seed: int) -> list[tuple[int, int]]:
    """For each donor row d, pick a recipient row r from the same relation with a different answer (seeded).

    `facts` is a DataFrame (one split only) with columns relation, object. Returns (donor_idx, recipient_idx)
    positional pairs; donors with no eligible partner are skipped.
    """
    import numpy as np

    if facts["split"].nunique() > 1:
        raise ValueError("pairing must be done within one split")
    rng = np.random.default_rng(seed)
    relations = facts["relation"].to_numpy()
    objects = facts["object"].to_numpy()
    pairs: list[tuple[int, int]] = []
    for d in range(len(facts)):
        candidates = np.flatnonzero((relations == relations[d]) & (objects != objects[d]))
        if candidates.size == 0:
            continue
        pairs.append((d, int(rng.choice(candidates))))
    return pairs


def select_best_cell(grid) -> tuple[int, int]:
    """Argmax of validation accuracy over grid cells; ties go to the lowest (layer_A, layer_B)."""
    g = grid.sort_values(["layer_A", "layer_B"]).reset_index(drop=True)
    best = g["acc"].max()
    row = g[g["acc"] == best].iloc[0]
    return int(row["layer_A"]), int(row["layer_B"])


# -------------------------------------------------------------------------------------------------
# Pair data: cached keys of two models on the facts both recall
# -------------------------------------------------------------------------------------------------


class PairData:
    """Keys of donor A and recipient B on the facts both models recall, with split and prompt information.

    Keys are memory-mapped float16 arrays from cache/keys/<model>/<relation>.npy and read as float64 per layer.
    """

    def __init__(self, cache_root: str, donor: str, recipient: str, facts_path: str):
        import os

        import numpy as np
        import pandas as pd

        self.donor, self.recipient = donor, recipient
        facts = pd.read_parquet(facts_path)
        self._arrays: dict[tuple[str, str], np.ndarray] = {}
        frames = []
        for side, model in (("A", donor), ("B", recipient)):
            d = os.path.join(cache_root, model)
            if not os.path.isdir(d):
                raise FileNotFoundError(f"no cached keys at {d}")
            rows = []
            for fn in sorted(os.listdir(d)):
                if not fn.endswith(".index.parquet"):
                    continue
                relation = fn[: -len(".index.parquet")]
                idx = pd.read_parquet(os.path.join(d, fn))
                arr = np.load(os.path.join(d, f"{relation}.npy"), mmap_mode="r")
                if arr.shape[0] != len(idx):
                    raise ValueError(f"{model}/{relation}: {arr.shape[0]} keys but {len(idx)} index rows")
                self._arrays[(side, relation)] = arr
                rows.append(idx[["fact_id", "row"]].assign(relation=relation).rename(columns={"row": f"row_{side}"}))
            frames.append(pd.concat(rows, ignore_index=True))
        shared = frames[0].merge(frames[1], on=["fact_id", "relation"], how="inner")
        self.table = shared.merge(facts, on=["fact_id", "relation"], how="inner").reset_index(drop=True)
        if len(self.table) != len(shared):
            raise ValueError("cached fact_ids missing from facts.parquet")
        a0 = next(v for (s, _), v in self._arrays.items() if s == "A")
        b0 = next(v for (s, _), v in self._arrays.items() if s == "B")
        self.n_layers_A, self.d_A = a0.shape[1], a0.shape[2]
        self.n_layers_B, self.d_B = b0.shape[1], b0.shape[2]

    def facts(self, split: str):
        """Facts of one split (both models recall them), positional index reset."""
        return self.table[self.table["split"] == split].reset_index(drop=True)

    def keys(self, side: str, facts, layer: int):
        """float64 [len(facts), d] keys of model `side` ('A' donor or 'B' recipient) at `layer`, aligned to rows."""
        import numpy as np

        d = self.d_A if side == "A" else self.d_B
        out = np.empty((len(facts), d), dtype=np.float64)
        col = f"row_{side}"
        for relation, sub in facts.groupby("relation", sort=False):
            arr = self._arrays[(side, relation)]
            out[sub.index.to_numpy()] = arr[sub[col].to_numpy(), layer, :].astype(np.float64)
        return out

    def split_sizes(self) -> dict[str, int]:
        return {s: int((self.table["split"] == s).sum()) for s in ("train", "val", "test")}


def load_pair(cache_root: str, donor: str, recipient: str, facts_path: str) -> PairData:
    return PairData(cache_root, donor, recipient, facts_path)


# -------------------------------------------------------------------------------------------------
# Swap evaluation
# -------------------------------------------------------------------------------------------------


def run_swap(model, tokenizer, facts, pairs: list[tuple[int, int]], values, layer_B: int, batch_size: int,
             max_new_tokens: int = 8) -> dict:
    """Insert values[i] at the last subject token of recipient prompt pairs[i][1], layer `layer_B`; success if
    the continuation starts with the donor answer of pairs[i][0]. `values` is None for the no-swap control."""
    import numpy as np
    import torch

    from pkt.patching import PatchSpec, greedy_generate

    d_idx = [d for d, _ in pairs]
    r_idx = [r for _, r in pairs]
    rec = facts.iloc[r_idx]
    prompts = rec["prompt"].tolist()
    spans = list(zip(rec["subj_start"].tolist(), rec["subj_end"].tolist()))
    answers = facts.iloc[d_idx]["object"].tolist()
    if values is None:
        continuations = greedy_generate(model, tokenizer, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size)
    else:
        values = np.asarray(values)
        if values.shape != (len(pairs), values.shape[1]):
            raise ValueError(f"values must be [n_pairs, d_B], got {values.shape}")
        spec = PatchSpec(layer=layer_B, spans=spans, values=torch.from_numpy(values.astype(np.float32)))
        continuations = greedy_generate(model, tokenizer, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size, patch=spec)
    successes = np.array([starts_with_answer(c, a) for c, a in zip(continuations, answers)], dtype=bool)
    return {
        "acc": float(successes.mean()) if len(successes) else float("nan"),
        "n": int(len(successes)),
        "successes": successes,
        "continuations": continuations,
        "donor_fact_id": facts.iloc[d_idx]["fact_id"].tolist(),
        "recipient_fact_id": rec["fact_id"].tolist(),
    }


# -------------------------------------------------------------------------------------------------
# Pair count report (step 2)
# -------------------------------------------------------------------------------------------------


def pair_count_report(recalls: dict, facts, min_shared: int = 1500, min_test: int = 200) -> dict:
    """Facts recalled by each model and by each unordered pair, per relation and per split, with flags."""
    import itertools

    per_model = {}
    recalled_sets = {}
    for model, df in recalls.items():
        ids = set(df.loc[df["recalled"], "fact_id"])
        recalled_sets[model] = ids
        sub = facts[facts["fact_id"].isin(ids)]
        per_model[model] = {
            "n_recalled": len(ids),
            "recall": round(len(ids) / len(facts), 4),
            "per_relation": sub.groupby("relation").size().to_dict(),
            "per_split": sub.groupby("split").size().to_dict(),
        }
    pairs = {}
    for a, b in itertools.combinations(sorted(recalls), 2):
        ids = recalled_sets[a] & recalled_sets[b]
        sub = facts[facts["fact_id"].isin(ids)]
        per_split = {s: int((sub["split"] == s).sum()) for s in ("train", "val", "test")}
        flags = []
        if len(ids) < min_shared:
            flags.append(f"shared<{min_shared}")
        if per_split["test"] < min_test:
            flags.append(f"test<{min_test}")
        pairs[f"{a}|{b}"] = {
            "n_shared": len(ids),
            "per_split": per_split,
            "per_relation": {k: int(v) for k, v in sub.groupby("relation").size().items()},
            "flags": flags,
        }
    return {"n_facts": len(facts), "per_model": per_model, "pairs": pairs, "min_shared": min_shared, "min_test": min_test}


def format_pair_counts_md(report: dict) -> str:
    lines = ["# Recall counts", "", f"Total facts: {report['n_facts']}", "", "## Per model", "",
             "| model | recalled | recall | train | val | test |", "|---|---|---|---|---|---|"]
    for m, r in report["per_model"].items():
        ps = r["per_split"]
        lines.append(f"| {m} | {r['n_recalled']} | {r['recall']:.1%} | {ps.get('train', 0)} | {ps.get('val', 0)} | {ps.get('test', 0)} |")
    lines += ["", f"## Per pair (flags: shared < {report['min_shared']}, test < {report['min_test']})", "",
              "| pair | shared | train | val | test | flags |", "|---|---|---|---|---|---|"]
    for p, r in report["pairs"].items():
        ps = r["per_split"]
        lines.append(f"| {p} | {r['n_shared']} | {ps['train']} | {ps['val']} | {ps['test']} | {' '.join(r['flags']) or '-'} |")
    lines += ["", "## Per relation (shared facts per pair)", ""]
    relations = sorted({rel for r in report["pairs"].values() for rel in r["per_relation"]})
    if relations:
        pair_names = list(report["pairs"])
        lines.append("| relation | " + " | ".join(pair_names) + " |")
        lines.append("|---|" + "---|" * len(pair_names))
        for rel in relations:
            lines.append(f"| {rel} | " + " | ".join(str(report["pairs"][p]["per_relation"].get(rel, 0)) for p in pair_names) + " |")
    return "\n".join(lines) + "\n"
