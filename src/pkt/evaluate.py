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

    def __init__(self, cache_root: str, donor: str, recipient: str, facts_path: str, primary_only: bool = True):
        """primary_only (default): drop facts of exploratory relations (DEVIATIONS.md 2026-12-01), so they
        never enter maps, layer selection or Gate 1. Cached keys for them are ignored, not deleted."""
        import os

        import numpy as np
        import pandas as pd

        self.donor, self.recipient = donor, recipient
        facts = pd.read_parquet(facts_path)
        if primary_only:
            if "primary" not in facts.columns:
                raise KeyError(f"{facts_path} has no 'primary' column; rebuild facts with scripts/01_build_facts.py")
            facts = facts[facts["primary"]]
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
        if primary_only:
            # keys cached for exploratory relations are expected; only primary facts must all be in facts.parquet
            shared = shared[shared["relation"].isin(set(facts["relation"]))]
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


def same_relation_chance_rate(table) -> dict:
    """Chance that another fact of the same relation has the donor's answer (descriptive, not part of Gate 1).

    `table` holds one pair's shared primary facts in all splits (columns relation, object, split). For each
    relation r with n_r >= 2 shared facts: rate_r = sum over answers of c(c-1) / (n_r(n_r-1)), i.e. sampling
    another fact without replacement. Relations are weighted by their share of the test facts. Test facts in a
    relation with a single shared fact have no other fact (and no recipient), so they are excluded from the
    weights and counted in the output.
    """
    test_counts = table.loc[table["split"] == "test", "relation"].value_counts()
    if test_counts.sum() == 0:
        raise ValueError("no test facts: the chance rate is weighted by the test set")
    per_relation: dict[str, dict] = {}
    num = 0.0
    n_weight = 0
    n_excluded = 0
    for rel, n_test in test_counts.items():
        objs = table.loc[table["relation"] == rel, "object"]
        n = len(objs)
        if n < 2:
            n_excluded += int(n_test)
            continue
        counts = objs.value_counts().to_numpy()
        rate = float((counts * (counts - 1)).sum() / (n * (n - 1)))
        per_relation[str(rel)] = {"n_all_splits": int(n), "n_test": int(n_test), "rate": rate}
        num += int(n_test) * rate
        n_weight += int(n_test)
    return {"rate": num / n_weight if n_weight else None, "per_relation": per_relation,
            "n_test_weighted": n_weight, "n_test_excluded_singleton_relation": n_excluded}


def pair_count_report(recalls: dict, facts, min_shared: int = 1500, min_test: int = 200) -> dict:
    """Facts recalled by each model and by each unordered pair, per relation, source and split, with flags.

    Counts, flags and chance rates use primary facts only; exploratory relations are counted separately.
    `facts` must have the columns `primary` and `source` (facts built after DEVIATIONS.md 2026-12-01).
    For each pair's shared test facts the report gives two chance hit rates:
    - test_chance_hit_rate: sum of p_o^2 over the pooled test answers (the quantity shown next to controls);
    - test_chance_hit_rate_within_relation: the same within each relation, weighted by its share of test
      facts, which matches the pairing (donor and recipient always share a relation).
    """
    import itertools

    from pkt.data import chance_hit_rate

    for col in ("primary", "source"):
        if col not in facts.columns:
            raise KeyError(f"facts has no {col!r} column; rebuild facts with scripts/01_build_facts.py")
    primary = facts[facts["primary"]]
    exploratory = facts[~facts["primary"]]
    per_model = {}
    recalled_sets = {}
    for model, df in recalls.items():
        ids = set(df.loc[df["recalled"], "fact_id"])
        recalled_sets[model] = ids
        sub = primary[primary["fact_id"].isin(ids)]
        per_model[model] = {
            "n_recalled": len(sub),
            "recall": round(len(sub) / len(primary), 4),
            "per_source": {
                src: {"n": int((primary["source"] == src).sum()), "recalled": int((sub["source"] == src).sum())}
                for src in sorted(primary["source"].unique())
            },
            "per_relation": {k: int(v) for k, v in sub.groupby("relation").size().items()},
            "per_split": {k: int(v) for k, v in sub.groupby("split").size().items()},
            "n_recalled_exploratory": int(exploratory["fact_id"].isin(ids).sum()),
        }
    pairs = {}
    for a, b in itertools.combinations(sorted(recalls), 2):
        ids = recalled_sets[a] & recalled_sets[b]
        sub = primary[primary["fact_id"].isin(ids)]
        per_split = {s: int((sub["split"] == s).sum()) for s in ("train", "val", "test")}
        test = sub[sub["split"] == "test"]
        chance = chance_hit_rate(test["object"].tolist()) if len(test) else None
        chance_within = (
            float(sum(len(g) * chance_hit_rate(g["object"].tolist()) for _, g in test.groupby("relation")) / len(test))
            if len(test) else None
        )
        flags = []
        if len(sub) < min_shared:
            flags.append(f"shared<{min_shared}")
        if per_split["test"] < min_test:
            flags.append(f"test<{min_test}")
        pairs[f"{a}|{b}"] = {
            "n_shared": len(sub),
            "per_split": per_split,
            "per_source": {k: int(v) for k, v in sub.groupby("source").size().items()},
            "per_relation": {k: int(v) for k, v in sub.groupby("relation").size().items()},
            "test_chance_hit_rate": chance,
            "test_chance_hit_rate_within_relation": chance_within,
            "n_shared_exploratory": int(exploratory["fact_id"].isin(ids).sum()),
            "flags": flags,
        }
    return {"n_facts": len(primary), "n_facts_exploratory": len(exploratory), "per_model": per_model,
            "pairs": pairs, "min_shared": min_shared, "min_test": min_test}


def format_pair_counts_md(report: dict) -> str:
    """Markdown view of pair_count_report: primary facts in every table, exploratory counts in their own column."""
    sources = sorted({src for r in report["per_model"].values() for src in r["per_source"]})
    lines = ["# Recall counts", "",
             f"Primary facts: {report['n_facts']}. Exploratory facts (relations below 20 effective answers, "
             f"not used in any primary analysis): {report['n_facts_exploratory']}.", "", "## Per model (primary facts)", "",
             "| model | recalled | recall | " + " | ".join(f"{s} recalled" for s in sources)
             + " | train | val | test | exploratory recalled |",
             "|---|---|---|" + "---|" * len(sources) + "---|---|---|---|"]
    for m, r in report["per_model"].items():
        ps = r["per_split"]
        src_cells = " | ".join(
            f"{r['per_source'][s]['recalled']}/{r['per_source'][s]['n']} ({r['per_source'][s]['recalled'] / r['per_source'][s]['n']:.1%})"
            for s in sources)
        lines.append(f"| {m} | {r['n_recalled']} | {r['recall']:.1%} | {src_cells} | {ps.get('train', 0)} | "
                     f"{ps.get('val', 0)} | {ps.get('test', 0)} | {r['n_recalled_exploratory']} |")
    lines += ["", f"## Per pair, primary facts (flags: shared < {report['min_shared']}, test < {report['min_test']})", "",
              "Chance = sum of p_o^2 over the pair's test answers (pooled; and within relation, weighted by "
              "test facts, which matches the same-relation pairing).", "",
              "| pair | shared | " + " | ".join(sources) + " | train | val | test | chance (pooled) | chance (within relation) "
              "| exploratory shared | flags |",
              "|---|---|" + "---|" * len(sources) + "---|---|---|---|---|---|---|"]
    for p, r in report["pairs"].items():
        ps = r["per_split"]
        fmt = lambda x: "-" if x is None else f"{x:.4f}"  # noqa: E731
        lines.append(f"| {p} | {r['n_shared']} | " + " | ".join(str(r["per_source"].get(s, 0)) for s in sources)
                     + f" | {ps['train']} | {ps['val']} | {ps['test']} | {fmt(r['test_chance_hit_rate'])} | "
                     f"{fmt(r['test_chance_hit_rate_within_relation'])} | {r['n_shared_exploratory']} | "
                     f"{' '.join(r['flags']) or '-'} |")
    lines += ["", "## Per relation (shared primary facts per pair)", ""]
    relations = sorted({rel for r in report["pairs"].values() for rel in r["per_relation"]})
    if relations:
        pair_names = list(report["pairs"])
        lines.append("| relation | " + " | ".join(pair_names) + " |")
        lines.append("|---|" + "---|" * len(pair_names))
        for rel in relations:
            lines.append(f"| {rel} | " + " | ".join(str(report["pairs"][p]["per_relation"].get(rel, 0)) for p in pair_names) + " |")
    return "\n".join(lines) + "\n"


def gate1_outcome(summaries: dict[str, dict], min_pairs: int = 2, min_test: int = 200) -> dict:
    """Pre-registered Gate 1 over directed pairs: pass if at least `min_pairs` pairs pass their per-pair criteria.

    `summaries` maps a pair name to its step-04 summary.json. Also reports the same count with pairs under
    `min_test` shared test facts excluded (the pre-registration leaves such pairs out of medians; Gate 1 is a
    count, so this is a sensitivity check, not a different gate).
    """
    def count(names: list[str]) -> dict:
        passing = [n for n in names if summaries[n]["gate1"]["pass"]]
        return {"n_pairs": len(names), "n_pass": len(passing), "passing": passing, "pass": len(passing) >= min_pairs}

    names = list(summaries)
    small = [n for n in names if summaries[n]["shared_facts"]["test"] < min_test]
    all_pairs = count(names)
    excl = {**count([n for n in names if n not in small]), "excluded": small}
    return {"min_pairs": min_pairs, "min_test": min_test, "all_pairs": all_pairs, "excluding_small": excl,
            "changes_when_small_excluded": all_pairs["pass"] != excl["pass"]}


# -------------------------------------------------------------------------------------------------
# Registration 2: per-pair replication criteria, Gate 1b, included pairs
# -------------------------------------------------------------------------------------------------


def replication_criteria(transfer: float, best_control: float, self_swap: float) -> dict:
    """Registration 2 per-pair criteria (no depth window): test transfer at the validation-selected pair is above
    zero, at least 10x the best control and at least 0.5x the self-swap reference (all inclusive)."""
    crit = {
        "transfer_gt_0": bool(transfer > 0),
        "transfer_ge_10x_best_control": bool(transfer >= 10 * best_control),
        "transfer_ge_half_self_swap": bool(transfer >= 0.5 * self_swap),
    }
    crit["pass"] = all(crit.values())
    return crit


def _criteria_from_summary(summary: dict) -> dict:
    return replication_criteria(float(summary["selected"]["test"]["mean"]), float(summary["best_control_acc"]),
                                float(summary["self_swap_reference_test"]))


def gate1b_outcome(summaries: dict[str, dict], min_pairs: int = 6, expected_pairs: int = 12) -> dict:
    """Gate 1b (Registration 2): at least `min_pairs` of the 12 directed pairs meet the per-pair criteria.

    `summaries` maps pair name -> step-04 summary.json. Refuses to evaluate on an incomplete sweep, because
    Gate 1b is evaluated once, on the first complete Milestone 2 sweep.
    """
    if len(summaries) != expected_pairs:
        raise ValueError(f"Gate 1b needs all {expected_pairs} directed pairs, got {len(summaries)}")
    per_pair = {name: _criteria_from_summary(s) for name, s in summaries.items()}
    passing = [n for n, c in per_pair.items() if c["pass"]]
    return {"min_pairs": min_pairs, "n_pairs": len(summaries), "n_pass": len(passing), "passing": passing,
            "per_pair": per_pair, "pass": len(passing) >= min_pairs}


def included_pairs(summaries: dict[str, dict], min_test: int = 200) -> dict:
    """Registration 2: P1–P5 use the pairs that meet the per-pair criteria and have at least 200 test facts.
    Returns included names (input order) and, for each excluded pair, the reasons."""
    included, excluded = [], {}
    for name, s in summaries.items():
        reasons = []
        if not _criteria_from_summary(s)["pass"]:
            reasons.append("criteria")
        if int(s["shared_facts"]["test"]) < min_test:
            reasons.append(f"test<{min_test}")
        if reasons:
            excluded[name] = reasons
        else:
            included.append(name)
    return {"included": included, "excluded": excluded, "min_test": min_test}


# -------------------------------------------------------------------------------------------------
# Milestone 2 run helpers
# -------------------------------------------------------------------------------------------------


def milestone2_pair_names(models_yaml: str | None = None) -> list[str]:
    """The 12 directed pairs among the Milestone 2 models, as "<donor>__to__<recipient>" (configs/models.yaml order)."""
    import os

    import yaml

    path = models_yaml or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "configs", "models.yaml")
    with open(path, encoding="utf-8") as f:
        shorts = [m["short"] for m in yaml.safe_load(f)["milestone_2"]]
    return [f"{d}__to__{r}" for d in shorts for r in shorts if d != r]


def pipeline_stop_reasons(controls: dict, self_swap: dict, max_random: float = 0.03, min_self_swap: float = 0.10) -> list[str]:
    """Signs of a broken pipeline in one step-04 run (the human's stop rules for the Milestone 2 sweep, 2026-12-03):
    the random-rotation control reaches 3% (highest of its seeds, test), or the self-swap reference is under 10% at
    every recipient layer of the grid (validation). Returns the reasons; an empty list means carry on."""
    reasons = []
    worst = float(controls["random_rotation"]["max_acc"])
    if worst >= max_random:
        reasons.append(f"random-rotation control reaches {worst:.1%} (limit {max_random:.0%})")
    by_layer = self_swap["val_by_layer_B"]
    if not by_layer:
        raise ValueError("self_swap has no per-layer values")
    best = max(float(v) for v in by_layer.values())
    if best < min_self_swap:
        reasons.append(f"self-swap is under {min_self_swap:.0%} at every recipient layer (best {best:.1%})")
    return reasons
