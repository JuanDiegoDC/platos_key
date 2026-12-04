"""Shared plumbing for the analysis scripts (06–11): the same splits, pairings and maps as step 04."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from pkt.data import cap_train
from pkt.evaluate import PairData, load_pair, make_pairing
from pkt.maps import LinearMap, SpanFactor, fit_procrustes, fit_procrustes_factored


def pair_splits(pair: PairData, train_cap: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """train (capped exactly as in step 04), val, test facts of a pair."""
    train_all = pair.facts("train")
    train = train_all.iloc[cap_train(list(range(len(train_all))), cap=train_cap, seed=seed)].reset_index(drop=True)
    return train, pair.facts("val"), pair.facts("test")


def pairings(val: pd.DataFrame, test: pd.DataFrame, seed: int):
    return make_pairing(val, seed=seed), make_pairing(test, seed=seed)


def model_keys(cache_root: str, model: str, facts_path: str) -> PairData:
    """Keys of one model on all the primary facts it recalls: a PairData of the model with itself (side "A")."""
    return load_pair(cache_root, model, model, facts_path)


def load_sweep(sweep_dir: str) -> dict:
    """Step-04 outputs of one pair: summary, selected cell, validation grid and per-fact validation outcomes."""
    def rj(name):
        with open(os.path.join(sweep_dir, name), encoding="utf-8") as f:
            return json.load(f)

    out = {"summary": rj("summary.json"), "selected": rj("selected.json"), "controls": rj("controls.json"),
           "self_swap": rj("self_swap.json"), "grid": pd.read_parquet(os.path.join(sweep_dir, "val_grid.parquet"))}
    p = os.path.join(sweep_dir, "val_outcomes.parquet")
    out["val_outcomes"] = pd.read_parquet(p) if os.path.exists(p) else None
    out["test_outcomes"] = pd.read_parquet(os.path.join(sweep_dir, "test_outcomes.parquet"))
    return out


def fit_map(K_A: np.ndarray, K_B: np.ndarray, method: str, device: str | None,
            completion_seed: int | None = None) -> LinearMap:
    """The step-04 map for one cell (same method, device and completion seed as the sweep that selected it)."""
    if method == "span":
        return fit_procrustes_factored(SpanFactor(K_A, device), SpanFactor(K_B, device), completion_seed)
    return fit_procrustes(K_A, K_B, method="reference")


def sweep_completion(sweep: dict, device: str) -> int | None:
    """Completion seed of a step-04 run (None for runs made before DEVIATIONS.md 2026-12-03). Refuses a device
    other than the sweep's: the completion is reproducible on the same device only."""
    summary = sweep["summary"]
    seed = summary.get("completion_seed")
    if seed is not None and str(device) != summary["device"]:
        raise ValueError(f"the sweep fitted its maps on {summary['device']!r}; rerun this step with --device "
                         f"{summary['device']} (asked for {device!r}) so the completion is the same")
    return seed


def transfer_surface(grid: pd.DataFrame) -> pd.DataFrame:
    """Validation transfer surface (layer_A, layer_B, value) from val_grid.parquet."""
    return grid[["layer_A", "layer_B", "acc"]].rename(columns={"acc": "value"}).sort_values(["layer_A", "layer_B"]).reset_index(drop=True)


def peak_distance(p: dict, q: dict) -> float:
    """Euclidean distance between two peak centroids, in depth units (NaN if either is undefined)."""
    return float(np.hypot(p["depth_A"] - q["depth_A"], p["depth_B"] - q["depth_B"]))


class ModelProbeData:
    """One model's answer-probe data: its keys on all the primary facts it recalls (train capped as in step 04),
    the first answer token of every fact, per-relation candidate sets, and the unembedding rows of those tokens.

    Token ids are remapped to rows of the saved unembedding array (step 03b), so U[local_id] is the vector."""

    def __init__(self, cache_root: str, model: str, facts_path: str, unembed_cache: str, unembed_run: str,
                 train_cap: int, seed: int):
        from pkt.probes import candidate_sets

        self.model = model
        self.keys = model_keys(cache_root, model, facts_path)
        z = np.load(os.path.join(unembed_cache, f"{model}.npz"))
        self.token_ids, self.U = z["token_ids"], z["vectors"].astype(np.float64)
        answers = pd.read_parquet(os.path.join(unembed_run, model, "answers.parquet"))
        answers["local"] = np.searchsorted(self.token_ids, answers["first_token_id"].to_numpy())
        if not (self.token_ids[answers["local"].to_numpy()] == answers["first_token_id"].to_numpy()).all():
            raise ValueError(f"{model}: answer tokens missing from the saved unembedding rows")
        self.local_of = dict(zip(answers["fact_id"], answers["local"]))
        self.candidates = candidate_sets(answers["relation"].tolist(), answers["local"].tolist())
        self.train, self.val, _ = pair_splits(self.keys, train_cap, seed)

    def answer_ids(self, facts: pd.DataFrame) -> np.ndarray:
        return np.array([self.local_of[f] for f in facts["fact_id"]], dtype=np.int64)

    def candidate_list(self, facts: pd.DataFrame) -> list[np.ndarray]:
        return [self.candidates[r] for r in facts["relation"]]

    def fit(self, layer: int):
        """Probe at `layer` fitted on this model's training facts, α chosen on its validation facts.
        Returns (probe, α table, validation top-1 accuracy of the chosen probe)."""
        from pkt.probes import fit_probe_select_alpha

        Xtr = self.keys.keys("A", self.train, layer)
        Ytr = self.U[self.answer_ids(self.train)]
        Xva = self.keys.keys("A", self.val, layer)
        probe, table = fit_probe_select_alpha(Xtr, Ytr, Xva, self.answer_ids(self.val), self.candidate_list(self.val), self.U)
        return probe, table.assign(layer=layer), float(table["val_acc"].max())

    def top1(self, probe, X: np.ndarray, facts: pd.DataFrame) -> np.ndarray:
        from pkt.probes import probe_top1

        return probe_top1(probe.predict(X), self.answer_ids(facts), self.candidate_list(facts), self.U)
