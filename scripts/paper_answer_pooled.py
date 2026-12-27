"""Pool Block K's donor-only outcomes over the 12 Milestone 3 pairs (descriptive; exploratory, after Milestone 3).

Writes two tables to paper/data/ from saved runs only:

answer_pooled.csv
    One row per group of donor-only facts (``not_stored``, ``stored``), subset of pairs and measure.
    Subsets: ``all`` (12 pairs), ``llama_donor`` (the 3 pairs with Llama-3.1-8B as donor, the only ones that met
    the committed bar of 50 not-stored facts) and ``other_donors`` (the other 9).
    Measures: ``transfer``, ``self_swap``, each control (``random_0`` ... ``random_4``, ``shuffled``,
    ``recipient_mean``, ``no_swap``), ``best_control`` (the largest pooled control rate) and
    ``transfer_minus_self_swap`` (paired, in points).
    Columns: k (successes; empty for the difference), n (facts), pct, lo, hi. The 95% interval is a bootstrap that
    resamples (recipient, fact) clusters, 1,000 times with seed 0, because a fact one recipient misses appears once
    for every donor that recalls it. ``best_control`` has no interval.

answer_profile.csv
    The pooled row-slice profile of the Block K report (notes/m3x_report.md): per group (``shared``, ``stored``,
    ``not_stored``) and donor-depth bin of width 0.1, the mean over pairs of the pair's mean transfer (points) in
    the bin; a pair with no facts in a group is left out of that group. Also the number of pairs per bin.

Sources: results/m3x_answer/<pair>/cell_outcomes.parquet and paper/data/answer_slices.csv.

Usage:
    python scripts/paper_answer_pooled.py [--repo REPO_ROOT]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CONTROLS = [f"random_{i}" for i in range(5)] + ["shuffled", "recipient_mean", "no_swap"]
MEASURES = ["transfer", "self_swap"] + CONTROLS
SUBSETS = {"all": lambda d: d, "llama_donor": lambda d: d[d.donor == "llama-3.1-8b"],
           "other_donors": lambda d: d[d.donor != "llama-3.1-8b"]}
N_BOOT = 1000
SEED = 0


def load_outcomes(repo: Path) -> pd.DataFrame:
    """All per-fact outcomes at map A's selected cells, one row per (pair, donor-only fact)."""
    paths = sorted((repo / "results" / "m3x_answer").glob("*__to__*/cell_outcomes.parquet"))
    if len(paths) != 12:
        raise ValueError(f"expected 12 Milestone 3 pairs under results/m3x_answer, found {len(paths)}")
    frames = []
    for p in paths:
        pair = p.parent.name
        donor, recipient = pair.split("__to__")
        t = pd.read_parquet(p)
        missing = [f"success_{m}" for m in MEASURES if f"success_{m}" not in t.columns]
        if missing:
            raise ValueError(f"{p}: missing columns {missing}")
        t = t.assign(pair=pair, donor=donor, recipient=recipient)
        for m in MEASURES:
            t[f"success_{m}"] = t[f"success_{m}"].astype(float)
            if t[f"success_{m}"].isna().any():
                raise ValueError(f"{p}: missing outcomes in success_{m}")
        frames.append(t)
    out = pd.concat(frames, ignore_index=True)
    out["cluster"] = out.recipient + "|" + out.donor_fact_id
    return out


def pooled_rows(d: pd.DataFrame, group: str, subset: str) -> list[dict]:
    """Pooled rates with cluster-bootstrap intervals for one group and subset."""
    rows: list[dict] = []
    n = len(d)
    if n == 0:
        raise ValueError(f"no facts for group={group} subset={subset}")
    cl = d.groupby("cluster")
    sums = cl[[f"success_{m}" for m in MEASURES]].sum()
    counts = cl.size()
    diff_sum = (d.success_transfer - d.success_self_swap).groupby(d.cluster).sum().reindex(sums.index)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(sums), size=(N_BOOT, len(sums)))
    cnt = counts.to_numpy()[idx].sum(axis=1)
    for m in MEASURES:
        k = int(d[f"success_{m}"].sum())
        boot = 100 * sums[f"success_{m}"].to_numpy()[idx].sum(axis=1) / cnt
        rows.append(dict(group=group, subset=subset, measure=m, k=k, n=n, pct=100 * k / n,
                         lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5))))
    best = max((r for r in rows if r["measure"] in CONTROLS), key=lambda r: r["pct"])
    rows.append(dict(group=group, subset=subset, measure="best_control", k=best["k"], n=n, pct=best["pct"],
                     lo=np.nan, hi=np.nan))
    boot_d = 100 * diff_sum.to_numpy()[idx].sum(axis=1) / cnt
    rows.append(dict(group=group, subset=subset, measure="transfer_minus_self_swap", k=np.nan, n=n,
                     pct=100 * float((d.success_transfer - d.success_self_swap).mean()),
                     lo=float(np.percentile(boot_d, 2.5)), hi=float(np.percentile(boot_d, 97.5))))
    return rows


def profile(repo: Path) -> pd.DataFrame:
    """Pooled row-slice profile, as defined in the Block K report."""
    s = pd.read_csv(repo / "paper" / "data" / "answer_slices.csv")
    s = s[(s.n > 0) & s.transfer.notna()].copy()
    # Bins are right-closed, (k/10, (k+1)/10], exactly as scripts/m3x_blockk.py draws them for the report.
    s["bin"] = np.minimum(np.ceil(s.depth_A * 10 - 1e-9).astype(int) - 1, 9)
    per_pair = s.groupby(["facts", "pair", "bin"]).transfer.mean().reset_index()
    out = per_pair.groupby(["facts", "bin"]).agg(transfer=("transfer", "mean"), n_pairs=("pair", "nunique")).reset_index()
    out["bin_lo"] = out["bin"] / 10
    out["bin_hi"] = (out["bin"] + 1) / 10
    return out[["facts", "bin", "bin_lo", "bin_hi", "transfer", "n_pairs"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    a = ap.parse_args()
    outc = load_outcomes(a.repo)
    rows = []
    for group, stored in [("not_stored", False), ("stored", True)]:
        g = outc[outc.stored == stored]
        for subset, pick in SUBSETS.items():
            rows += pooled_rows(pick(g), group, subset)
    data = a.repo / "paper" / "data"
    pd.DataFrame(rows).to_csv(data / "answer_pooled.csv", index=False)
    profile(a.repo).to_csv(data / "answer_profile.csv", index=False)
    print(f"wrote {data / 'answer_pooled.csv'} and {data / 'answer_profile.csv'}")


if __name__ == "__main__":
    main()
