#!/usr/bin/env python
"""Step 1: build prompts and subject spans for the primary LRE relations, and assign subject-level splits.

Writes results/<out>/facts.parquet (one row per fact, with split), relations.json (per-relation report
including candidate answers) and summary.json. CPU only; takes seconds.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.data import assign_splits, build_facts, subject_key  # noqa: E402
from pkt.run import load_yaml, start_run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m1_facts.yaml")
    ap.add_argument("--force", action="store_true", help="overwrite an existing run directory")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    rel_cfg = load_yaml(cfg["relations_yaml"])
    template_index = int(cfg.get("template_index", rel_cfg.get("template_index", 0)))

    # The data must be at the pinned commit; otherwise the facts are not the registered ones.
    repo = os.path.dirname(os.path.dirname(cfg["relations_dir"]))
    head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    if head != rel_cfg["source_commit"]:
        raise RuntimeError(f"LRE data at {head}, expected {rel_cfg['source_commit']}; run scripts/00_download_data.sh")

    run = start_run(cfg["out"], {**cfg, "relations": rel_cfg, "template_index": template_index}, seed=int(cfg["seed"]), force=args.force)
    facts, report = build_facts(cfg["relations_dir"], rel_cfg["primary"], template_index=template_index)
    assignment = assign_splits(facts, seed=int(cfg["seed"]))

    df = pd.DataFrame(
        {
            "fact_id": [f.fact_id for f in facts],
            "relation": [f.relation for f in facts],
            "subject": [f.subject for f in facts],
            "object": [f.object for f in facts],
            "prompt": [f.prompt for f in facts],
            "subj_start": [f.subj_start for f in facts],
            "subj_end": [f.subj_end for f in facts],
            "split": [assignment[subject_key(f.subject)] for f in facts],
        }
    )
    df.to_parquet(run.path("facts.parquet"), index=False)
    run.write_json("relations.json", report)
    run.write_json("split_assignment.json", assignment)

    split_counts = Counter(df["split"])
    per_relation = {
        r: {"n_facts": int((df.relation == r).sum()), **{s: int(((df.relation == r) & (df.split == s)).sum()) for s in ("train", "val", "test")}}
        for r in rel_cfg["primary"]
    }
    summary = {
        "n_facts": len(df),
        "n_subjects": len(assignment),
        "n_relations": len(rel_cfg["primary"]),
        "split_counts": dict(split_counts),
        "n_duplicate_subjects_dropped": sum(r["n_duplicate_subjects_dropped"] for r in report.values()),
        "per_relation": per_relation,
        "data_commit": head,
    }
    run.finish(summary)
    print(f"{len(df)} facts, {len(assignment)} subjects, splits {dict(split_counts)} -> {run.out_dir}")
    for r, c in per_relation.items():
        print(f"  {r:28s} {c['n_facts']:5d}  train {c['train']:5d}  val {c['val']:4d}  test {c['test']:4d}")


if __name__ == "__main__":
    main()
