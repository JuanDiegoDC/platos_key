#!/usr/bin/env python
"""Step 1: build prompts and subject spans for the LRE relations (primary and exploratory) and the kept
CounterFact relations, and assign subject-level splits over both sources (DEVIATIONS.md 2026-12-01).

Writes results/<out>/facts.parquet (one row per fact, with split, source and primary flag), relations.json
(per-relation report including effective answers and candidate answers) and summary.json. CPU only; seconds.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.data import (  # noqa: E402
    assign_splits, build_counterfact_facts, build_facts, effective_answers, load_counterfact, subject_key,
)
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
    min_eff = float(rel_cfg["min_effective_answers"])
    lre_p, report = build_facts(cfg["relations_dir"], rel_cfg["primary"], template_index=template_index, primary=True)
    lre_x, report_x = build_facts(cfg["relations_dir"], list(rel_cfg["exploratory"]), template_index=template_index, primary=False)
    report.update(report_x)
    # The configured classes must agree with the rule; a mismatch means the config or the data changed.
    for name in rel_cfg["primary"]:
        if report[name]["n_effective_answers"] < min_eff:
            raise RuntimeError(f"{name}: {report[name]['n_effective_answers']:.2f} effective answers < {min_eff}")
    for name in rel_cfg["exploratory"]:
        if report[name]["n_effective_answers"] >= min_eff:
            raise RuntimeError(f"{name} is listed as exploratory but has {report[name]['n_effective_answers']:.2f} effective answers")

    cf_cfg = rel_cfg["counterfact"]
    records = load_counterfact(cf_cfg["path"], expected_sha256=cf_cfg["sha256"])
    by_pid: dict[str, list[str]] = {}
    for r in records:
        by_pid.setdefault(r["requested_rewrite"]["relation_id"], []).append(r["requested_rewrite"]["target_true"]["str"].strip())
    cf_effective = {pid: effective_answers(objs) for pid, objs in by_pid.items()}
    for pid, eff in cf_effective.items():
        kept, unstable = pid in cf_cfg["relations"], pid in cf_cfg["dropped_unstable"]
        if kept and eff < min_eff:
            raise RuntimeError(f"CounterFact {pid}: {eff:.2f} effective answers < {min_eff}")
        if eff >= min_eff and not (kept or unstable):
            raise RuntimeError(f"CounterFact {pid} passes the rule ({eff:.2f}) but is neither kept nor dropped with a reason")
    cf_facts, cf_report = build_counterfact_facts(records, cf_cfg["relations"], existing_facts=lre_p + lre_x)
    report.update(cf_report)
    facts = lre_p + lre_x + cf_facts
    if len({f.fact_id for f in facts}) != len(facts):
        raise RuntimeError("fact_ids are not unique across sources")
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
            "source": [f.source for f in facts],
            "primary": [f.primary for f in facts],
        }
    )
    df.to_parquet(run.path("facts.parquet"), index=False)
    run.write_json("relations.json", report)
    run.write_json("split_assignment.json", assignment)

    split_counts = Counter(df["split"])
    relation_names = list(dict.fromkeys(df["relation"]))
    per_relation = {
        r: {"source": "counterfact" if r in cf_report else "lre", "relation_id": report[r].get("relation_id"),
            "primary": bool(report[r]["primary"]), "n_effective_answers": round(report[r]["n_effective_answers"], 2),
            "n_facts": int((df.relation == r).sum()),
            **{s: int(((df.relation == r) & (df.split == s)).sum()) for s in ("train", "val", "test")}}
        for r in relation_names
    }
    with open(cf_cfg["path"], "rb") as f:
        cf_sha = hashlib.sha256(f.read()).hexdigest()
    summary = {
        "n_facts": len(df),
        "n_facts_primary": int(df["primary"].sum()),
        "n_facts_exploratory": int((~df["primary"]).sum()),
        "per_source": {k: int(v) for k, v in df.groupby("source").size().items()},
        "n_subjects": len(assignment),
        "n_relations": len(relation_names),
        "split_counts": dict(split_counts),
        "n_duplicate_subjects_dropped": sum(r["n_duplicate_subjects_dropped"] for r in report.values()),
        "n_counterfact_duplicates_of_lre_dropped": sum(r["n_duplicates_of_lre_dropped"] for r in cf_report.values()),
        "counterfact_effective_answers_all_relations": {k: round(v, 2) for k, v in sorted(cf_effective.items(), key=lambda kv: -kv[1])},
        "per_relation": per_relation,
        "data_commit": head,
        "counterfact_url": cf_cfg["url"],
        "counterfact_sha256": cf_sha,
    }
    run.finish(summary)
    print(f"{len(df)} facts ({summary['n_facts_primary']} primary), {len(assignment)} subjects, splits {dict(split_counts)} -> {run.out_dir}")
    for r, c in per_relation.items():
        tag = "" if c["primary"] else "  [exploratory]"
        print(f"  {r:30s} eff {c['n_effective_answers']:7.2f} {c['n_facts']:5d}  train {c['train']:5d}  val {c['val']:4d}  test {c['test']:4d}{tag}")


if __name__ == "__main__":
    main()
