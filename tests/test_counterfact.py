"""CounterFact loading, the effective-answers relation filter, LRE de-duplication, and splits across sources.

Synthetic cases run everywhere; cases on the real files skip until scripts/00_download_data.sh has run.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter

import pytest
import yaml

from pkt.data import (
    Fact,
    assign_splits,
    build_counterfact_facts,
    build_facts,
    chance_hit_rate,
    effective_answers,
    load_counterfact,
    split_facts,
    subject_key,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REL_DIR = os.path.join(ROOT, "data", "relations_repo", "data", "factual")
CF_PATH = os.path.join(ROOT, "data", "counterfact", "counterfact.json")
needs_lre = pytest.mark.skipif(not os.path.isdir(REL_DIR), reason="run scripts/00_download_data.sh first")
needs_cf = pytest.mark.skipif(not os.path.isfile(CF_PATH), reason="run scripts/00_download_data.sh first")


def _rel_cfg() -> dict:
    with open(os.path.join(ROOT, "configs", "relations.yaml")) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------------------------
# Effective answers and chance hit rate
# ---------------------------------------------------------------------------------------------


def test_effective_answers_equals_distinct_count_when_uniform():
    objs = [f"a{i}" for i in range(20)] * 3
    assert effective_answers(objs) == pytest.approx(20.0)


def test_effective_answers_detects_skew():
    # 30 distinct answers, but one holds 64%: effective count far below 20
    objs = ["French"] * 64 + [f"lang{i}" for i in range(29) for _ in range(1)] + ["lang0"] * 7
    assert len(set(objs)) == 30
    assert effective_answers(objs) < 5


def test_effective_answers_single_answer_is_one_and_empty_raises():
    assert effective_answers(["x", "x", "x"]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        effective_answers([])


def test_chance_hit_rate_is_inverse_of_effective_answers():
    objs = ["a"] * 6 + ["b"] * 3 + ["c"]
    assert chance_hit_rate(objs) == pytest.approx(0.36 + 0.09 + 0.01)
    assert chance_hit_rate(objs) == pytest.approx(1.0 / effective_answers(objs))


# ---------------------------------------------------------------------------------------------
# CounterFact loading and fact building (synthetic)
# ---------------------------------------------------------------------------------------------


def _record(case_id: int, pid: str, subject: str, true: str, prompt: str = "The capital of {} is") -> dict:
    return {
        "case_id": case_id,
        "requested_rewrite": {
            "prompt": prompt,
            "relation_id": pid,
            "target_new": {"str": "Nowhere", "id": "Q0"},
            "target_true": {"str": true, "id": "Q1"},
            "subject": subject,
        },
    }


def _write(tmp_path, records) -> tuple[str, str]:
    path = tmp_path / "counterfact.json"
    data = json.dumps(records).encode("utf-8")
    path.write_bytes(data)
    return str(path), hashlib.sha256(data).hexdigest()


def test_load_counterfact_checks_sha256_and_fields(tmp_path):
    path, sha = _write(tmp_path, [_record(0, "P36", "France", "Paris")])
    recs = load_counterfact(path, expected_sha256=sha)
    assert recs[0]["requested_rewrite"]["subject"] == "France"
    with pytest.raises(ValueError, match="sha256"):
        load_counterfact(path, expected_sha256="0" * 64)
    bad, bad_sha = _write(tmp_path, [{"case_id": 0, "requested_rewrite": {"prompt": "{} is"}}])
    with pytest.raises(ValueError, match="missing"):
        load_counterfact(bad, expected_sha256=bad_sha)


def test_build_counterfact_facts_rules():
    records = [
        _record(3, "P36", "Germany", "Berlin"),
        _record(1, "P36", "France", "Paris"),
        _record(2, "P36", "France", "Lyon"),  # repeated subject: first by case_id (Paris) is kept
        _record(4, "P36", "Côte d'Ivoire", "Yamoussoukro", prompt="{}'s capital city is"),
        _record(5, "P36", "Spain", "Madrid"),  # duplicates an LRE fact (casefolded) -> dropped
        _record(6, "P127", "YouTube", "Google", prompt="{} is owned by"),  # relation not kept -> absent
    ]
    lre = [Fact("lre_rel::spain", "lre_rel", "spain", "MADRID", "x spain", 2, 7)]
    facts, report = build_counterfact_facts(records, {"P36": "cf_capital"}, existing_facts=lre)
    by_subject = {f.subject: f for f in facts}
    assert set(by_subject) == {"France", "Germany", "Côte d'Ivoire"}
    assert by_subject["France"].object == "Paris"
    for f in facts:
        assert f.relation == "cf_capital"
        assert f.source == "counterfact"
        assert f.primary is True
        assert f.prompt[f.subj_start : f.subj_end] == f.subject
        assert f.fact_id == f"cf_capital::{f.subject}"
    assert by_subject["Côte d'Ivoire"].prompt == "Côte d'Ivoire's capital city is"
    r = report["cf_capital"]
    assert r["relation_id"] == "P36"
    assert r["n_records"] == 5  # all records of the relation, before any dropping
    assert r["n_duplicate_subjects_dropped"] == 1
    assert r["n_conflicting_subjects"] == 1  # France: Paris vs Lyon
    assert r["n_duplicates_of_lre_dropped"] == 1
    assert r["n_facts"] == 3
    # effective answers are computed on all records of the relation (Berlin, Paris, Lyon, Yamoussoukro, Madrid)
    assert r["n_effective_answers"] == pytest.approx(5.0)
    assert "P127" not in {v.get("relation_id") for v in report.values()}


def test_build_counterfact_facts_rejects_bad_placeholder():
    with pytest.raises(ValueError):
        build_counterfact_facts([_record(0, "P36", "France", "Paris", prompt="no placeholder")], {"P36": "cf_capital"}, [])


# ---------------------------------------------------------------------------------------------
# Real files
# ---------------------------------------------------------------------------------------------


@needs_cf
def test_real_counterfact_sha_and_kept_relations_pass_the_filter():
    cfg = _rel_cfg()
    cf = cfg["counterfact"]
    recs = load_counterfact(CF_PATH, expected_sha256=cf["sha256"])
    assert len(recs) == 21919
    by_pid: dict[str, list[str]] = {}
    for r in recs:
        rw = r["requested_rewrite"]
        by_pid.setdefault(rw["relation_id"], []).append(rw["target_true"]["str"].strip())
    for pid in cf["relations"]:
        assert effective_answers(by_pid[pid]) >= cfg["min_effective_answers"], pid
    # every relation that passes the effective-answer rule is either kept or dropped with a stated reason
    for pid, objs in by_pid.items():
        if effective_answers(objs) >= cfg["min_effective_answers"]:
            assert pid in cf["relations"] or pid in cf["dropped_unstable"], pid
    assert not set(cf["relations"]) & set(cf["dropped_unstable"])


@needs_lre
def test_real_lre_relation_classes_match_the_rule():
    cfg = _rel_cfg()
    facts_p, rep_p = build_facts(REL_DIR, cfg["primary"], template_index=0)
    facts_x, rep_x = build_facts(REL_DIR, list(cfg["exploratory"]), template_index=0, primary=False)
    for name in cfg["primary"]:
        assert rep_p[name]["n_effective_answers"] >= cfg["min_effective_answers"], name
    for name in cfg["exploratory"]:
        assert rep_x[name]["n_effective_answers"] < cfg["min_effective_answers"], name
    assert all(f.primary for f in facts_p) and not any(f.primary for f in facts_x)
    assert all(f.source == "lre" for f in facts_p + facts_x)
    # the numbers quoted in DEVIATIONS.md
    assert rep_x["person_native_language"]["n_effective_answers"] == pytest.approx(2.30, abs=0.005)


@needs_lre
@needs_cf
def test_real_combined_facts_dedup_and_no_subject_in_two_splits():
    cfg = _rel_cfg()
    lre_p, _ = build_facts(REL_DIR, cfg["primary"], template_index=0)
    lre_x, _ = build_facts(REL_DIR, list(cfg["exploratory"]), template_index=0, primary=False)
    lre = lre_p + lre_x
    cf_facts, report = build_counterfact_facts(load_counterfact(CF_PATH), cfg["counterfact"]["relations"], lre)
    # no CounterFact fact duplicates an LRE fact
    lre_so = {(subject_key(f.subject), f.object.strip().casefold()) for f in lre}
    assert not any((subject_key(f.subject), f.object.strip().casefold()) in lre_so for f in cf_facts)
    # LRE company_hq and landmark_in_country were built from P159 and P17, so most of those are dropped
    assert report[cfg["counterfact"]["relations"]["P159"]]["n_duplicates_of_lre_dropped"] > 600
    assert report[cfg["counterfact"]["relations"]["P17"]]["n_duplicates_of_lre_dropped"] > 800
    facts = lre + cf_facts
    assert len({f.fact_id for f in facts}) == len(facts)
    for f in facts:
        assert f.prompt[f.subj_start : f.subj_end] == f.subject
    assignment = assign_splits(facts, seed=0)
    splits = split_facts(facts, assignment)
    seen: dict[str, str] = {}
    for name, fs in splits.items():
        for f in fs:
            k = subject_key(f.subject)
            assert seen.setdefault(k, name) == name, f"{f.subject!r} in {seen[k]} and {name}"
    # subjects shared across sources (e.g. a country in LRE and CounterFact) land in one split
    shared = {subject_key(f.subject) for f in lre} & {subject_key(f.subject) for f in cf_facts}
    assert shared, "expected some subjects in both sources"
    counts = Counter(assignment.values())
    n = sum(counts.values())
    assert abs(counts["train"] / n - 0.6) < 0.01 and abs(counts["test"] / n - 0.2) < 0.01
