"""LRE and CounterFact relations: loading, prompt construction, subject character spans, the
effective-answers relation filter, and subject-level splits.

Facts are built once (scripts/01_build_facts.py). Splits are assigned once over the global set of
subjects, so a subject sits in the same split for every model pair and every probe; a pair's split is
the global assignment restricted to the facts both models recall.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np

SPLIT_NAMES = ("train", "val", "test")
DEFAULT_FRACTIONS = (0.6, 0.2, 0.2)


@dataclass(frozen=True)
class Sample:
    subject: str
    object: str


@dataclass(frozen=True)
class Relation:
    name: str
    file_stem: str  # e.g. "country_capital_city": the identifier used everywhere in this project
    prompt_templates: list[str]
    prompt_templates_zs: list[str]
    properties: dict
    samples: list[Sample]


@dataclass(frozen=True)
class Fact:
    fact_id: str  # "<relation file stem>::<subject>"
    relation: str  # relation file stem
    subject: str
    object: str
    prompt: str
    subj_start: int  # prompt[subj_start:subj_end] == subject
    subj_end: int
    source: str = "lre"  # "lre" or "counterfact"
    primary: bool = True  # False: relation fails the effective-answers rule; kept for exploratory reports only


# -------------------------------------------------------------------------------------------------
# Effective answers (relation filter, DEVIATIONS.md 2026-12-01) and chance hit rate
# -------------------------------------------------------------------------------------------------


def chance_hit_rate(objects: Sequence[str]) -> float:
    """Sum over answers o of p_o^2, with p_o the share of `objects` equal to o.

    This is the probability that a guess drawn from the answer distribution matches an answer drawn from it.
    """
    if len(objects) == 0:
        raise ValueError("chance_hit_rate of an empty answer list")
    n = len(objects)
    return float(sum((c / n) ** 2 for c in Counter(objects).values()))


def effective_answers(objects: Sequence[str]) -> float:
    """1 / sum_o p_o^2: equals the number of distinct answers when they are evenly spread, less under skew."""
    return 1.0 / chance_hit_rate(objects)


def load_relation(path: str) -> Relation:
    """Load one LRE relation JSON. Subjects and objects are whitespace-stripped."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    for key in ("name", "prompt_templates", "prompt_templates_zs", "properties", "samples"):
        if key not in raw:
            raise ValueError(f"{path}: missing key {key!r}")
    samples = [Sample(subject=s["subject"].strip(), object=s["object"].strip()) for s in raw["samples"]]
    return Relation(
        name=raw["name"],
        file_stem=os.path.splitext(os.path.basename(path))[0],
        prompt_templates=list(raw["prompt_templates"]),
        prompt_templates_zs=list(raw["prompt_templates_zs"]),
        properties=dict(raw["properties"]),
        samples=samples,
    )


def build_prompt(template: str, subject: str) -> tuple[str, int, int]:
    """Fill the single '{}' placeholder and return (prompt, subj_start, subj_end)."""
    if template.count("{}") != 1:
        raise ValueError(f"template must contain exactly one '{{}}': {template!r}")
    start = template.index("{}")
    prompt = template.replace("{}", subject, 1)
    end = start + len(subject)
    assert prompt[start:end] == subject
    return prompt, start, end


def build_facts(
    relations_dir: str, relation_names: list[str], template_index: int = 0, primary: bool = True
) -> tuple[list[Fact], dict[str, dict]]:
    """Build one LRE Fact per (relation, subject) with the chosen template.

    Duplicate (relation, subject) pairs keep the first sample; the count of dropped duplicates is in the
    report. `primary` is stored on every fact (False for exploratory relations). Returns (facts, report) where
    report[relation] holds the template, counts, effective answers (on all samples) and candidate answers.
    """
    facts: list[Fact] = []
    report: dict[str, dict] = {}
    for name in relation_names:
        path = os.path.join(relations_dir, f"{name}.json")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"relation file not found: {path}")
        rel = load_relation(path)
        template = rel.prompt_templates[template_index]
        seen: set[str] = set()
        n_dup = 0
        rel_facts: list[Fact] = []
        for s in rel.samples:
            if not s.subject or not s.object:
                raise ValueError(f"{name}: empty subject or object in sample {s}")
            if s.subject in seen:
                n_dup += 1
                continue
            seen.add(s.subject)
            prompt, start, end = build_prompt(template, s.subject)
            rel_facts.append(
                Fact(
                    fact_id=f"{name}::{s.subject}",
                    relation=name,
                    subject=s.subject,
                    object=s.object,
                    prompt=prompt,
                    subj_start=start,
                    subj_end=end,
                    source="lre",
                    primary=primary,
                )
            )
        answers = sorted({f.object for f in rel_facts})
        report[name] = {
            "display_name": rel.name,
            "template": template,
            "n_samples": len(rel.samples),
            "n_facts": len(rel_facts),
            "n_duplicate_subjects_dropped": n_dup,
            "n_distinct_answers": len(answers),
            # on every sample of the relation file, before de-duplication and recall filtering
            "n_effective_answers": effective_answers([s.object for s in rel.samples]),
            "primary": primary,
            "candidate_answers": answers,
        }
        facts.extend(rel_facts)
    return facts, report


# -------------------------------------------------------------------------------------------------
# CounterFact (Meng et al., 2022), DEVIATIONS.md 2026-12-01
# -------------------------------------------------------------------------------------------------


def load_counterfact(path: str, expected_sha256: str | None = None) -> list[dict]:
    """Load counterfact.json (the ROME release). Checks the file's sha256 when given, and that every record
    has the fields we use: case_id and requested_rewrite.{prompt, relation_id, subject, target_true.str}."""
    with open(path, "rb") as f:
        data = f.read()
    if expected_sha256 is not None:
        got = hashlib.sha256(data).hexdigest()
        if got != expected_sha256:
            raise ValueError(f"{path}: sha256 {got} does not match the recorded {expected_sha256}")
    records = json.loads(data.decode("utf-8"))
    for r in records:
        rw = r.get("requested_rewrite")
        if "case_id" not in r or not isinstance(rw, dict):
            raise ValueError(f"{path}: record missing case_id or requested_rewrite: {str(r)[:200]}")
        for key in ("prompt", "relation_id", "subject", "target_true"):
            if key not in rw:
                raise ValueError(f"{path}: case {r['case_id']} missing requested_rewrite.{key}")
        if "str" not in rw["target_true"]:
            raise ValueError(f"{path}: case {r['case_id']} missing target_true.str")
    return records


def build_counterfact_facts(
    records: list[dict], relations: dict[str, str], existing_facts: list[Fact]
) -> tuple[list[Fact], dict[str, dict]]:
    """Build CounterFact facts for the kept relations.

    relations maps a Wikidata property id (e.g. "P36") to this project's relation name (e.g. "cf_capital").
    For each record, requested_rewrite.prompt is the template and target_true.str the answer. Rules:
    - within a relation, a repeated subject keeps its first record by case_id (the LRE rule);
    - a fact whose (subject, answer), casefolded and stripped, equals any fact in `existing_facts` (the LRE
      facts) is dropped as a duplicate.
    Effective answers in the report are computed on all records of the relation, before any dropping.
    """
    existing = {(subject_key(f.subject), f.object.strip().casefold()) for f in existing_facts}
    by_pid: dict[str, list[dict]] = {pid: [] for pid in relations}
    for r in records:
        pid = r["requested_rewrite"]["relation_id"]
        if pid in by_pid:
            by_pid[pid].append(r)
    facts: list[Fact] = []
    report: dict[str, dict] = {}
    for pid, name in relations.items():
        recs = sorted(by_pid[pid], key=lambda r: r["case_id"])
        if not recs:
            raise ValueError(f"CounterFact has no records for relation {pid}")
        answers_by_subject: dict[str, set[str]] = {}
        seen: set[str] = set()
        n_dup = n_lre = 0
        rel_facts: list[Fact] = []
        for r in recs:
            rw = r["requested_rewrite"]
            subject, obj = rw["subject"].strip(), rw["target_true"]["str"].strip()
            if not subject or not obj:
                raise ValueError(f"CounterFact case {r['case_id']}: empty subject or answer")
            answers_by_subject.setdefault(subject, set()).add(obj)
            if subject in seen:
                n_dup += 1
                continue
            seen.add(subject)
            if (subject_key(subject), obj.casefold()) in existing:
                n_lre += 1
                continue
            prompt, start, end = build_prompt(rw["prompt"], subject)
            rel_facts.append(
                Fact(
                    fact_id=f"{name}::{subject}",
                    relation=name,
                    subject=subject,
                    object=obj,
                    prompt=prompt,
                    subj_start=start,
                    subj_end=end,
                    source="counterfact",
                    primary=True,
                )
            )
        all_answers = [r["requested_rewrite"]["target_true"]["str"].strip() for r in recs]
        report[name] = {
            "relation_id": pid,
            "templates": sorted({r["requested_rewrite"]["prompt"] for r in recs}),
            "n_records": len(recs),
            "n_duplicate_subjects_dropped": n_dup,
            "n_conflicting_subjects": sum(len(v) > 1 for v in answers_by_subject.values()),
            "n_duplicates_of_lre_dropped": n_lre,
            "n_facts": len(rel_facts),
            "n_distinct_answers": len(set(all_answers)),
            "n_effective_answers": effective_answers(all_answers),
            "primary": True,
            "candidate_answers": sorted({f.object for f in rel_facts}),
        }
        facts.extend(rel_facts)
    return facts, report


# -------------------------------------------------------------------------------------------------
# Splits
# -------------------------------------------------------------------------------------------------


def subject_key(subject: str) -> str:
    """Normalization used to decide that two facts share a subject (so they share a split)."""
    return subject.strip().casefold()


def assign_splits(
    facts: list[Fact], seed: int, fractions: tuple[float, float, float] = DEFAULT_FRACTIONS
) -> dict[str, str]:
    """Map each subject key to 'train', 'val' or 'test'. Deterministic in seed; independent of fact order."""
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1, got {fractions}")
    subjects = sorted({subject_key(f.subject) for f in facts})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(subjects))
    n = len(subjects)
    n_train = int(round(fractions[0] * n))
    n_val = int(round(fractions[1] * n))
    assignment: dict[str, str] = {}
    for rank, idx in enumerate(perm):
        split = "train" if rank < n_train else ("val" if rank < n_train + n_val else "test")
        assignment[subjects[idx]] = split
    return assignment


def split_facts(facts: list[Fact], assignment: dict[str, str]) -> dict[str, list[Fact]]:
    """Group facts by their subject's split. Raises KeyError for a subject without an assignment."""
    out: dict[str, list[Fact]] = {name: [] for name in SPLIT_NAMES}
    for f in facts:
        k = subject_key(f.subject)
        if k not in assignment:
            raise KeyError(f"subject {f.subject!r} has no split assignment")
        out[assignment[k]].append(f)
    return out


def cap_train(facts: list[Fact], cap: int, seed: int) -> list[Fact]:
    """Keep at most `cap` training facts, chosen by a seeded permutation (order preserved)."""
    if len(facts) <= cap:
        return list(facts)
    rng = np.random.default_rng(seed)
    keep = set(rng.permutation(len(facts))[:cap].tolist())
    return [f for i, f in enumerate(facts) if i in keep]
