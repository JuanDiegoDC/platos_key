"""LRE relations: loading, prompt construction, subject character spans, and subject-level splits.

Facts are built once (scripts/01_build_facts.py). Splits are assigned once over the global set of
subjects, so a subject sits in the same split for every model pair and every probe; a pair's split is
the global assignment restricted to the facts both models recall.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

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
    relations_dir: str, relation_names: list[str], template_index: int = 0
) -> tuple[list[Fact], dict[str, dict]]:
    """Build one Fact per (relation, subject) with the chosen template.

    Duplicate (relation, subject) pairs keep the first sample; the count of dropped duplicates is in the
    report. Returns (facts, report) where report[relation] holds the template, counts and candidate answers.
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
            "candidate_answers": answers,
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
