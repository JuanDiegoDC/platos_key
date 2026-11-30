"""Subject-level splits: disjoint, deterministic, and roughly 60/20/20."""
from __future__ import annotations

from collections import Counter

import pytest

from pkt.data import Fact, assign_splits, cap_train, split_facts, subject_key


def _facts(n_subjects: int, relations=("r1", "r2", "r3")) -> list[Fact]:
    facts = []
    for i in range(n_subjects):
        subj = f"Subject {i}"
        for r in relations:
            facts.append(
                Fact(
                    fact_id=f"{r}::{subj}",
                    relation=r,
                    subject=subj,
                    object=f"obj{i % 7}",
                    prompt=f"The {r} of {subj} is",
                    subj_start=len(f"The {r} of "),
                    subj_end=len(f"The {r} of ") + len(subj),
                )
            )
    return facts


def test_no_subject_in_two_splits():
    facts = _facts(500)
    assignment = assign_splits(facts, seed=0)
    splits = split_facts(facts, assignment)
    seen: dict[str, str] = {}
    for name, fs in splits.items():
        for f in fs:
            k = subject_key(f.subject)
            assert seen.setdefault(k, name) == name, f"subject {f.subject!r} in {seen[k]} and {name}"
    assert sum(len(v) for v in splits.values()) == len(facts)


def test_same_subject_across_relations_lands_in_one_split():
    facts = _facts(50)
    splits = split_facts(facts, assign_splits(facts, seed=1))
    for fs in splits.values():
        by_subject = Counter(subject_key(f.subject) for f in fs)
        # each subject has 3 relations; all three must sit together
        assert all(c == 3 for c in by_subject.values())


def test_case_and_whitespace_variants_count_as_one_subject():
    assert subject_key(" France") == subject_key("france")


def test_proportions_about_60_20_20():
    facts = _facts(1000, relations=("r1",))
    splits = split_facts(facts, assign_splits(facts, seed=0))
    n = len(facts)
    assert abs(len(splits["train"]) / n - 0.60) < 0.02
    assert abs(len(splits["val"]) / n - 0.20) < 0.02
    assert abs(len(splits["test"]) / n - 0.20) < 0.02


def test_deterministic_in_seed_and_order_independent():
    facts = _facts(300)
    a = assign_splits(facts, seed=0)
    b = assign_splits(list(reversed(facts)), seed=0)
    c = assign_splits(facts, seed=1)
    assert a == b
    assert a != c


def test_restricting_to_a_subset_keeps_assignment():
    """A pair's split is the global assignment restricted to facts both models recall."""
    facts = _facts(200)
    assignment = assign_splits(facts, seed=0)
    subset = facts[::3]
    splits = split_facts(subset, assignment)
    for name, fs in splits.items():
        assert all(assignment[subject_key(f.subject)] == name for f in fs)


def test_unassigned_subject_raises():
    facts = _facts(10)
    assignment = assign_splits(facts[:-3], seed=0)
    with pytest.raises(KeyError):
        split_facts(facts, assignment)


def test_cap_train_is_deterministic_and_bounded():
    facts = _facts(3000, relations=("r1",))
    capped = cap_train(facts, cap=1000, seed=0)
    assert len(capped) == 1000
    assert capped == cap_train(facts, cap=1000, seed=0)
    assert set(capped) <= set(facts)
    assert cap_train(facts[:10], cap=1000, seed=0) == facts[:10]
