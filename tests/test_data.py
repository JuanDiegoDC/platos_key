"""Prompt construction, relation loading from the real LRE files, and the recall criterion."""
from __future__ import annotations

import os

import pytest
import yaml

from pkt.data import build_facts, build_prompt, load_relation
from pkt.evaluate import normalize_continuation, starts_with_answer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REL_DIR = os.path.join(ROOT, "data", "relations_repo", "data", "factual")
needs_data = pytest.mark.skipif(not os.path.isdir(REL_DIR), reason="run scripts/00_download_data.sh first")


def test_build_prompt_span_is_exact():
    prompt, s, e = build_prompt("The capital city of {} is", "Côte d'Ivoire")
    assert prompt == "The capital city of Côte d'Ivoire is"
    assert prompt[s:e] == "Côte d'Ivoire"


def test_build_prompt_subject_at_start_and_with_apostrophe():
    prompt, s, e = build_prompt("{}'s father is named", "AT&T")
    assert prompt == "AT&T's father is named"
    assert (s, e) == (0, 4)


def test_build_prompt_requires_exactly_one_placeholder():
    with pytest.raises(ValueError):
        build_prompt("no placeholder here", "x")
    with pytest.raises(ValueError):
        build_prompt("{} and {}", "x")


@needs_data
def test_load_relation_has_expected_fields():
    rel = load_relation(os.path.join(REL_DIR, "country_capital_city.json"))
    assert rel.name == "country capital city"
    assert rel.prompt_templates[0] == "The capital city of {} is"
    assert any(s.subject == "France" and s.object == "Paris" for s in rel.samples)


@needs_data
def test_build_facts_primary_and_exploratory_relations():
    with open(os.path.join(ROOT, "configs", "relations.yaml")) as f:
        cfg = yaml.safe_load(f)
    facts_p, report = build_facts(REL_DIR, cfg["primary"], template_index=0)
    facts_x, report_x = build_facts(REL_DIR, list(cfg["exploratory"]), template_index=0, primary=False)
    facts = facts_p + facts_x
    assert len(facts) == 6565  # the 18 relations of the LRE-only run, now split into 12 primary + 6 exploratory
    assert len(set(f.fact_id for f in facts)) == len(facts), "fact_ids must be unique"
    # every (relation, subject) appears once
    assert len({(f.relation, f.subject) for f in facts}) == len(facts)
    for f in facts[:200]:
        assert f.prompt[f.subj_start : f.subj_end] == f.subject
    for name in cfg["primary"]:
        assert report[name]["n_distinct_answers"] >= 20, name
        assert report[name]["n_effective_answers"] >= cfg["min_effective_answers"], name
    # excluded relations are not present
    assert not any(f.relation == "company_ceo" for f in facts)


@pytest.mark.parametrize(
    "continuation, answer, expected",
    [
        (" Paris.", "Paris", True),
        (" paris", "Paris", True),
        ("\n\n\"Paris\"", "Paris", True),
        (" the Paris", "Paris", False),
        (" Par", "Paris", False),
        (" Parisian", "Paris", True),  # prefix rule as pre-registered; noted in the paper
        (" São Paulo", "São Paulo", True),
        ("", "Paris", False),
        (" Berlin", "Paris", False),
    ],
)
def test_starts_with_answer(continuation, answer, expected):
    assert starts_with_answer(continuation, answer) is expected


def test_normalize_strips_leading_whitespace_and_punctuation_only():
    assert normalize_continuation(' \n"¿Paris!" ') == 'paris!" '
