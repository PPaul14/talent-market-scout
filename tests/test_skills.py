"""Tests for scout.analysis.skills."""

import pytest

from scout.analysis.skills import count_skills, normalize_skill, restates_role
from scout.schemas import PostingSkills


def test_normalize_skill() -> None:
    assert normalize_skill("  power   bi ") == "Power BI"
    assert normalize_skill("Postgres") == "PostgreSQL"
    assert normalize_skill("REACT.JS") == "React"
    assert normalize_skill("stakeholder management") == "Stakeholder Management"
    assert normalize_skill("AWS lambda") == "AWS Lambda"
    assert normalize_skill("  ") is None
    assert normalize_skill("r") is None


def test_count_skills_merges_aliases_counts_once_and_sorts() -> None:
    batches = [
        PostingSkills(posting_id="a", skills=["Postgres", "PostgreSQL", "python", "Python"]),
        PostingSkills(posting_id="b", skills=["postgresql", "Excel"]),
        PostingSkills(posting_id="c", skills=["py", "advanced excel"]),
        PostingSkills(posting_id="ghost", skills=["Java"]),
    ]

    result = count_skills(batches, ["a", "b", "c", "d"])

    assert result == [
        {"skill": "Excel", "postings": 2, "share": 0.5},
        {"skill": "PostgreSQL", "postings": 2, "share": 0.5},
        {"skill": "Python", "postings": 2, "share": 0.5},
    ]


def test_count_skills_empty() -> None:
    assert count_skills([], []) == []


@pytest.mark.parametrize(
    ("skill", "role", "expected"),
    [
        ("Data Analysis", "Data Analyst", True),
        ("Data Analysis", "Senior Data Analyst", True),
        ("Software Engineering", "Software Engineer", True),
        ("Web Development", "Web Developer", True),
        ("Product Design", "Product Designer", True),
        ("SQL", "Data Analyst", False),
        ("Data Engineering", "Data Analyst", False),
        ("Project Management", "Product Manager", False),
        ("Data Analysis", None, False),
    ],
)
def test_restates_role(skill: str, role: str | None, expected: bool) -> None:
    assert restates_role(skill, role) is expected
