"""Tests for scout.analysis.skills."""

from scout.analysis.skills import count_skills, normalize_skill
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
