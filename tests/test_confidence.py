"""Tests for scout.analysis.confidence."""

import copy

import pytest

from scout.analysis.confidence import build_facts, demand_confidence, salary_confidence, skill_confidence

STATS = {
    "demand": {
        "n_postings": 104,
        "per_source": {"adzuna": 60, "jooble": 44},
        "recency": {"last_7_days": 41, "last_14_days": 70, "last_30_days": 100, "older_or_unknown": 4},
        "top_employers": [
            {"company": "Acme", "postings": 6},
            {"company": "Globex", "postings": 4},
            {"company": "Initech", "postings": 3},
            {"company": "Hooli", "postings": 2},
        ],
    },
    "market_size": {"adzuna": 1200, "jooble": 87},
    "salary": {
        "currency": "INR",
        "period": "year",
        "n_disclosed": 36,
        "n_total": 104,
        "disclosure_share": 0.346,
        "median": 450_000.0,
        "p25": 300_000.0,
        "p75": 600_000.0,
        "min": 200_000.0,
        "max": 900_000.0,
    },
    "skills": [
        {"skill": "SQL", "postings": 70, "share": 0.673},
        {"skill": "Excel", "postings": 55, "share": 0.529},
        {"skill": "Power BI", "postings": 30, "share": 0.288},
        {"skill": "Python", "postings": 25, "share": 0.24},
        {"skill": "Tableau", "postings": 12, "share": 0.115},
        {"skill": "Statistics", "postings": 5, "share": 0.048},
    ],
}


@pytest.mark.parametrize(("n", "expected"), [(50, "High"), (49, "Medium"), (25, "Medium"), (24, "Low"), (0, "Low")])
def test_demand_confidence(n: int, expected: str) -> None:
    assert demand_confidence(n) == expected


@pytest.mark.parametrize(
    ("n", "share", "expected"),
    [(30, 0.3, "High"), (30, 0.29, "Medium"), (29, 0.9, "Medium"), (10, 0.0, "Medium"), (9, 1.0, "Low")],
)
def test_salary_confidence(n: int, share: float, expected: str) -> None:
    assert salary_confidence(n, share) == expected


@pytest.mark.parametrize(
    ("postings", "share", "expected"),
    [
        (20, 0.25, "High"),
        (20, 0.24, "Medium"),
        (19, 0.9, "Medium"),
        (8, 0.0, "Medium"),
        (7, 0.15, "Medium"),
        (7, 0.14, "Low"),
    ],
)
def test_skill_confidence(postings: int, share: float, expected: str) -> None:
    assert skill_confidence(postings, share) == expected


def test_build_facts_with_salary() -> None:
    facts = {f["key"]: f for f in build_facts(STATS)}

    assert list(facts) == [
        "demand_volume",
        "demand_recency",
        "top_employers",
        "salary",
        "skill_sql",
        "skill_excel",
        "skill_power_bi",
        "skill_python",
        "skill_tableau",
    ]
    assert facts["demand_volume"]["numbers"] == [104, 1200, 87]
    assert facts["demand_volume"]["confidence"] == "High"
    assert facts["demand_recency"]["text"] == "41 of 104 postings (39%) were posted in the last 7 days."
    assert facts["top_employers"]["postings_count"] == 13
    assert facts["top_employers"]["confidence"] == "Low"
    salary = facts["salary"]
    assert {450_000, 300_000, 600_000, 4.5, 3.0, 6.0, 36, 35} <= set(salary["numbers"])
    assert salary["confidence"] == "High" and salary["postings_count"] == 36
    assert "4.5 LPA" in salary["text"]
    assert facts["skill_sql"]["numbers"] == [70, 104, 67]
    assert facts["skill_sql"]["confidence"] == "High"
    assert facts["skill_tableau"]["confidence"] == "Medium"


def test_build_facts_without_salary() -> None:
    stats = copy.deepcopy(STATS)
    stats["salary"].update({"n_disclosed": 3, "median": None, "p25": None, "p75": None})

    facts = {f["key"]: f for f in build_facts(stats)}

    assert "salary" not in facts
    assert facts["salary_missing"]["confidence"] == "Low"
    assert facts["salary_missing"]["numbers"] == [3, 104]
