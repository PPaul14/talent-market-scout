"""Tests for scout.analysis.demand."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from scout.analysis.demand import clean_company, demand_stats, market_size
from scout.schemas import Posting

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)


def posting(pid: str, days_old: float | None = 1, company: str | None = "Acme", source: str = "adzuna") -> Posting:
    """Posting created days_old days before NOW."""
    created = None if days_old is None else NOW - timedelta(days=days_old)
    return Posting(id=pid, source=source, title="Analyst", company=company, created=created)


def test_recency_buckets_are_cumulative() -> None:
    postings = [posting("a", 3), posting("b", 10), posting("c", 20), posting("d", 45), posting("e", None)]

    stats = demand_stats(postings, NOW)

    assert stats["n_postings"] == 5
    assert stats["recency"] == {"last_7_days": 1, "last_14_days": 2, "last_30_days": 3, "older_or_unknown": 2}


def test_per_source_and_employers() -> None:
    postings = [
        posting("1", company="Acme"),
        posting("2", company="ACME", source="jooble"),
        posting("3", company="  acme  "),
        posting("4", company="Globex"),
        posting("5", company="globex"),
        posting("6", company=None),
        *[posting(f"x{i}", company=f"Company {i:02d}") for i in range(12)],
    ]

    stats = demand_stats(postings, NOW)

    assert stats["per_source"] == {"adzuna": 17, "jooble": 1}
    top = stats["top_employers"]
    assert len(top) == 10
    assert top[0] == {"company": "Acme", "postings": 3}
    assert top[1] == {"company": "Globex", "postings": 2}
    assert top[2] == {"company": "Company 00", "postings": 1}


def test_demand_stats_empty() -> None:
    stats = demand_stats([], NOW)
    assert stats["n_postings"] == 0 and stats["top_employers"] == [] and stats["per_source"] == {}


def test_market_size_takes_max_per_source() -> None:
    contents = [
        json.dumps({"total_available_per_source": {"adzuna": 100, "jooble": 50}}),
        json.dumps({"total_available_per_source": {"adzuna": 300}}),
        "Error: tool failed",
    ]

    assert market_size(contents) == {"adzuna": 300, "jooble": 50}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Tata Consultancy Se...", "Tata Consultancy"),
        ("Acme Analytics Pvt…", "Acme Analytics Pvt"),
        ("Globex ...", "Globex"),
        ("AB...", "AB"),
        ("  Initech   Ltd ", "Initech Ltd"),
    ],
)
def test_clean_company(raw: str, expected: str) -> None:
    assert clean_company(raw) == expected


def test_truncated_names_group_with_full_names() -> None:
    postings = [posting("1", company="Tata Consultancy"), posting("2", company="Tata Consultancy Se...")]

    assert demand_stats(postings, NOW)["top_employers"] == [{"company": "Tata Consultancy", "postings": 2}]
