"""Tests for scout.schemas."""

import pytest
from pydantic import ValidationError

from scout.schemas import Insight, Posting, SearchPlan


def test_valid_posting_parses() -> None:
    posting = Posting.model_validate(
        {
            "id": "adzuna-1",
            "source": "adzuna",
            "title": "Backend Engineer",
            "created": "2026-12-01T10:00:00Z",
            "salary_min": 1200000,
        }
    )
    assert posting.source == "adzuna"
    assert posting.created is not None
    assert posting.description == ""
    assert posting.salary_is_predicted is False


def test_insight_rejects_bad_confidence() -> None:
    with pytest.raises(ValidationError):
        Insight(statement="Python is common.", confidence="Very high", postings_count=10)


def test_search_plan_rejects_no_title_variants() -> None:
    with pytest.raises(ValidationError):
        SearchPlan(title_variants=[], location="Bengaluru")


def test_search_plan_rejects_max_days_old_over_limit() -> None:
    with pytest.raises(ValidationError):
        SearchPlan(title_variants=["Data Analyst"], location="Pune", max_days_old=200)
