"""Tests for scout.analysis.salary."""

import pytest

from scout.analysis.salary import annualise, parse_salary_text, salary_stats
from scout.schemas import Posting


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("₹12,00,000 - ₹18,00,000 a year", (1_200_000, 1_800_000, "INR", "year")),
        ("₹30,000 - ₹40,000 a month", (30_000, 40_000, "INR", "month")),
        ("6-8 LPA", (600_000, 800_000, "INR", "year")),
        ("6 to 8 Lakhs", (600_000, 800_000, "INR", "year")),
        ("$50 an hour", (50, 50, "USD", "hour")),
        ("$90,000 - $120,000 a year", (90_000, 120_000, "USD", "year")),
        ("$90k-$120k", (90_000, 120_000, "USD", None)),
        ("£40,000 per annum", (40_000, 40_000, "GBP", "year")),
        ("$100,000/yr", (100_000, 100_000, "USD", "year")),
        ("€3,500 per month", (3_500, 3_500, "EUR", "month")),
        ("$25/hr", (25, 25, "USD", "hour")),
        ("Rs. 25,000 per month", (25_000, 25_000, "INR", "month")),
        ("INR 5,00,000 - 7,00,000 per annum", (500_000, 700_000, "INR", "year")),
        ("USD 80,000 a year", (80_000, 80_000, "USD", "year")),
    ],
)
def test_parse_salary_text(text: str, expected: tuple) -> None:
    parsed = parse_salary_text(text)
    assert parsed is not None
    assert (parsed["low"], parsed["high"], parsed["currency"], parsed["period"]) == expected


@pytest.mark.parametrize("text", [None, "", "Competitive", "Not disclosed"])
def test_parse_salary_text_without_numbers(text: str | None) -> None:
    assert parse_salary_text(text) is None


def test_annualise() -> None:
    assert annualise(100, "year") == 100
    assert annualise(100, "month") == 1200
    assert annualise(100, "week") == 5200
    assert annualise(100, "day") == 26000
    assert annualise(100, "hour") == 208000
    assert annualise(100, None) is None


def adzuna(pid: str, low: float, high: float, predicted: bool = False) -> Posting:
    """Adzuna posting with a salary range."""
    return Posting(id=pid, source="adzuna", title="Analyst", salary_min=low, salary_max=high, salary_is_predicted=predicted)


def jooble(pid: str, text: str | None) -> Posting:
    """Jooble posting with salary text."""
    return Posting(id=pid, source="jooble", title="Analyst", salary_text=text)


def test_salary_stats_exclusions_and_quartiles() -> None:
    postings = [
        adzuna("a1", 100_000, 100_000),
        adzuna("a2", 150_000, 250_000),
        jooble("j1", "₹25,000 a month"),
        adzuna("a3", 400_000, 400_000),
        jooble("j2", "4-6 LPA"),
        adzuna("a4", 900_000, 900_000, predicted=True),
        jooble("j3", "$90,000 - $120,000 a year"),
        jooble("j4", "₹12,00,000 - ₹18,00,000"),
        adzuna("a5", 100, 100),
        jooble("j5", None),
    ]

    stats = salary_stats(postings, "INR")

    assert stats["n_total"] == 10
    assert stats["n_disclosed"] == 5
    assert stats["disclosure_share"] == 0.5
    assert stats["n_predicted_excluded"] == 1
    assert stats["n_other_currency"] == 1
    assert stats["n_unknown_period"] == 1
    assert stats["n_implausible"] == 1
    assert (stats["p25"], stats["median"], stats["p75"]) == (200_000, 300_000, 400_000)
    assert (stats["min"], stats["max"]) == (100_000, 500_000)
    assert stats["period"] == "year"


def test_salary_stats_below_five_values() -> None:
    stats = salary_stats([adzuna(f"a{i}", 100_000 * (i + 1), 100_000 * (i + 1)) for i in range(4)], "INR")

    assert stats["n_disclosed"] == 4
    assert stats["median"] is None and stats["p25"] is None and stats["p75"] is None
    assert (stats["min"], stats["max"]) == (100_000, 400_000)


def test_salary_stats_no_postings() -> None:
    stats = salary_stats([], "USD")
    assert stats["n_total"] == 0 and stats["disclosure_share"] == 0.0 and stats["min"] is None
