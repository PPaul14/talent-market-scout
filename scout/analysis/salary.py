"""Salary text parsing and salary statistics."""

import re
import statistics
from collections.abc import Iterable

from scout.schemas import Posting

LAKH = 100_000
PERIOD_MULTIPLIERS: dict[str, int] = {"year": 1, "month": 12, "week": 52, "day": 260, "hour": 2080}
PLAUSIBLE_ANNUAL: dict[str, tuple[float, float]] = {"INR": (50_000, 20_000_000)}
DEFAULT_PLAUSIBLE_ANNUAL: tuple[float, float] = (10_000, 1_000_000)

_CURRENCY_PATTERNS: list[tuple[str, str]] = [
    (r"₹|\binr\b|\brs\b", "INR"),
    (r"\$|\busd\b", "USD"),
    (r"£|\bgbp\b", "GBP"),
    (r"€|\beur\b", "EUR"),
]
_PERIOD_PATTERNS: list[tuple[str, str]] = [
    (r"\b(year|yearly|yr|annum|annual|annually|lpa)\b", "year"),
    (r"\b(month|monthly)\b", "month"),
    (r"\b(week|weekly|wk)\b", "week"),
    (r"\b(day|daily)\b", "day"),
    (r"\b(hour|hourly|hr)\b", "hour"),
]
CURRENCY_SYMBOLS: dict[str, str] = {"INR": "₹", "USD": "$", "GBP": "£", "EUR": "€"}
_LAKH_PATTERN = r"\b(lpa|lakhs?|lacs?)\b"
_NUMBER_PATTERN = r"(\d[\d,]*(?:\.\d+)?)\s*(k\b)?"


def parse_salary_text(text: str | None) -> dict | None:
    """Parse salary text into {"low", "high", "currency", "period"}; None if no number is found."""
    if not text:
        return None
    lower = text.lower()
    numbers = []
    for digits, thousand in re.findall(_NUMBER_PATTERN, lower):
        try:
            value = float(digits.replace(",", ""))
        except ValueError:
            continue
        numbers.append(value * 1000 if thousand else value)
    if not numbers:
        return None

    currency = next((code for pattern, code in _CURRENCY_PATTERNS if re.search(pattern, lower)), None)
    period = next((name for pattern, name in _PERIOD_PATTERNS if re.search(pattern, lower)), None)
    low, high = numbers[0], numbers[1] if len(numbers) > 1 else numbers[0]
    if re.search(_LAKH_PATTERN, lower):
        low, high = low * LAKH, high * LAKH
        currency, period = currency or "INR", "year"
    return {"low": min(low, high), "high": max(low, high), "currency": currency, "period": period}


def annualise(value: float, period: str | None) -> float | None:
    """Convert a pay value to an annual amount; None if the period is unknown."""
    if period not in PERIOD_MULTIPLIERS:
        return None
    return value * PERIOD_MULTIPLIERS[period]


def salary_stats(postings: Iterable[Posting], currency: str) -> dict:
    """Annual salary statistics from disclosed, non-predicted salaries in `currency`."""
    postings = list(postings)
    values: list[float] = []
    skipped = {"n_predicted_excluded": 0, "n_other_currency": 0, "n_unknown_period": 0, "n_implausible": 0}
    low_bound, high_bound = PLAUSIBLE_ANNUAL.get(currency, DEFAULT_PLAUSIBLE_ANNUAL)

    for posting in postings:
        if posting.salary_min is not None or posting.salary_max is not None:
            if posting.salary_is_predicted:
                skipped["n_predicted_excluded"] += 1
                continue
            low = posting.salary_min if posting.salary_min is not None else posting.salary_max
            high = posting.salary_max if posting.salary_max is not None else posting.salary_min
            annual = (low + high) / 2
        else:
            parsed = parse_salary_text(posting.salary_text)
            if parsed is None:
                continue
            if (parsed["currency"] or currency) != currency:
                skipped["n_other_currency"] += 1
                continue
            annual = annualise((parsed["low"] + parsed["high"]) / 2, parsed["period"])
            if annual is None:
                skipped["n_unknown_period"] += 1
                continue
        if not low_bound <= annual <= high_bound:
            skipped["n_implausible"] += 1
            continue
        values.append(annual)

    enough = len(values) >= 5
    quartiles = statistics.quantiles(values, n=4, method="inclusive") if enough else [None, None, None]
    return {
        "currency": currency,
        "period": "year",
        "n_disclosed": len(values),
        "n_total": len(postings),
        "disclosure_share": round(len(values) / len(postings), 3) if postings else 0.0,
        "median": quartiles[1],
        "p25": quartiles[0],
        "p75": quartiles[2],
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        **skipped,
    }


def to_lpa(value: float) -> float:
    """Annual INR amount in lakhs per annum, one decimal."""
    return round(value / LAKH, 1)


def format_money(value: float, currency: str) -> str:
    """Format an amount with its currency symbol (or code) and thousands separators."""
    symbol = CURRENCY_SYMBOLS.get(currency)
    amount = f"{round(value):,}"
    return f"{symbol}{amount}" if symbol else f"{currency} {amount}"
