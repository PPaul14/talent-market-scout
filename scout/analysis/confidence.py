"""Confidence levels and code-built facts that the brief writer may use."""

import re
from typing import Literal

from scout.analysis.salary import format_money, to_lpa

Confidence = Literal["High", "Medium", "Low"]

# Demand: 50+ relevant postings gives a stable picture of one role in one market;
# 25 (the default MIN_POSTINGS) is the least we treat as usable.
DEMAND_HIGH_POSTINGS = 50
DEMAND_MEDIUM_POSTINGS = 25

# Salary: a median from 30+ disclosed salaries is stable, but only if at least 30% of postings
# disclose pay (otherwise the disclosed ones may not be typical); 10+ values give a rough range.
SALARY_HIGH_DISCLOSED = 30
SALARY_HIGH_SHARE = 0.3
SALARY_MEDIUM_DISCLOSED = 10

# Skills: a skill named in 20+ postings and in at least a quarter of them is a clear requirement;
# 8+ postings or a 15% share is a visible but weaker signal.
SKILL_HIGH_POSTINGS = 20
SKILL_HIGH_SHARE = 0.25
SKILL_MEDIUM_POSTINGS = 8
SKILL_MEDIUM_SHARE = 0.15

TOP_EMPLOYER_FACTS = 3
TOP_SKILL_FACTS = 5


def demand_confidence(n_postings: int) -> Confidence:
    """Confidence in demand figures from the number of postings."""
    if n_postings >= DEMAND_HIGH_POSTINGS:
        return "High"
    return "Medium" if n_postings >= DEMAND_MEDIUM_POSTINGS else "Low"


def salary_confidence(n_disclosed: int, disclosure_share: float) -> Confidence:
    """Confidence in salary figures from how many postings disclose pay."""
    if n_disclosed >= SALARY_HIGH_DISCLOSED and disclosure_share >= SALARY_HIGH_SHARE:
        return "High"
    return "Medium" if n_disclosed >= SALARY_MEDIUM_DISCLOSED else "Low"


def skill_confidence(postings: int, share: float) -> Confidence:
    """Confidence in a skill's demand from its posting count and share."""
    if postings >= SKILL_HIGH_POSTINGS and share >= SKILL_HIGH_SHARE:
        return "High"
    return "Medium" if postings >= SKILL_MEDIUM_POSTINGS or share >= SKILL_MEDIUM_SHARE else "Low"


def _fact(key: str, kind: str, text: str, numbers: list[float], postings_count: int, confidence: Confidence) -> dict:
    """Build one fact dict."""
    return {
        "key": key,
        "kind": kind,
        "text": text,
        "numbers": numbers,
        "postings_count": postings_count,
        "confidence": confidence,
    }


def _percent(part: float, whole: float) -> int:
    """Whole-number percentage, 0 when whole is 0."""
    return round(100 * part / whole) if whole else 0


def _demand_facts(stats: dict) -> list[dict]:
    """Volume, recency and top employer facts."""
    demand = stats["demand"]
    n = demand["n_postings"]
    confidence = demand_confidence(n)
    sizes = stats.get("market_size", {})
    listed = "; ".join(f"{source.title()} lists {total:,} in total" for source, total in sorted(sizes.items()))
    facts = [
        _fact(
            "demand_volume",
            "demand",
            f"{n} relevant postings were analysed" + (f" ({listed})." if listed else "."),
            [n, *sizes.values()],
            n,
            confidence,
        )
    ]

    recent = demand["recency"]["last_7_days"]
    pct = _percent(recent, n)
    facts.append(
        _fact(
            "demand_recency",
            "demand",
            f"{recent} of {n} postings ({pct}%) were posted in the last 7 days.",
            [recent, n, pct, 7],
            n,
            confidence,
        )
    )

    top = demand["top_employers"][:TOP_EMPLOYER_FACTS]
    if top:
        names = ", ".join(f"{e['company']} ({e['postings']})" for e in top)
        employer_postings = sum(e["postings"] for e in top)
        facts.append(
            _fact(
                "top_employers",
                "employers",
                f"Employers with the most postings: {names}.",
                [len(top), *(e["postings"] for e in top)],
                employer_postings,
                demand_confidence(employer_postings),
            )
        )
    return facts


def _salary_fact(stats: dict) -> dict:
    """Salary fact, or a salary_missing fact when there is no median."""
    salary = stats["salary"]
    n_disclosed = salary["n_disclosed"]
    if salary["median"] is None:
        return _fact(
            "salary_missing",
            "salary",
            f"Only {n_disclosed} of {salary['n_total']} postings disclose a usable salary, too few to report a pay range.",
            [n_disclosed, salary["n_total"]],
            n_disclosed,
            "Low",
        )

    currency = salary["currency"]
    median, p25, p75 = salary["median"], salary["p25"], salary["p75"]
    pct = _percent(salary["disclosure_share"], 1)
    numbers: list[float] = [round(median), round(p25), round(p75), n_disclosed, pct, 25, 75]
    text = (
        f"The median disclosed salary is {format_money(median, currency)} a year "
        f"(middle half {format_money(p25, currency)} to {format_money(p75, currency)})"
    )
    if currency == "INR":
        numbers += [to_lpa(median), to_lpa(p25), to_lpa(p75)]
        text += f", i.e. {to_lpa(median)} LPA ({to_lpa(p25)} to {to_lpa(p75)} LPA)"
    text += f", from {n_disclosed} postings ({pct}% of postings disclose pay)."
    return _fact("salary", "salary", text, numbers, n_disclosed, salary_confidence(n_disclosed, salary["disclosure_share"]))


def _skill_facts(stats: dict) -> list[dict]:
    """One fact per top skill."""
    n = stats["demand"]["n_postings"]
    facts = []
    for item in stats["skills"][:TOP_SKILL_FACTS]:
        pct = _percent(item["share"], 1)
        slug = re.sub(r"[^a-z0-9]+", "_", item["skill"].lower()).strip("_")
        facts.append(
            _fact(
                f"skill_{slug}",
                "skill",
                f"{item['skill']} is named in {item['postings']} of {n} postings ({pct}%).",
                [item["postings"], n, pct],
                item["postings"],
                skill_confidence(item["postings"], item["share"]),
            )
        )
    return facts


def build_facts(stats: dict) -> list[dict]:
    """All facts the brief may state, each with its allowed numbers and confidence."""
    return [*_demand_facts(stats), _salary_fact(stats), *_skill_facts(stats)]
