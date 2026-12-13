"""Brief node: the LLM writes from code-built facts; code checks its text and fills the rest."""

import json
import re
from collections import Counter
from typing import Literal

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from scout.analysis.confidence import build_facts
from scout.config import get_settings
from scout.llm import structured_llm
from scout.prompts import WRITE_BRIEF_SYSTEM
from scout.schemas import (
    BriefDraft,
    HiringOutlook,
    Insight,
    MarketBrief,
    ParsedRequest,
    Recommendations,
    RunNotes,
    SalaryBand,
)
from scout.state import ScoutState

MIN_INSIGHTS = 3
FALLBACK_INSIGHTS = 5
TOP_SKILLS = 5
# Recent-share and volume needed for the rule-based "Competitive" outlook.
COMPETITIVE_RECENT_SHARE = 0.3
COMPETITIVE_MIN_POSTINGS = 50
ALLOWED_SYMBOLS = frozenset(" .,;:%()'\"-/&+₹$£€—–")
WRITER_FAILED = "Brief writer failed; brief assembled from computed facts without the LLM."
_NUMBER = re.compile(r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def _call_writer(messages: list[BaseMessage]) -> BriefDraft:
    """Call the LLM to draft the brief."""
    return structured_llm(BriefDraft).invoke(messages)


def numbers_in(text: str) -> list[float]:
    """All numbers in text; commas are thousands separators."""
    return [float(match.replace(",", "")) for match in _NUMBER.findall(text)]


def _supported(statement: str, allowed: list[float]) -> bool:
    """True if every number in statement is one of allowed."""
    return all(any(abs(n - a) < 1e-6 for a in allowed) for n in numbers_in(statement))


def is_plain_text(text: str) -> bool:
    """True if text has only letters, ASCII digits, spaces, basic punctuation and currency symbols."""
    return all(c.isalpha() or c in "0123456789" or c in ALLOWED_SYMBOLS for c in text)


def _run_notes(state: ScoutState, warnings: list[str]) -> RunNotes:
    """Run notes built from state only."""
    request = state["request"]
    qa_log = state.get("qa_log", [])
    assumptions = list(dict.fromkeys([*request.assumptions, *state.get("assumptions", [])]))
    return RunNotes(
        questions_asked=[qa["question"] for qa in qa_log],
        answers_given=[qa["answer"] for qa in qa_log],
        postings_analysed=len(state.get("postings", [])),
        sources=dict(Counter(p.source for p in state.get("postings", []))),
        assumptions=assumptions,
        warnings=[*state.get("warnings", []), *warnings],
    )


def _empty_brief(state: ScoutState) -> MarketBrief:
    """Brief for zero postings, built without the LLM."""
    request: ParsedRequest = state["request"]
    role = request.role or "the role"
    location = request.location or "the requested location"
    return MarketBrief(
        summary=(
            f"Insufficient evidence: no relevant postings were found for {role} in {location}, "
            "so no market figures are reported."
        ),
        insights=[],
        recommendations=Recommendations(job_title=request.role or role, salary_band=None, top_skills=[]),
        hiring_outlook=HiringOutlook(
            label="Hard to fill",
            reason="No postings found; directional only — the role may be niche or the location too narrow.",
        ),
        run_notes=_run_notes(state, []),
    )


def _fact_insight(fact: dict, statement: str | None = None) -> Insight:
    """Insight whose confidence and count come from the fact."""
    return Insight(
        statement=statement or fact["text"],
        confidence=fact["confidence"],
        postings_count=fact["postings_count"],
    )


def _insights(draft: BriefDraft, facts: list[dict]) -> tuple[list[Insight], list[str]]:
    """Insights from the draft, checked against facts, topped up to MIN_INSIGHTS."""
    by_key = {fact["key"]: fact for fact in facts}
    insights: list[Insight] = []
    used: set[str] = set()
    warnings: list[str] = []

    for item in draft.insights:
        fact = by_key.get(item.fact_key)
        if fact is None or item.fact_key in used:
            continue
        statement = item.statement
        if not _supported(statement, fact["numbers"]):
            statement = fact["text"]
            warnings.append(f"Replaced insight '{item.fact_key}': unsupported number")
        elif not is_plain_text(statement):
            statement = fact["text"]
            warnings.append(f"Replaced insight '{item.fact_key}': unsupported characters")
        used.add(item.fact_key)
        insights.append(_fact_insight(fact, statement))

    top_skill = next((f["key"] for f in facts if f["kind"] == "skill"), None)
    for key in ("demand_volume", "salary", "salary_missing", top_skill):
        if len(insights) >= MIN_INSIGHTS:
            break
        if key in by_key and key not in used:
            used.add(key)
            insights.append(_fact_insight(by_key[key]))
    return insights, warnings


def _fallback_summary(facts: list[dict]) -> str:
    """Summary from the volume, recency and salary fact texts."""
    by_key = {fact["key"]: fact for fact in facts}
    keys = ("demand_volume", "demand_recency", "salary", "salary_missing")
    return " ".join(by_key[key]["text"] for key in keys if key in by_key)


def _fallback_reason(stats: dict) -> str:
    """Outlook reason from demand figures."""
    n = stats["demand"]["n_postings"]
    recent = stats["demand"]["recency"]["last_7_days"]
    return (
        f"Based on {n} postings, {recent} of them from the last 7 days; demand-side data only, "
        "since candidate supply is not measured."
    )


def _rule_outlook(stats: dict) -> Literal["Favourable", "Competitive", "Hard to fill"]:
    """Outlook label from volume and recency when the LLM is unavailable."""
    n = stats["demand"]["n_postings"]
    recent_share = stats["demand"]["recency"]["last_7_days"] / n if n else 0.0
    if recent_share >= COMPETITIVE_RECENT_SHARE and n >= COMPETITIVE_MIN_POSTINGS:
        return "Competitive"
    if n < get_settings().min_postings:
        return "Hard to fill"
    return "Favourable"


def _salary_band(salary: dict, currency: str) -> SalaryBand | None:
    """Salary band from the quartiles, or None without a median."""
    if salary["median"] is None:
        return None
    return SalaryBand(currency=currency, period="year", low=salary["p25"], median=salary["median"], high=salary["p75"])


def _recommendations(state: ScoutState, job_title: str) -> Recommendations:
    """Recommendations; salary band and top skills come from stats."""
    stats = state["stats"]
    currency = state["request"].currency or stats["salary"]["currency"]
    return Recommendations(
        job_title=job_title,
        salary_band=_salary_band(stats["salary"], currency),
        top_skills=[item["skill"] for item in stats["skills"][:TOP_SKILLS]],
    )


def _fallback_brief(state: ScoutState, facts: list[dict]) -> MarketBrief:
    """Whole brief built from facts, for when the writer fails."""
    stats = state["stats"]
    request: ParsedRequest = state["request"]
    return MarketBrief(
        summary=_fallback_summary(facts),
        insights=[_fact_insight(fact) for fact in facts[:FALLBACK_INSIGHTS]],
        recommendations=_recommendations(state, request.role or "Unknown role"),
        hiring_outlook=HiringOutlook(
            label=_rule_outlook(stats),
            reason="Rule-based outlook (brief writer unavailable); based on demand-side data only.",
        ),
        run_notes=_run_notes(state, [WRITER_FAILED]),
    )


def write_brief(state: ScoutState) -> dict:
    """Write the market brief."""
    if not state.get("postings"):
        return {"brief": _empty_brief(state)}

    request: ParsedRequest = state["request"]
    stats = state["stats"]
    facts = build_facts(stats)
    payload = {
        "request": request.model_dump(include={"role", "location", "country_code", "seniority", "work_mode", "currency"}),
        "plan": state["plan"].model_dump() if state.get("plan") else None,
        "facts": facts,
    }
    messages = [SystemMessage(WRITE_BRIEF_SYSTEM), HumanMessage(json.dumps(payload))]
    try:
        draft = _call_writer(messages)
    except Exception:
        return {"brief": _fallback_brief(state, facts), "warnings": [WRITER_FAILED]}

    insights, warnings = _insights(draft, facts)
    summary = draft.summary
    if not is_plain_text(summary):
        summary = _fallback_summary(facts)
        warnings.append("Replaced summary: unsupported characters")
    reason = draft.outlook_reason
    if not is_plain_text(reason):
        reason = _fallback_reason(stats)
        warnings.append("Replaced outlook reason: unsupported characters")

    brief = MarketBrief(
        summary=summary,
        insights=insights,
        recommendations=_recommendations(state, draft.job_title),
        hiring_outlook=HiringOutlook(label=draft.outlook_label, reason=reason),
        run_notes=_run_notes(state, warnings),
    )
    return {"brief": brief, "warnings": warnings}
