"""Brief node: the LLM writes from code-built facts; code checks numbers and fills the rest."""

import json
import re
from collections import Counter

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from scout.analysis.confidence import build_facts
from scout.analysis.skills import normalize_skill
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
TOP_SKILLS = 5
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


def _insights(draft: BriefDraft, facts: list[dict]) -> tuple[list[Insight], list[str]]:
    """Insights from the draft, checked against facts, topped up to MIN_INSIGHTS."""
    by_key = {fact["key"]: fact for fact in facts}
    insights: list[Insight] = []
    used: set[str] = set()
    warnings: list[str] = []

    def add(fact: dict, statement: str) -> None:
        used.add(fact["key"])
        insights.append(
            Insight(statement=statement, confidence=fact["confidence"], postings_count=fact["postings_count"])
        )

    for item in draft.insights:
        fact = by_key.get(item.fact_key)
        if fact is None or item.fact_key in used:
            continue
        statement = item.statement
        if not _supported(statement, fact["numbers"]):
            statement = fact["text"]
            warnings.append(f"Replaced insight '{item.fact_key}': unsupported number")
        add(fact, statement)

    top_skill = next((f["key"] for f in facts if f["kind"] == "skill"), None)
    for key in ("demand_volume", "salary", "salary_missing", top_skill):
        if len(insights) >= MIN_INSIGHTS:
            break
        if key in by_key and key not in used:
            add(by_key[key], by_key[key]["text"])
    return insights, warnings


def _top_skills(draft_skills: list[str], stats_skills: list[dict]) -> list[str]:
    """Draft skills that appear in stats, topped up from stats to TOP_SKILLS."""
    known = {item["skill"].lower(): item["skill"] for item in stats_skills}
    chosen: list[str] = []
    for name in draft_skills:
        canonical = known.get((normalize_skill(name) or "").lower())
        if canonical and canonical not in chosen:
            chosen.append(canonical)
    for item in stats_skills:
        if len(chosen) >= TOP_SKILLS:
            break
        if item["skill"] not in chosen:
            chosen.append(item["skill"])
    return chosen[:TOP_SKILLS]


def _salary_band(salary: dict, currency: str) -> SalaryBand | None:
    """Salary band from the quartiles, or None without a median."""
    if salary["median"] is None:
        return None
    return SalaryBand(currency=currency, period="year", low=salary["p25"], median=salary["median"], high=salary["p75"])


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
    draft = _call_writer(messages)

    insights, warnings = _insights(draft, facts)
    brief = MarketBrief(
        summary=draft.summary,
        insights=insights,
        recommendations=Recommendations(
            job_title=draft.job_title,
            salary_band=_salary_band(stats["salary"], request.currency or stats["salary"]["currency"]),
            top_skills=_top_skills(draft.top_skills, stats["skills"]),
        ),
        hiring_outlook=HiringOutlook(label=draft.outlook_label, reason=draft.outlook_reason),
        run_notes=_run_notes(state, warnings),
    )
    return {"brief": brief, "warnings": warnings}
