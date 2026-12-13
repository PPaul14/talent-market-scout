"""Optional pause that lets the user approve or edit the search plan."""

from typing import Any

from langgraph.types import interrupt
from pydantic import ValidationError

from scout.schemas import SearchPlan
from scout.state import ScoutState

EDITABLE_FIELDS = ("title_variants", "location", "max_days_old")
REVIEW_QUESTION = "Review the search plan"


def _edits(resume: Any) -> dict:
    """The editable fields present in the resume value."""
    if not isinstance(resume, dict):
        return {}
    return {name: resume[name] for name in EDITABLE_FIELDS if name in resume}


def _clean(edits: dict) -> dict:
    """Strip text values and drop blank titles."""
    cleaned = dict(edits)
    if isinstance(cleaned.get("title_variants"), list):
        cleaned["title_variants"] = [str(t).strip() for t in cleaned["title_variants"] if str(t).strip()]
    if isinstance(cleaned.get("location"), str):
        cleaned["location"] = cleaned["location"].strip()
        if not cleaned["location"]:
            raise ValueError("location: must not be empty")
    return cleaned


def _describe(old: SearchPlan, new: SearchPlan) -> str:
    """Short description of what changed between two plans."""
    changes = []
    if new.title_variants != old.title_variants:
        changes.append(f"titles -> {', '.join(new.title_variants)}")
    if new.location != old.location:
        changes.append(f"location -> {new.location}")
    if new.max_days_old != old.max_days_old:
        changes.append(f"max_days_old {old.max_days_old} -> {new.max_days_old}")
    return "; ".join(changes)


def _reason(error: Exception) -> str:
    """One-line reason for a rejected edit."""
    if isinstance(error, ValidationError):
        first = error.errors()[0]
        return f"{'.'.join(str(part) for part in first['loc'])}: {first['msg']}"
    return str(error)


def review_plan(state: ScoutState) -> dict:
    """If enabled, pause so the user can approve or edit the plan before any search."""
    if not state.get("review_plan"):
        return {}
    plan = state["plan"]
    resume = interrupt({"kind": "plan_review", "plan": plan.model_dump()})

    approved = {"qa_log": [{"question": REVIEW_QUESTION, "answer": "Approved as proposed"}]}
    edits = _edits(resume)
    if not edits:
        return approved
    try:
        new_plan = SearchPlan.model_validate({**plan.model_dump(), **_clean(edits)})
    except (ValidationError, ValueError) as error:
        return {"warnings": [f"Plan edit rejected ({_reason(error)}); using the proposed plan."]}

    changes = _describe(plan, new_plan)
    if not changes:
        return approved
    return {"plan": new_plan, "qa_log": [{"question": REVIEW_QUESTION, "answer": f"Edited: {changes}"}]}
