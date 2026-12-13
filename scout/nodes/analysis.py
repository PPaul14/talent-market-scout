"""Analysis nodes: fan out skill extraction in batches, then aggregate statistics."""

import json
from datetime import datetime, timezone
from typing import Literal

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Send

from scout.analysis.demand import demand_stats, market_size
from scout.analysis.salary import salary_stats
from scout.analysis.skills import count_skills, restates_role
from scout.config import get_settings
from scout.llm import structured_llm
from scout.prompts import EXTRACT_SKILLS_SYSTEM
from scout.schemas import BatchSkills
from scout.state import ScoutState

DESCRIPTION_CHARS = 500
TOP_SKILLS = 15


def route_after_collect(state: ScoutState) -> Literal["fetch_postings", "aggregate"] | list[Send]:
    """Retry the fetch while too few postings and retries remain; else send batches to extract_skills."""
    settings = get_settings()
    postings = state.get("postings", [])
    if len(postings) < settings.min_postings and state.get("fetch_attempts", 0) <= settings.max_fetch_retries:
        return "fetch_postings"
    if not postings:
        return "aggregate"
    slim = [{"id": p.id, "title": p.title, "description": p.description[:DESCRIPTION_CHARS]} for p in postings]
    size = settings.batch_size
    return [
        Send("extract_skills", {"batch": slim[start : start + size], "batch_index": index})
        for index, start in enumerate(range(0, len(slim), size))
    ]


def _call_extractor(messages: list[BaseMessage]) -> BatchSkills:
    """Call the LLM to extract skills for a batch of postings."""
    return structured_llm(BatchSkills).invoke(messages)


def extract_skills(payload: dict) -> dict:
    """Extract skills for one batch (the Send payload); a failed batch becomes a warning."""
    batch = payload["batch"]
    index = payload["batch_index"]
    messages = [SystemMessage(EXTRACT_SKILLS_SYSTEM), HumanMessage(json.dumps({"postings": batch}))]
    try:
        result = _call_extractor(messages)
    except Exception:
        return {
            "skill_batches": [],
            "warnings": [f"Skill extraction failed for batch {index}; its postings have no skills counted."],
        }
    batch_ids = {item["id"] for item in batch}
    return {"skill_batches": [item for item in result.items if item.posting_id in batch_ids]}


def aggregate(state: ScoutState) -> dict:
    """Compute demand, market size, salary and skill statistics."""
    postings = state.get("postings", [])
    request = state.get("request")
    tool_contents = [m.content for m in state.get("messages", []) if isinstance(m, ToolMessage)]
    currency = (request.currency if request else None) or "INR"
    role = request.role if request else None

    skills = count_skills(state.get("skill_batches", []), [p.id for p in postings])
    excluded = [s["skill"] for s in skills if restates_role(s["skill"], role)]
    skills = [s for s in skills if s["skill"] not in excluded]

    stats = {
        "demand": demand_stats(postings, datetime.now(timezone.utc)),
        "market_size": market_size(tool_contents),
        "salary": salary_stats(postings, currency),
        "skills": skills[:TOP_SKILLS],
    }
    warnings = [f"Excluded skills that restate the role: {', '.join(excluded)}"] if excluded else []
    return {"stats": stats, "warnings": warnings}
