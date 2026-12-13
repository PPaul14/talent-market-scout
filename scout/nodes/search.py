"""Search nodes: plan the search, call the job search tool, collect postings."""

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import ValidationError

from scout.config import get_settings
from scout.llm import get_chat_model, structured_llm
from scout.prompts import FETCH_SYSTEM, PLAN_SEARCH_SYSTEM
from scout.schemas import Posting, SearchPlan
from scout.state import ScoutState
from scout.tools.search import search_jobs

MAX_TITLE_VARIANTS = 3
IGNORED_TITLE_WORDS: frozenset[str] = frozenset(
    {"senior", "sr", "junior", "jr", "lead", "the", "and", "of", "for", "in", "at", "to", "with", "a", "an", "or", "-"}
)


def _call_planner(messages: list[BaseMessage]) -> SearchPlan:
    """Call the LLM to produce a SearchPlan."""
    return structured_llm(SearchPlan).invoke(messages)


def _call_fetcher(messages: list[BaseMessage]) -> AIMessage:
    """Call the tool-bound LLM; on failure try the other provider once."""
    primary = get_settings().llm_provider
    other = "groq" if primary == "gemini" else "gemini"
    try:
        return get_chat_model(primary).bind_tools([search_jobs]).invoke(messages)
    except Exception as primary_error:
        try:
            fallback = get_chat_model(other).bind_tools([search_jobs])
        except ValueError:
            raise primary_error
        return fallback.invoke(messages)


def plan_search(state: ScoutState) -> dict:
    """Build the search plan; the user's role is always the first title variant."""
    request = state["request"]
    fields = request.model_dump(include={"role", "location", "country_code", "seniority", "work_mode"})
    messages = [SystemMessage(PLAN_SEARCH_SYSTEM), HumanMessage(f"Parsed request: {json.dumps(fields)}")]
    plan = _call_planner(messages)

    variants = plan.title_variants
    if request.role:
        variants = [request.role] + [t for t in variants if t.lower() != request.role.lower()]
    plan = plan.model_copy(update={"title_variants": variants[:MAX_TITLE_VARIANTS]})
    return {"plan": plan, "fetch_attempts": 0}


def _tried_searches(messages: list[BaseMessage]) -> list[tuple[str, str]]:
    """Return (query, location) pairs from all earlier search_jobs calls."""
    return [
        (call["args"].get("query", ""), call["args"].get("location", ""))
        for message in messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]


def fetch_postings(state: ScoutState) -> dict:
    """Ask the LLM for search_jobs calls, broadening after a weak attempt."""
    settings = get_settings()
    attempt = state.get("fetch_attempts", 0) + 1
    lines = [
        f"Search plan: {state['plan'].model_dump_json()}",
        f"country_code: {state['request'].country_code}",
        f"Attempt: {attempt}",
    ]
    if attempt > 1:
        lines.append(
            f"A previous attempt found too few relevant postings: {len(state.get('postings', []))} so far, "
            f"need at least {settings.min_postings}. Broaden the search."
        )
        lines.append(f"Already tried (query, location): {json.dumps(_tried_searches(state.get('messages', [])))}")
    messages = [
        SystemMessage(FETCH_SYSTEM.format(max_searches=settings.max_searches_per_attempt)),
        HumanMessage("\n".join(lines)),
    ]
    ai_message = _call_fetcher(messages)
    if len(ai_message.tool_calls) > settings.max_searches_per_attempt:
        ai_message = ai_message.model_copy(
            update={"tool_calls": ai_message.tool_calls[: settings.max_searches_per_attempt]}
        )
    return {"messages": [ai_message]}


def route_after_fetch(state: ScoutState) -> Literal["tools", "collect_postings"]:
    """Run the tools if the LLM asked for any."""
    messages = state.get("messages", [])
    if messages and isinstance(messages[-1], AIMessage) and messages[-1].tool_calls:
        return "tools"
    return "collect_postings"


def _normalise(text: str | None) -> str:
    """Lowercase, replace punctuation with spaces and collapse whitespace."""
    return " ".join(re.sub(r"[^\w\s]", " ", (text or "").lower()).split())


def _title_words(text: str | None) -> set[str]:
    """Meaningful words of a title."""
    return set(_normalise(text).split()) - IGNORED_TITLE_WORDS


def _dedupe(postings: list[Posting]) -> list[Posting]:
    """Keep the first posting per id and per normalised (title, company, location)."""
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    kept = []
    for posting in postings:
        key = (_normalise(posting.title), _normalise(posting.company), _normalise(posting.location))
        if posting.id in seen_ids or key in seen_keys:
            continue
        seen_ids.add(posting.id)
        seen_keys.add(key)
        kept.append(posting)
    return kept


def _is_recent(posting: Posting, cutoff: datetime) -> bool:
    """True if the posting has no date or is newer than cutoff."""
    if posting.created is None:
        return True
    created = posting.created if posting.created.tzinfo else posting.created.replace(tzinfo=timezone.utc)
    return created >= cutoff


def _new_tool_messages(messages: list[BaseMessage]) -> list[ToolMessage]:
    """ToolMessages after the most recent AIMessage."""
    last_ai = max((i for i, m in enumerate(messages) if isinstance(m, AIMessage)), default=-1)
    return [m for m in messages[last_ai + 1 :] if isinstance(m, ToolMessage)]


def _max_days_old(messages: list[BaseMessage], plan: SearchPlan) -> int:
    """Largest max_days_old among the plan and the current attempt's search_jobs calls."""
    last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    days = [plan.max_days_old]
    for call in last_ai.tool_calls if last_ai else []:
        try:
            days.append(int(call["args"].get("max_days_old", 30)))
        except (TypeError, ValueError):
            continue
    return max(days)


def _tool_errors(message: ToolMessage) -> list[str]:
    """Source errors reported in a search_jobs result."""
    try:
        return list(json.loads(message.content).get("errors", []))
    except (TypeError, ValueError, AttributeError):
        return [f"search_jobs failed: {message.content}"] if message.status == "error" else []


def collect_postings(state: ScoutState) -> dict:
    """Merge new tool results into postings, dedupe and filter them, and count the attempt."""
    settings = get_settings()
    plan = state["plan"]
    request = state["request"]
    known_warnings = set(state.get("warnings", []))
    warnings: list[str] = []

    def warn(text: str) -> None:
        if text not in known_warnings and text not in warnings:
            warnings.append(text)

    new: list[Posting] = []
    for message in _new_tool_messages(state.get("messages", [])):
        for item in message.artifact or []:
            try:
                new.append(Posting.model_validate(item))
            except ValidationError:
                continue
        for error in _tool_errors(message):
            warn(error)

    postings = _dedupe(list(state.get("postings", [])) + new)

    max_days = _max_days_old(state.get("messages", []), plan)
    cutoff = datetime.now(timezone.utc) - timedelta(days=max_days)
    recent = [p for p in postings if _is_recent(p, cutoff)]
    if len(recent) < len(postings):
        warn(f"Dropped {len(postings) - len(recent)} postings older than {max_days} days")

    target_words = set().union(*(_title_words(t) for t in [*plan.title_variants, request.role or ""]))
    kept = [p for p in recent if _title_words(p.title) & target_words]
    if len(kept) < len(recent):
        warn(f"Dropped {len(recent) - len(kept)} postings with unrelated titles")

    attempts = state.get("fetch_attempts", 0) + 1
    if len(kept) < settings.min_postings and attempts > settings.max_fetch_retries:
        warn(
            f"Only {len(kept)} relevant postings found after {attempts} attempts; brief is based on limited data."
        )
    return {"postings": kept, "fetch_attempts": attempts, "warnings": warnings}
