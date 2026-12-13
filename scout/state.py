"""Graph state for the scout agent."""

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from scout.schemas import MarketBrief, ParsedRequest, Posting, PostingSkills, SearchPlan


class ScoutState(TypedDict, total=False):
    """State passed between graph nodes."""

    raw_request: str  # Original hiring request text; set by the caller.
    review_plan: bool  # Pause for the user to review the search plan; set by the caller.
    request: ParsedRequest | None  # Parsed request; written by parse_request.
    clarify_rounds: int  # Clarification rounds done so far; written by clarify.
    qa_log: Annotated[list[dict[str, str]], operator.add]  # {"question", "answer"} pairs; appended by clarify and review_plan.
    plan: SearchPlan | None  # Search plan; written by plan_search, replaced by review_plan on an edit.
    messages: Annotated[list[AnyMessage], add_messages]  # LLM and tool messages; appended by fetch_postings.
    postings: list[Posting]  # Deduplicated postings; written by fetch_postings.
    fetch_attempts: int  # Fetch attempts so far; written by fetch_postings.
    skill_batches: Annotated[list[PostingSkills], operator.add]  # Per-posting skills; appended by extract_skills.
    stats: dict  # Aggregated counts, salaries and skills; written by aggregate.
    brief: MarketBrief | None  # Final brief; written by write_brief.
    assumptions: Annotated[list[str], operator.add]  # Assumptions made; appended by any node.
    warnings: Annotated[list[str], operator.add]  # Data warnings; appended by any node.
