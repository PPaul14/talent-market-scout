"""Intake nodes: parse the hiring request and ask clarifying questions."""

from typing import Literal

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.types import interrupt

from scout.config import get_settings
from scout.llm import structured_llm
from scout.prompts import PARSE_REQUEST_SYSTEM
from scout.schemas import ParsedRequest
from scout.state import ScoutState

DEFAULT_QUESTIONS: dict[str, str] = {
    "role": "Which role are you hiring for (e.g. software engineer, data analyst, sales manager)?",
    "location": "Which city should the search cover (e.g. Bengaluru, Austin, London)?",
}
FALLBACK_QUESTION = "Could you describe the role and location more specifically (e.g. job title, city)?"
NO_ANSWER = "(no answer)"


def _call_parser(messages: list[BaseMessage]) -> ParsedRequest:
    """Call the LLM to parse the request into a ParsedRequest."""
    return structured_llm(ParsedRequest).invoke(messages)


def _human_text(state: ScoutState) -> str:
    """Build the user message from the raw request and previous Q&A."""
    lines = [f"Hiring request: {state['raw_request']}"]
    qa_log = state.get("qa_log") or []
    if qa_log:
        lines.append("")
        lines.append("Previous questions and answers:")
        for item in qa_log:
            lines.append(f"Q: {item['question']}")
            lines.append(f"A: {item['answer']}")
    return "\n".join(lines)


def parse_request(state: ScoutState) -> dict:
    """Parse the request with the LLM and enforce that role and location are present."""
    settings = get_settings()
    messages = [SystemMessage(PARSE_REQUEST_SYSTEM), HumanMessage(_human_text(state))]
    parsed = _call_parser(messages)

    missing = [name for name in ("role", "location") if not getattr(parsed, name)]
    if missing:
        parsed = parsed.model_copy(update={"is_clear": False})
    if not parsed.is_clear and not parsed.clarifying_questions:
        questions = [DEFAULT_QUESTIONS[name] for name in missing] or [FALLBACK_QUESTION]
        parsed = parsed.model_copy(update={"clarifying_questions": questions})

    result: dict = {"request": parsed}
    rounds = state.get("clarify_rounds", 0)
    if not parsed.is_clear and rounds >= settings.max_clarify_rounds:
        result["warnings"] = [
            f"Request still ambiguous after {rounds} clarification rounds; proceeding with best interpretation."
        ]
    return result


def route_after_parse(state: ScoutState) -> Literal["clarify", "plan_search"]:
    """Go to clarify while the request is unclear and rounds remain."""
    request = state.get("request")
    if request is not None and request.is_clear:
        return "plan_search"
    if state.get("clarify_rounds", 0) >= get_settings().max_clarify_rounds:
        return "plan_search"
    return "clarify"


def clarify(state: ScoutState) -> dict:
    """Pause for user answers to the clarifying questions and log them."""
    questions = state["request"].clarifying_questions
    round_no = state.get("clarify_rounds", 0) + 1
    resume = interrupt({"kind": "clarify", "questions": questions, "round": round_no})

    answers = [resume] if isinstance(resume, str) else list(resume or [])
    qa_log = []
    for i, question in enumerate(questions):
        answer = answers[i] if i < len(answers) else ""
        answer = str(answer).strip() if answer is not None else ""
        qa_log.append({"question": question, "answer": answer or NO_ANSWER})
    return {"qa_log": qa_log, "clarify_rounds": round_no}
