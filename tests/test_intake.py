"""Tests for the intake nodes and the clarify loop (no real API calls)."""

import logging

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.types import Command

from scout.config import get_settings
from scout.graph import build_graph, make_checkpointer
from scout.nodes import brief, intake, search
from scout.nodes.intake import parse_request, route_after_parse
from scout.schemas import BriefDraft, InsightDraft, ParsedRequest, SearchPlan

CLEAR = ParsedRequest(role="Software Engineer", location="Austin", country_code="us", is_clear=True)
UNCLEAR = ParsedRequest(
    role="Engineer",
    location="Texas",
    country_code="us",
    is_clear=False,
    clarifying_questions=["Which kind of engineer?", "Which city in Texas?"],
)


def fake_writer(messages: list[BaseMessage]) -> BriefDraft:
    """Stand-in for the brief LLM writer."""
    return BriefDraft(
        summary="Test summary.",
        insights=[InsightDraft(fact_key=k, statement="Test insight.") for k in ("demand_volume", "demand_recency", "salary")],
        job_title="Test Title",
        top_skills=[],
        outlook_label="Competitive",
        outlook_reason="Based on demand-side data only.",
    )


def test_route_clear_goes_to_plan_search() -> None:
    assert route_after_parse({"request": CLEAR, "clarify_rounds": 0}) == "plan_search"


def test_route_unclear_goes_to_clarify() -> None:
    assert route_after_parse({"request": UNCLEAR, "clarify_rounds": 0}) == "clarify"


def test_route_rounds_used_up_goes_to_plan_search() -> None:
    rounds = get_settings().max_clarify_rounds
    assert route_after_parse({"request": UNCLEAR, "clarify_rounds": rounds}) == "plan_search"


def test_parse_request_forces_unclear_without_location(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = ParsedRequest(role="Data Analyst", location=None, is_clear=True)
    monkeypatch.setattr(intake, "_call_parser", lambda messages: fake)

    result = parse_request({"raw_request": "Data Analyst", "clarify_rounds": 0})

    assert result["request"].is_clear is False
    assert result["request"].clarifying_questions == [intake.DEFAULT_QUESTIONS["location"]]


def test_parse_request_adds_fallback_question(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = ParsedRequest(role="Engineer", location="Austin", is_clear=False)
    monkeypatch.setattr(intake, "_call_parser", lambda messages: fake)

    result = parse_request({"raw_request": "Engineer, Austin", "clarify_rounds": 0})

    assert result["request"].is_clear is False
    assert result["request"].clarifying_questions == [intake.FALLBACK_QUESTION]


def test_graph_clarify_round_trip(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING)
    responses = iter([UNCLEAR, CLEAR])
    seen: list[list[BaseMessage]] = []

    def fake_parser(messages: list[BaseMessage]) -> ParsedRequest:
        seen.append(messages)
        return next(responses)

    monkeypatch.setattr(intake, "_call_parser", fake_parser)
    plan = SearchPlan(title_variants=["Software Engineer"], location="Austin")
    monkeypatch.setattr(search, "_call_planner", lambda messages: plan)
    monkeypatch.setattr(search, "_call_fetcher", lambda messages: AIMessage(content=""))
    monkeypatch.setattr(brief, "_call_writer", fake_writer)
    graph = build_graph(make_checkpointer())
    config = {"configurable": {"thread_id": "test-1"}}

    first = graph.invoke({"raw_request": "Engineer, Texas", "clarify_rounds": 0}, config)
    assert "__interrupt__" in first
    assert len(first["__interrupt__"][0].value["questions"]) == 2

    final = graph.invoke(Command(resume=["software engineer", "Austin"]), config)
    assert isinstance(final["request"], ParsedRequest)
    assert not any("unregistered type" in record.getMessage() for record in caplog.records)
    assert len(final["qa_log"]) == 2
    assert final["clarify_rounds"] == 1
    assert final["request"].is_clear is True
    assert "Austin" in seen[1][-1].content
