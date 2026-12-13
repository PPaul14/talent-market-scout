"""Tests for the optional plan review pause (no network, no real LLM)."""

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.types import Command

from scout import output
from scout.config import Settings
from scout.graph import build_graph
from scout.nodes import analysis, brief, intake, review, search
from scout.nodes.review import review_plan
from scout.schemas import MarketBrief, SearchPlan
from scout.tools import sources
from tests.test_web import fake_extractor, fake_jooble, fake_parser, fake_postings, fake_writer

PLAN = SearchPlan(title_variants=["Data Analyst", "Analytics Associate"], location="Bengaluru", max_days_old=30)


def run_review(monkeypatch: pytest.MonkeyPatch, resume: object) -> dict:
    """Run review_plan with interrupt() returning the given resume value."""
    monkeypatch.setattr(review, "interrupt", lambda payload: resume)
    return review_plan({"plan": PLAN, "review_plan": True})


def test_disabled_does_not_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(payload: dict) -> None:
        raise AssertionError("interrupt called")

    monkeypatch.setattr(review, "interrupt", fail)
    assert review_plan({"plan": PLAN}) == {}
    assert review_plan({"plan": PLAN, "review_plan": False}) == {}


def test_approve_keeps_plan_and_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    result = run_review(monkeypatch, {"approve": True})

    assert "plan" not in result
    assert result["qa_log"] == [{"question": "Review the search plan", "answer": "Approved as proposed"}]


def test_edit_updates_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    result = run_review(monkeypatch, {"title_variants": ["BI Analyst", " "], "location": "Karnataka"})

    assert result["plan"].title_variants == ["BI Analyst"]
    assert result["plan"].location == "Karnataka"
    assert result["plan"].max_days_old == 30
    assert result["qa_log"][0]["answer"] == "Edited: titles -> BI Analyst; location -> Karnataka"


@pytest.mark.parametrize("edit", [{"title_variants": []}, {"max_days_old": 200}, {"location": "  "}])
def test_invalid_edit_keeps_plan_with_warning(monkeypatch: pytest.MonkeyPatch, edit: dict) -> None:
    result = run_review(monkeypatch, edit)

    assert "plan" not in result
    assert len(result["warnings"]) == 1
    assert result["warnings"][0].startswith("Plan edit rejected (")
    assert result["warnings"][0].endswith("); using the proposed plan.")


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    """Fake every LLM and source call; returns the fetcher prompts it receives."""
    settings = Settings(_env_file=None)
    for module in (intake, search, analysis, brief):
        monkeypatch.setattr(module, "get_settings", lambda: settings)
    prompts: list[str] = []

    def fake_fetcher(messages: list[BaseMessage]) -> AIMessage:
        prompts.append(messages[-1].content)
        args = {"query": "Data Analyst", "location": "Bengaluru", "country_code": "in"}
        return AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": args, "id": f"c{len(prompts)}"}])

    monkeypatch.setattr(intake, "_call_parser", fake_parser)
    monkeypatch.setattr(search, "_call_planner", lambda messages: PLAN)
    monkeypatch.setattr(search, "_call_fetcher", fake_fetcher)
    monkeypatch.setattr(analysis, "_call_extractor", fake_extractor)
    monkeypatch.setattr(brief, "_call_writer", fake_writer)
    monkeypatch.setattr(sources, "fetch_adzuna", fake_postings)
    monkeypatch.setattr(sources, "fetch_jooble", fake_jooble)
    monkeypatch.setattr(output, "RUNS_DIR", tmp_path / "runs")
    return prompts


def test_graph_with_clarify_and_plan_review(fakes: list[str]) -> None:
    graph = build_graph()
    config = {"configurable": {"thread_id": "both-pauses"}}

    first = graph.invoke({"raw_request": "Analyst, Karnataka", "clarify_rounds": 0, "review_plan": True}, config)
    assert first["__interrupt__"][0].value["kind"] == "clarify"

    second = graph.invoke(Command(resume=["Data analyst", "Bengaluru"]), config)
    payload = second["__interrupt__"][0].value
    assert payload["kind"] == "plan_review"
    assert payload["plan"]["location"] == "Bengaluru"
    assert fakes == []  # nothing fetched before the plan is reviewed

    final = graph.invoke(Command(resume={"location": "Karnataka"}), config)

    assert "__interrupt__" not in final
    assert final["plan"].location == "Karnataka"
    assert '"location":"Karnataka"' in fakes[0]
    assert isinstance(final["brief"], MarketBrief)
    assert "Review the search plan" in final["brief"].run_notes.questions_asked
