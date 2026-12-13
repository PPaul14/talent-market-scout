"""Tests for the search nodes and the fetch loop (no network, no real LLM)."""

import json
import logging
from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from scout.config import Settings
from scout.graph import build_graph, make_checkpointer
from scout.nodes import analysis, brief, intake, search
from scout.nodes.search import collect_postings, fetch_postings, plan_search
from scout.schemas import BatchSkills, BriefDraft, InsightDraft, ParsedRequest, Posting, SearchPlan
from scout.tools import sources
from scout.tools.sources import SourceUnavailable

REQUEST = ParsedRequest(role="Software Engineer", location="Austin", country_code="us", is_clear=True)
PLAN = SearchPlan(title_variants=["Software Engineer", "Backend Developer"], location="Austin")
RECENT = datetime.now(timezone.utc) - timedelta(days=2)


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


@pytest.fixture(autouse=True)
def test_settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Use default settings, ignoring the local .env."""
    settings = Settings(_env_file=None)
    monkeypatch.setattr(search, "get_settings", lambda: settings)
    monkeypatch.setattr(intake, "get_settings", lambda: settings)
    monkeypatch.setattr(analysis, "get_settings", lambda: settings)
    return settings


def posting(pid: str, title: str = "Software Engineer", company: str = "Acme", **extra: object) -> Posting:
    """Build a recent Adzuna posting."""
    fields = {"created": RECENT, **extra}
    return Posting(id=pid, source="adzuna", title=title, company=company, location="Austin, TX", **fields)


def tool_call(n: int) -> dict:
    """A search_jobs tool call."""
    return {
        "name": "search_jobs",
        "args": {"query": f"Software Engineer {n}", "location": "Austin", "country_code": "us"},
        "id": f"call-{n}",
    }


def test_plan_search_puts_role_first_and_caps_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    llm_plan = SearchPlan(
        title_variants=["Backend Developer", "Python Engineer", "API Developer", "Platform Engineer"],
        location="Austin",
    )
    monkeypatch.setattr(search, "_call_planner", lambda messages: llm_plan)

    result = plan_search({"request": REQUEST})

    assert result["plan"].title_variants == ["Software Engineer", "Backend Developer", "Python Engineer"]
    assert result["fetch_attempts"] == 0


def test_fetch_postings_caps_tool_calls(monkeypatch: pytest.MonkeyPatch, test_settings: Settings) -> None:
    ai = AIMessage(content="", tool_calls=[tool_call(n) for n in range(5)])
    monkeypatch.setattr(search, "_call_fetcher", lambda messages: ai)

    result = fetch_postings({"request": REQUEST, "plan": PLAN, "fetch_attempts": 0})

    assert len(result["messages"][0].tool_calls) == test_settings.max_searches_per_attempt


def test_collect_postings_dedupes_filters_and_counts() -> None:
    existing = posting("adzuna-1")
    artifact = [
        posting("adzuna-1").model_dump(mode="json"),  # same id
        {**posting("jooble-9").model_dump(mode="json"), "source": "jooble", "location": "austin tx"},  # same title+company+location
        posting("adzuna-2", title="Senior Backend Developer", company="Globex").model_dump(mode="json"),
        posting("adzuna-3", company="Old Co", created=RECENT - timedelta(days=60)).model_dump(mode="json"),
        posting("adzuna-4", title="Senior Accountant", company="Initech").model_dump(mode="json"),
        posting("adzuna-5", company="No Date Inc", created=None).model_dump(mode="json"),
    ]
    content = json.dumps({"errors": ["jooble: no API key for country 'us'"]})
    state = {
        "request": REQUEST,
        "plan": PLAN,
        "postings": [existing],
        "fetch_attempts": 0,
        "messages": [
            AIMessage(content="", tool_calls=[tool_call(1)]),
            ToolMessage(content=content, artifact=artifact, tool_call_id="call-1"),
        ],
    }

    result = collect_postings(state)

    assert [p.id for p in result["postings"]] == ["adzuna-1", "adzuna-2", "adzuna-5"]
    assert result["fetch_attempts"] == 1
    assert "Dropped 1 postings older than 30 days" in result["warnings"]
    assert "Dropped 1 postings with unrelated titles" in result["warnings"]
    assert "jooble: no API key for country 'us'" in result["warnings"]


def run_graph(monkeypatch: pytest.MonkeyPatch, batches: list[int]) -> dict:
    """Run the full graph; attempt n's search returns batches[n] (last value repeats) postings."""
    attempts = {"n": 0}

    def fake_fetcher(messages: list[BaseMessage]) -> AIMessage:
        attempts["n"] += 1
        return AIMessage(content="", tool_calls=[tool_call(attempts["n"])])

    def fake_adzuna(query: str, location: str, country_code: str, max_days_old: int, page: int = 1) -> tuple[list[Posting], int]:
        n = attempts["n"]
        count = batches[min(n, len(batches)) - 1]
        return [posting(f"adzuna-{n}-{i}", company=f"Company {n}-{i}") for i in range(count)], 500

    def fake_jooble(query: str, location: str, country_code: str, page: int = 1) -> tuple[list[Posting], int]:
        raise SourceUnavailable("jooble: no API key for country 'us'")

    monkeypatch.setattr(intake, "_call_parser", lambda messages: REQUEST)
    monkeypatch.setattr(search, "_call_planner", lambda messages: PLAN)
    monkeypatch.setattr(search, "_call_fetcher", fake_fetcher)
    monkeypatch.setattr(sources, "fetch_adzuna", fake_adzuna)
    monkeypatch.setattr(sources, "fetch_jooble", fake_jooble)
    monkeypatch.setattr(analysis, "_call_extractor", lambda messages: BatchSkills(items=[]))
    monkeypatch.setattr(brief, "_call_writer", fake_writer)

    graph = build_graph(make_checkpointer())
    return graph.invoke(
        {"raw_request": "Software Engineer, Austin", "clarify_rounds": 0},
        {"configurable": {"thread_id": "search-test"}},
    )


def test_graph_refetches_until_enough_postings(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING)

    final = run_graph(monkeypatch, [10, 30])

    assert final["fetch_attempts"] == 2
    assert len(final["postings"]) >= 25
    assert all(isinstance(p, Posting) for p in final["postings"])
    assert not any("limited data" in w for w in final["warnings"])
    assert not any("unregistered type" in r.getMessage() for r in caplog.records)


def test_graph_gives_up_with_limited_data_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    final = run_graph(monkeypatch, [5])

    assert final["fetch_attempts"] == 3
    assert len(final["postings"]) < 25
    assert any("brief is based on limited data" in w for w in final["warnings"])


def test_collect_postings_uses_largest_max_days_old_of_current_attempt() -> None:
    call = tool_call(1)
    call["args"]["max_days_old"] = 90
    old = posting("adzuna-old", company="Old Co", created=RECENT - timedelta(days=60))
    state = {
        "request": REQUEST,
        "plan": PLAN,
        "postings": [],
        "fetch_attempts": 0,
        "messages": [
            AIMessage(content="", tool_calls=[call]),
            ToolMessage(content="{}", artifact=[old.model_dump(mode="json")], tool_call_id="call-1"),
        ],
    }

    result = collect_postings(state)

    assert [p.id for p in result["postings"]] == ["adzuna-old"]
