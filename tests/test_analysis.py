"""Tests for the analysis nodes and the fan-out (no network, no real LLM)."""

import json
from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.types import Send

from scout.config import Settings
from scout.graph import build_graph, make_checkpointer
from scout.nodes import analysis, brief, intake, search
from scout.nodes.analysis import extract_skills, route_after_collect
from scout.schemas import BatchSkills, BriefDraft, InsightDraft, ParsedRequest, Posting, PostingSkills, SearchPlan
from scout.tools import sources
from scout.tools.sources import SourceUnavailable

REQUEST = ParsedRequest(role="Data Analyst", location="Pune", country_code="in", currency="INR", is_clear=True)
PLAN = SearchPlan(title_variants=["Data Analyst"], location="Pune")


def fake_writer(messages: list[BaseMessage]) -> BriefDraft:
    """Stand-in for the brief LLM writer."""
    return BriefDraft(
        summary="Test summary.",
        insights=[InsightDraft(fact_key=k, statement="Test insight.") for k in ("demand_volume", "demand_recency", "salary")],
        job_title="Test Title",
        outlook_label="Competitive",
        outlook_reason="Based on demand-side data only.",
    )


@pytest.fixture(autouse=True)
def test_settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Use default settings, ignoring the local .env."""
    settings = Settings(_env_file=None)
    for module in (analysis, intake, search):
        monkeypatch.setattr(module, "get_settings", lambda: settings)
    return settings


def postings(n: int) -> list[Posting]:
    """n distinct recent Data Analyst postings."""
    created = datetime.now(timezone.utc) - timedelta(days=1)
    return [
        Posting(
            id=f"adzuna-{i}",
            source="adzuna",
            title="Data Analyst",
            company=f"Company {i}",
            location="Pune",
            description="SQL and Excel. " + "x" * 600,
            created=created,
            salary_min=600_000,
            salary_max=800_000,
        )
        for i in range(n)
    ]


def test_router_sends_one_batch_per_batch_size() -> None:
    sends = route_after_collect({"postings": postings(95), "fetch_attempts": 1})

    assert isinstance(sends, list) and len(sends) == 3
    assert all(isinstance(s, Send) and s.node == "extract_skills" for s in sends)
    assert [len(s.arg["batch"]) for s in sends] == [40, 40, 15]
    assert [s.arg["batch_index"] for s in sends] == [0, 1, 2]
    first = sends[0].arg["batch"][0]
    assert set(first) == {"id", "title", "description"}
    assert len(first["description"]) == 500


def test_router_retries_then_aggregates_with_no_postings(test_settings: Settings) -> None:
    assert route_after_collect({"postings": [], "fetch_attempts": 1}) == "fetch_postings"
    exhausted = test_settings.max_fetch_retries + 1
    assert route_after_collect({"postings": [], "fetch_attempts": exhausted}) == "aggregate"


def test_extract_skills_drops_unknown_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    result = BatchSkills(
        items=[PostingSkills(posting_id="p1", skills=["SQL"]), PostingSkills(posting_id="ghost", skills=["Java"])]
    )
    monkeypatch.setattr(analysis, "_call_extractor", lambda messages: result)

    out = extract_skills({"batch": [{"id": "p1", "title": "Data Analyst", "description": ""}], "batch_index": 0})

    assert [item.posting_id for item in out["skill_batches"]] == ["p1"]


def test_extract_skills_failure_returns_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(messages: list[BaseMessage]) -> BatchSkills:
        raise RuntimeError("quota exceeded")

    monkeypatch.setattr(analysis, "_call_extractor", boom)

    out = extract_skills({"batch": [{"id": "p1", "title": "Data Analyst", "description": ""}], "batch_index": 2})

    assert out["skill_batches"] == []
    assert out["warnings"] == ["Skill extraction failed for batch 2; its postings have no skills counted."]


def test_full_graph_with_95_postings(monkeypatch: pytest.MonkeyPatch) -> None:
    extractor_calls: list[int] = []

    def fake_extractor(messages: list[BaseMessage]) -> BatchSkills:
        batch = json.loads(messages[-1].content)["postings"]
        extractor_calls.append(len(batch))
        return BatchSkills(items=[PostingSkills(posting_id=p["id"], skills=["SQL", "ms excel"]) for p in batch])

    def fake_jooble(*args: object, **kwargs: object) -> tuple[list[Posting], int]:
        raise SourceUnavailable("jooble: no API key for country 'in'")

    call = {"name": "search_jobs", "args": {"query": "Data Analyst", "location": "Pune", "country_code": "in"}, "id": "c1"}
    monkeypatch.setattr(intake, "_call_parser", lambda messages: REQUEST)
    monkeypatch.setattr(search, "_call_planner", lambda messages: PLAN)
    monkeypatch.setattr(search, "_call_fetcher", lambda messages: AIMessage(content="", tool_calls=[call]))
    monkeypatch.setattr(sources, "fetch_adzuna", lambda *args, **kwargs: (postings(95), 1200))
    monkeypatch.setattr(sources, "fetch_jooble", fake_jooble)
    monkeypatch.setattr(analysis, "_call_extractor", fake_extractor)
    monkeypatch.setattr(brief, "_call_writer", fake_writer)

    final = build_graph(make_checkpointer()).invoke(
        {"raw_request": "Data Analyst, Pune", "clarify_rounds": 0},
        {"configurable": {"thread_id": "analysis-test"}, "max_concurrency": 3},
    )

    stats = final["stats"]
    assert sorted(extractor_calls) == [15, 40, 40]
    assert stats["demand"]["n_postings"] == 95
    assert stats["market_size"] == {"adzuna": 1200}
    assert stats["skills"][:2] == [
        {"skill": "Excel", "postings": 95, "share": 1.0},
        {"skill": "SQL", "postings": 95, "share": 1.0},
    ]
    assert stats["salary"]["median"] == 700_000
    assert final["brief"].summary == "Test summary."
    assert len(final["brief"].insights) == 3


def test_aggregate_excludes_skills_that_restate_the_role() -> None:
    state = {
        "request": REQUEST,
        "postings": postings(2),
        "skill_batches": [
            PostingSkills(posting_id="adzuna-0", skills=["Data Analysis", "SQL"]),
            PostingSkills(posting_id="adzuna-1", skills=["analytics", "Excel"]),
        ],
        "messages": [],
    }

    out = analysis.aggregate(state)

    assert [s["skill"] for s in out["stats"]["skills"]] == ["Excel", "SQL"]
    assert out["warnings"] == ["Excluded skills that restate the role: Data Analysis"]
