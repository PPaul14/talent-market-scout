"""Tests for the web API (no network, no real LLM)."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, BaseMessage

from scout import output
from scout.config import Settings
from scout.nodes import analysis, brief, intake, search
from scout.schemas import BatchSkills, BriefDraft, InsightDraft, ParsedRequest, Posting, PostingSkills, SearchPlan
from scout.tools import sources
from scout.tools.sources import SourceUnavailable
from scout.web import app as web_app
from scout.web.app import app

UNCLEAR = ParsedRequest(
    role="Analyst",
    location="Karnataka",
    country_code="in",
    currency="INR",
    is_clear=False,
    clarifying_questions=["Which kind of analyst?", "Which city?"],
)
CLEAR = ParsedRequest(role="Data Analyst", location="Bengaluru", country_code="in", currency="INR", is_clear=True)


def fake_parser(messages: list[BaseMessage]) -> ParsedRequest:
    """Unclear until answers are present."""
    return CLEAR if "Previous questions and answers" in messages[-1].content else UNCLEAR


def fake_postings(*args: object, **kwargs: object) -> tuple[list[Posting], int]:
    """30 distinct recent Data Analyst postings."""
    created = datetime.now(timezone.utc) - timedelta(days=1)
    postings = [
        Posting(id=f"adzuna-{i}", source="adzuna", title="Data Analyst", company=f"Company {i}", created=created)
        for i in range(30)
    ]
    return postings, 500


def fake_jooble(*args: object, **kwargs: object) -> tuple[list[Posting], int]:
    """Jooble is not configured."""
    raise SourceUnavailable("jooble: no API key for country 'in'")


def fake_extractor(messages: list[BaseMessage]) -> BatchSkills:
    """Every posting names SQL."""
    return BatchSkills(items=[PostingSkills(posting_id=f"adzuna-{i}", skills=["SQL"]) for i in range(30)])


def fake_writer(messages: list[BaseMessage]) -> BriefDraft:
    """A fixed brief draft."""
    return BriefDraft(
        summary="Steady demand for data analysts.",
        insights=[InsightDraft(fact_key=k, statement="Test insight.") for k in ("demand_volume", "demand_recency")],
        job_title="Data Analyst",
        outlook_label="Competitive",
        outlook_reason="Based on demand-side data only.",
    )


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    """Test client with every LLM and job source call faked and runs saved to tmp_path."""
    settings = Settings(_env_file=None)
    for module in (intake, search, analysis, brief):
        monkeypatch.setattr(module, "get_settings", lambda: settings)
    call = {"name": "search_jobs", "args": {"query": "Data Analyst", "location": "Bengaluru", "country_code": "in"}, "id": "c1"}
    monkeypatch.setattr(intake, "_call_parser", fake_parser)
    monkeypatch.setattr(search, "_call_planner", lambda messages: SearchPlan(title_variants=["Data Analyst"], location="Bengaluru"))
    monkeypatch.setattr(search, "_call_fetcher", lambda messages: AIMessage(content="", tool_calls=[call]))
    monkeypatch.setattr(analysis, "_call_extractor", fake_extractor)
    monkeypatch.setattr(brief, "_call_writer", fake_writer)
    monkeypatch.setattr(sources, "fetch_adzuna", fake_postings)
    monkeypatch.setattr(sources, "fetch_jooble", fake_jooble)
    monkeypatch.setattr(output, "RUNS_DIR", tmp_path / "runs")
    return TestClient(app)


def test_ambiguous_request_then_resume_to_done(client: TestClient, tmp_path: Path) -> None:
    first = client.post("/api/runs", json={"request": "Analyst, Karnataka"})
    assert first.status_code == 200
    body = first.json()
    assert body["status"] == "needs_input"
    assert body["kind"] == "clarify"
    assert body["round"] == 1
    assert body["questions"] == ["Which kind of analyst?", "Which city?"]

    done = client.post(f"/api/runs/{body['thread_id']}/resume", json={"answers": ["Data analyst", "Bengaluru"]})
    assert done.status_code == 200
    result = done.json()
    assert result["status"] == "done"
    assert result["brief"]["summary"] == "Steady demand for data analysts."
    assert result["brief"]["recommendations"]["top_skills"] == ["SQL"]
    assert result["markdown"].startswith("# Talent market brief: Data Analyst, Bengaluru")
    assert Path(result["saved_to"]).parent == tmp_path / "runs"
    assert (Path(result["saved_to"]) / "brief.md").exists()
    assert result["stats"]["demand"]["n_postings"] == 30
    assert result["stats"]["skills"][0] == {"skill": "SQL", "postings": 30, "share": 1.0}
    assert result["stats"]["market_size"] == {"adzuna": 500}

    markdown = client.get(f"/api/runs/{body['thread_id']}/brief.md")
    assert markdown.status_code == 200
    assert markdown.headers["content-type"].startswith("text/markdown")
    assert markdown.text == result["markdown"]


def test_review_plan_flow(client: TestClient) -> None:
    first = client.post("/api/runs", json={"request": "Analyst, Karnataka", "review_plan": True}).json()
    assert first["status"] == "needs_input"
    assert first["kind"] == "clarify"

    second = client.post(f"/api/runs/{first['thread_id']}/resume", json={"answers": ["Data analyst", "Bengaluru"]}).json()
    assert second["status"] == "needs_input"
    assert second["kind"] == "plan_review"
    assert second["plan"]["title_variants"] == ["Data Analyst"]
    assert "questions" not in second

    done = client.post(f"/api/runs/{first['thread_id']}/resume", json={"answers": {"approve": True}}).json()
    assert done["status"] == "done"
    assert done["brief"]["run_notes"]["answers_given"][-1] == "Approved as proposed"


def test_resume_unknown_thread_is_404(client: TestClient) -> None:
    assert client.post("/api/runs/no-such-run/resume", json={"answers": []}).status_code == 404
    assert client.get("/api/runs/no-such-run/brief.md").status_code == 404


def test_resume_finished_run_is_409(client: TestClient) -> None:
    thread_id = client.post("/api/runs", json={"request": "Analyst, Karnataka"}).json()["thread_id"]
    client.post(f"/api/runs/{thread_id}/resume", json={"answers": ["Data analyst", "Bengaluru"]})

    response = client.post(f"/api/runs/{thread_id}/resume", json={"answers": ["again"]})

    assert response.status_code == 409


def test_request_too_long_is_422(client: TestClient) -> None:
    assert client.post("/api/runs", json={"request": "x" * 301}).status_code == 422


def test_run_failure_is_500_without_details(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(messages: list[BaseMessage]) -> ParsedRequest:
        raise RuntimeError("secret-key-123 leaked")

    monkeypatch.setattr(intake, "_call_parser", boom)

    response = client.post("/api/runs", json={"request": "Data Analyst, Bengaluru"})

    assert response.status_code == 500
    assert response.json() == {"detail": "Run failed: RuntimeError"}


def test_index_page(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "Talent Market Scout" in response.text


def test_health_reports_sources_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="groq",
        adzuna_app_id="adzuna-id-secret",
        adzuna_app_key="adzuna-key-secret",
        jooble_keys={"US": "jooble-us-secret", "in": "jooble-in-secret", "gb": ""},
    )
    monkeypatch.setattr(web_app, "get_settings", lambda: settings)

    response = TestClient(app).get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "llm_provider": "groq", "sources": {"adzuna": True, "jooble": ["in", "us"]}}
    assert "secret" not in response.text
