"""Tests for the job source clients and the search_jobs tool (no network)."""

import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from scout.config import Settings
from scout.tools import http_cache, sources
from scout.tools.search import search_jobs
from scout.tools.sources import SourceUnavailable, fetch_adzuna, fetch_jooble

FIXTURES = Path(__file__).parent / "fixtures"
ADZUNA = json.loads((FIXTURES / "adzuna_sample.json").read_text(encoding="utf-8"))
JOOBLE = json.loads((FIXTURES / "jooble_sample.json").read_text(encoding="utf-8"))

Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Use test settings and a temporary cache directory."""
    settings = Settings(
        _env_file=None,
        adzuna_app_id="test-id",
        adzuna_app_key="test-key",
        jooble_api_key="test-jooble-key",
    )
    monkeypatch.setattr(sources, "get_settings", lambda: settings)
    monkeypatch.setattr(http_cache, "CACHE_DIR", tmp_path / "http")


def use_transport(monkeypatch: pytest.MonkeyPatch, handler: Handler) -> list[httpx.Request]:
    """Route all HTTP calls to handler and return the list of requests made."""
    calls: list[httpx.Request] = []

    def recording(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return handler(request)

    monkeypatch.setattr(sources, "_client", lambda: httpx.Client(transport=httpx.MockTransport(recording)))
    return calls


def by_host(request: httpx.Request) -> httpx.Response:
    """Return the matching fixture for each API host."""
    return httpx.Response(200, json=ADZUNA if "adzuna" in request.url.host else JOOBLE)


def test_adzuna_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = use_transport(monkeypatch, by_host)

    postings, total = fetch_adzuna("python developer", "Bengaluru", "IN", 30)

    assert total == 1234
    assert calls[0].url.path == "/v1/api/jobs/in/search/1"
    first, predicted, no_salary = postings
    assert first.id == "adzuna-5001"
    assert first.company == "Acme Tech"
    assert first.location == "Bengaluru, Karnataka"
    assert first.salary_min == 1200000 and first.salary_max == 1800000
    assert first.salary_is_predicted is False
    assert first.created == datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    assert first.url == "https://www.adzuna.in/details/5001"
    assert predicted.salary_is_predicted is True
    assert no_salary.salary_min is None and no_salary.salary_max is None
    assert no_salary.company is None


def test_jooble_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = use_transport(monkeypatch, by_host)

    postings, total = fetch_jooble("python developer", "Bengaluru")

    assert total == 87
    assert json.loads(calls[0].content)["ResultOnPage"] == 50
    with_salary, no_salary, no_company = postings
    assert with_salary.id == "jooble--7395012345678901234"
    assert with_salary.salary_text == "₹12,00,000 - ₹18,00,000 a year"
    assert with_salary.description == "Python backend role with Kafka & Redis."
    assert with_salary.created == datetime(2026, 12, 4, 8, 30, tzinfo=timezone.utc)
    assert no_salary.salary_text is None
    assert no_salary.description == "Work on microservices."
    assert no_company.company is None
    assert no_company.url == "https://jooble.org/desc/3333"


def test_missing_fields_do_not_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    use_transport(monkeypatch, lambda request: httpx.Response(200, json={"jobs": [{}], "results": [{}]}))

    adzuna, adzuna_total = fetch_adzuna("x", "y", "in", 30)
    jooble, jooble_total = fetch_jooble("x", "y")

    assert adzuna[0].title == "" and adzuna[0].created is None and adzuna_total == 0
    assert jooble[0].salary_text is None and jooble_total == 0


def test_http_401_raises_source_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = use_transport(monkeypatch, lambda request: httpx.Response(401))

    with pytest.raises(SourceUnavailable):
        fetch_jooble("python developer", "Bengaluru")
    assert len(calls) == 1


def test_unsupported_country_makes_no_http_call(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = use_transport(monkeypatch, by_host)

    with pytest.raises(SourceUnavailable):
        fetch_adzuna("python developer", "Dubai", "ae", 30)
    assert calls == []


def test_search_jobs_keeps_jooble_when_adzuna_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403) if "adzuna" in request.url.host else httpx.Response(200, json=JOOBLE)

    use_transport(monkeypatch, handler)

    message = search_jobs.invoke(
        {
            "type": "tool_call",
            "id": "call-1",
            "name": "search_jobs",
            "args": {"query": "python developer", "location": "Bengaluru", "country_code": "in"},
        }
    )
    content = json.loads(message.content)

    assert content["returned_per_source"] == {"adzuna": 0, "jooble": 3}
    assert content["total_available_per_source"] == {"jooble": 87}
    assert len(content["errors"]) == 1 and content["errors"][0].startswith("adzuna")
    assert "test-key" not in message.content
    assert len(message.artifact) == 3
    assert all(p["source"] == "jooble" for p in message.artifact)
