"""Clients for the Adzuna and Jooble job search APIs."""

import html
import logging
import re
from datetime import datetime, timezone
from typing import Any

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from scout.config import get_settings
from scout.schemas import Posting
from scout.tools import http_cache

# httpx logs full request URLs, which contain API keys.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs"
ADZUNA_COUNTRIES: frozenset[str] = frozenset(
    {"gb", "us", "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "in", "it", "mx", "nl", "nz", "pl", "sg", "za"}
)
RESULTS_PER_PAGE = 50
TIMEOUT_SECONDS = 15.0


class SourceUnavailable(Exception):
    """Source cannot be used: disabled, missing keys, unsupported country, auth or quota error."""


class RetryableStatus(Exception):
    """HTTP 429 or 5xx response."""


class SourceHTTPError(Exception):
    """Any other non-success HTTP response."""


def _client() -> httpx.Client:
    """Return the HTTP client used for all requests."""
    return httpx.Client(timeout=TIMEOUT_SECONDS)


def _is_retryable(exc: BaseException) -> bool:
    """True for timeouts, connection errors, HTTP 429 and 5xx."""
    return isinstance(exc, (httpx.TimeoutException, httpx.NetworkError, RetryableStatus))


@retry(
    retry=retry_if_exception(_is_retryable),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, max=8),
    reraise=True,
)
def _request(source: str, method: str, url: str, **kwargs: Any) -> Any:
    """Send a request and return parsed JSON; errors never include the URL."""
    with _client() as client:
        response = client.request(method, url, **kwargs)
    status = response.status_code
    if status in (401, 403):
        raise SourceUnavailable(f"{source}: authentication failed (HTTP {status})")
    if status == 429 or status >= 500:
        raise RetryableStatus(f"{source}: HTTP {status}")
    if status >= 400:
        raise SourceHTTPError(f"{source}: HTTP {status}")
    return response.json()


def _parse_datetime(value: Any) -> datetime | None:
    """Parse an ISO datetime as UTC-aware; return None if missing or invalid."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = re.sub(r"(\.\d{6})\d+", r"\1", value.strip())
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _clean_text(text: str) -> str:
    """Decode HTML entities (with or without ";"), strip tags and collapse whitespace."""
    untagged = re.sub(r"<[^>]+>", " ", html.unescape(text))
    return re.sub(r" ([.,;:!?])", r"\1", " ".join(untagged.split()))


def _number(value: Any) -> float | None:
    """Return value as float, or None."""
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _map_adzuna(job: dict[str, Any]) -> Posting:
    """Map one Adzuna result to a Posting."""
    return Posting(
        id=f"adzuna-{job.get('id', '')}",
        source="adzuna",
        title=_clean_text(job.get("title") or ""),
        company=(job.get("company") or {}).get("display_name") or None,
        location=(job.get("location") or {}).get("display_name") or None,
        description=job.get("description") or "",
        created=_parse_datetime(job.get("created")),
        salary_min=_number(job.get("salary_min")),
        salary_max=_number(job.get("salary_max")),
        salary_is_predicted=str(job.get("salary_is_predicted")) == "1",
        url=job.get("redirect_url") or None,
    )


def _map_jooble(job: dict[str, Any]) -> Posting:
    """Map one Jooble job to a Posting."""
    return Posting(
        id=f"jooble-{job.get('id', '')}",
        source="jooble",
        title=_clean_text(job.get("title") or ""),
        company=job.get("company") or None,
        location=job.get("location") or None,
        description=_clean_text(job.get("snippet") or ""),
        created=_parse_datetime(job.get("updated")),
        salary_text=(job.get("salary") or "").strip() or None,
        url=job.get("link") or None,
    )


def fetch_adzuna(
    query: str, location: str, country_code: str, max_days_old: int, page: int = 1
) -> tuple[list[Posting], int]:
    """Fetch one page of Adzuna postings; return (postings, total available)."""
    settings = get_settings()
    country = country_code.lower()
    if not settings.adzuna_enabled:
        raise SourceUnavailable("adzuna: disabled (ADZUNA_ENABLED=false)")
    if not settings.adzuna_app_id or not settings.adzuna_app_key:
        raise SourceUnavailable("adzuna: ADZUNA_APP_ID or ADZUNA_APP_KEY is not set")
    if country not in ADZUNA_COUNTRIES:
        raise SourceUnavailable(f"adzuna: country '{country}' is not supported")

    params = {"what": query, "where": location, "max_days_old": max_days_old, "results_per_page": RESULTS_PER_PAGE}
    key = http_cache.cache_key("adzuna", {**params, "country": country, "page": page})
    data = http_cache.get(key)
    if data is None:
        auth = {"app_id": settings.adzuna_app_id, "app_key": settings.adzuna_app_key}
        data = _request("adzuna", "GET", f"{ADZUNA_URL}/{country}/search/{page}", params={**auth, **params})
        http_cache.set(key, data)

    postings = [_map_adzuna(job) for job in data.get("results") or []]
    return postings, int(data.get("count") or 0)


def jooble_host(country_code: str) -> str:
    """Return the Jooble API host for a country site."""
    country = country_code.lower()
    return "jooble.org" if country == "us" else f"{country}.jooble.org"


def fetch_jooble(query: str, location: str, country_code: str, page: int = 1) -> tuple[list[Posting], int]:
    """Fetch one page of Jooble postings from the country's site; return (postings, total available)."""
    country = country_code.lower()
    api_keys = {code.lower(): value for code, value in get_settings().jooble_keys.items()}
    api_key = api_keys.get(country)
    if not api_key:
        raise SourceUnavailable(f"jooble: no API key for country '{country}'")

    body = {"keywords": query, "location": location, "page": page, "ResultOnPage": RESULTS_PER_PAGE}
    key = http_cache.cache_key("jooble", {**body, "country": country})
    data = http_cache.get(key)
    if data is None:
        data = _request("jooble", "POST", f"https://{jooble_host(country)}/api/{api_key}", json=body)
        http_cache.set(key, data)

    postings = [_map_jooble(job) for job in data.get("jobs") or []]
    return postings, int(data.get("totalCount") or 0)
