"""LangChain tool that searches job postings across sources."""

import json
import sys
from collections.abc import Callable

from langchain_core.tools import tool

from scout.schemas import Posting
from scout.tools.sources import fetch_adzuna, fetch_jooble


@tool(response_format="content_and_artifact")
def search_jobs(query: str, location: str, country_code: str, max_days_old: int = 30) -> tuple[str, list[dict]]:
    """Search live job postings for one job title in one location. Call once per title variant. Use a broader location (e.g. the state or country) to get more results."""
    fetchers: dict[str, Callable[[], tuple[list[Posting], int]]] = {
        "adzuna": lambda: fetch_adzuna(query, location, country_code, max_days_old),
        "jooble": lambda: fetch_jooble(query, location, country_code),
    }
    postings: list[Posting] = []
    returned: dict[str, int] = {}
    totals: dict[str, int] = {}
    errors: list[str] = []

    for source, fetch in fetchers.items():
        try:
            found, total = fetch()
        except Exception as exc:  # one source failing must not stop the other
            returned[source] = 0
            errors.append(str(exc) or f"{source}: {type(exc).__name__}")
            continue
        postings.extend(found)
        returned[source] = len(found)
        totals[source] = total

    content = json.dumps(
        {
            "query": query,
            "location": location,
            "returned_per_source": returned,
            "total_available_per_source": totals,
            "errors": errors,
            "sample_titles": [p.title for p in postings[:5]],
        }
    )
    return content, [p.model_dump(mode="json") for p in postings]


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print('Usage: python -m scout.tools.search "<query>" "<location>" <country_code>')
        raise SystemExit(2)
    print(search_jobs.invoke({"query": sys.argv[1], "location": sys.argv[2], "country_code": sys.argv[3]}))
