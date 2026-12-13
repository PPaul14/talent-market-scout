"""Demand statistics: volume, sources, recency, employers and market size."""

import json
import re
from collections import Counter
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone

from scout.schemas import Posting

TOP_EMPLOYERS = 10
_ELLIPSIS = re.compile(r"(?:\.{3}|…)$")


def clean_company(name: str) -> str:
    """Collapse spaces and strip a truncation ellipsis plus a 1-2 character word fragment before it."""
    name = " ".join(name.split())
    match = _ELLIPSIS.search(name)
    if not match:
        return name
    base = name[: match.start()]
    if base and not base[-1].isspace():
        head, _, fragment = base.rpartition(" ")
        if head and len(fragment) <= 2:
            base = head
    return base.rstrip(" -,&|")


def _age_days(posting: Posting, now: datetime) -> float | None:
    """Days since the posting was created, or None if unknown."""
    if posting.created is None:
        return None
    created = posting.created if posting.created.tzinfo else posting.created.replace(tzinfo=timezone.utc)
    return (now - created) / timedelta(days=1)


def demand_stats(postings: Iterable[Posting], now: datetime) -> dict:
    """Counts per source, recency buckets (cumulative: last 7 is inside last 14) and top employers."""
    postings = list(postings)
    ages = [_age_days(p, now) for p in postings]
    recency = {
        "last_7_days": sum(1 for a in ages if a is not None and a <= 7),
        "last_14_days": sum(1 for a in ages if a is not None and a <= 14),
        "last_30_days": sum(1 for a in ages if a is not None and a <= 30),
        "older_or_unknown": sum(1 for a in ages if a is None or a > 30),
    }

    display: dict[str, str] = {}
    employers: Counter[str] = Counter()
    for posting in postings:
        name = clean_company(posting.company or "")
        if not name:
            continue
        key = name.casefold()
        display.setdefault(key, name)
        employers[key] += 1
    top = sorted(employers.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_EMPLOYERS]

    return {
        "n_postings": len(postings),
        "per_source": dict(Counter(p.source for p in postings)),
        "recency": recency,
        "top_employers": [{"company": display[key], "postings": n} for key, n in top],
    }


def market_size(tool_contents: Iterable[str]) -> dict[str, int]:
    """Largest total_available per source across search_jobs results."""
    sizes: dict[str, int] = {}
    for content in tool_contents:
        try:
            totals = json.loads(content).get("total_available_per_source", {})
        except (TypeError, ValueError, AttributeError):
            continue
        for source, total in totals.items():
            sizes[source] = max(sizes.get(source, 0), int(total))
    return sizes
