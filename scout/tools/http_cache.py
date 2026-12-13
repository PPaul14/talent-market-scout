"""Small disk cache for raw job API JSON responses."""

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from scout.config import PROJECT_ROOT, get_settings

CACHE_DIR: Path = PROJECT_ROOT / ".cache" / "http"


def cache_key(source: str, params: dict[str, Any]) -> str:
    """Return a sha256 key for a source and its request params; never pass keys or secrets."""
    payload = json.dumps([source, sorted(params.items())], default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get(key: str) -> Any | None:
    """Return cached JSON for key, or None if missing, expired or unreadable."""
    path = CACHE_DIR / f"{key}.json"
    if not path.exists():
        return None
    if time.time() - path.stat().st_mtime > get_settings().cache_ttl_hours * 3600:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def set(key: str, data: Any) -> None:
    """Store JSON data under key."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / f"{key}.json").write_text(json.dumps(data), encoding="utf-8")
