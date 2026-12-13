"""Save a finished run to runs/<timestamp>_<slug>/."""

import json
import re
from datetime import datetime
from pathlib import Path

from scout.config import PROJECT_ROOT
from scout.render import brief_to_markdown

RUNS_DIR = PROJECT_ROOT / "runs"


def _slug(text: str) -> str:
    """Lowercase, hyphen-separated, at most 60 characters."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "brief"


def save_run(result: dict, folder: Path | None = None) -> Path:
    """Write brief.json, brief.md and clarifications.json to folder (default: a new runs/ folder); return it."""
    request = result["request"]
    if folder is None:
        label = " ".join(part for part in (request.role, request.location) if part)
        folder = RUNS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{_slug(label)}"
    folder.mkdir(parents=True, exist_ok=True)
    markdown = brief_to_markdown(result["brief"], request, result.get("stats"))
    (folder / "brief.json").write_text(result["brief"].model_dump_json(indent=2), encoding="utf-8")
    (folder / "brief.md").write_text(markdown, encoding="utf-8")
    clarifications = {"questions_and_answers": result.get("qa_log", [])}
    (folder / "clarifications.json").write_text(json.dumps(clarifications, indent=2), encoding="utf-8")
    return folder
