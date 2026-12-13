"""Command-line entry point: python -m scout.cli "Engineer, Texas" [--debug]."""

import argparse
import json
import re
import sys
import uuid
from datetime import datetime
from pathlib import Path

from langgraph.types import Command

from scout.config import PROJECT_ROOT
from scout.graph import build_graph
from scout.render import brief_to_markdown

RUNS_DIR = PROJECT_ROOT / "runs"


def _slug(text: str) -> str:
    """Lowercase, hyphen-separated, at most 60 characters."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "brief"


def save_run(result: dict, markdown: str) -> Path:
    """Write brief.json, brief.md and clarifications.json to a new runs/ folder."""
    request = result["request"]
    label = " ".join(part for part in (request.role, request.location) if part)
    name = f"{datetime.now():%Y%m%d-%H%M%S}_{_slug(label)}"
    folder = RUNS_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "brief.json").write_text(result["brief"].model_dump_json(indent=2), encoding="utf-8")
    (folder / "brief.md").write_text(markdown, encoding="utf-8")
    clarifications = {"questions_and_answers": result.get("qa_log", [])}
    (folder / "clarifications.json").write_text(json.dumps(clarifications, indent=2), encoding="utf-8")
    return folder


def main(argv: list[str]) -> None:
    """Run the graph on a hiring request, prompting for clarifying answers."""
    parser = argparse.ArgumentParser(prog="python -m scout.cli")
    parser.add_argument("request", nargs="+", help='Hiring request, e.g. "Data Analyst, Pune"')
    parser.add_argument("--debug", action="store_true", help="Also print the search plan and stats.")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    graph = build_graph()
    # max_concurrency caps parallel skill-extraction batches (Gemini free tier: 15 requests/minute).
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "max_concurrency": 3}
    result = graph.invoke({"raw_request": " ".join(args.request), "clarify_rounds": 0}, config)

    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print(f"\nClarification round {payload['round']}:")
        answers = []
        for i, question in enumerate(payload["questions"], start=1):
            print(f"  {i}. {question}")
            answers.append(input("     > "))
        result = graph.invoke(Command(resume=answers), config)

    if args.debug:
        plan = result.get("plan")
        print("\nPlan:")
        print(plan.model_dump_json(indent=2) if plan else "null")
        print("\nStats:")
        print(json.dumps(result.get("stats", {}), indent=2, default=str))

    markdown = brief_to_markdown(result["brief"], result["request"], result.get("stats"))
    folder = save_run(result, markdown)
    print()
    print(markdown)
    print(f"Saved to: {folder}")


if __name__ == "__main__":
    main(sys.argv[1:])
