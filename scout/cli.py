"""Command-line entry point: python -m scout.cli "Engineer, Texas" [--review-plan] [--debug] [--save-to PATH]."""

import argparse
import json
import sys
import uuid
from pathlib import Path

from langgraph.types import Command

from scout.graph import build_graph
from scout.output import save_run
from scout.render import brief_to_markdown


def _ask_clarify(payload: dict) -> list[str]:
    """Print the clarifying questions and read one answer per question."""
    print(f"\nClarification round {payload['round']}:")
    answers = []
    for i, question in enumerate(payload["questions"], start=1):
        print(f"  {i}. {question}")
        answers.append(input("     > "))
    return answers


def _ask_plan_review(payload: dict) -> dict:
    """Print the plan and read optional edits; all blank means approve."""
    print("\nProposed search plan:")
    print(json.dumps(payload["plan"], indent=2))
    titles = input("Title variants (comma-separated) [Enter = keep]: ").strip()
    location = input("Location [Enter = keep]: ").strip()
    days = input("Max days old [Enter = keep]: ").strip()
    edits: dict = {}
    if titles:
        edits["title_variants"] = [t.strip() for t in titles.split(",") if t.strip()]
    if location:
        edits["location"] = location
    if days:
        edits["max_days_old"] = days
    return edits or {"approve": True}


def main(argv: list[str]) -> None:
    """Run the graph on a hiring request, prompting for clarifying answers."""
    parser = argparse.ArgumentParser(prog="python -m scout.cli")
    parser.add_argument("request", nargs="+", help='Hiring request, e.g. "Data Analyst, Pune"')
    parser.add_argument("--review-plan", action="store_true", help="Approve or edit the search plan before searching.")
    parser.add_argument("--debug", action="store_true", help="Also print the search plan and stats.")
    parser.add_argument("--save-to", type=Path, metavar="PATH", help="Folder for the run files (default: a new runs/ folder).")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    graph = build_graph()
    # max_concurrency caps parallel skill-extraction batches (Gemini free tier: 15 requests/minute).
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "max_concurrency": 3}
    graph_input = {"raw_request": " ".join(args.request), "clarify_rounds": 0, "review_plan": args.review_plan}
    result = graph.invoke(graph_input, config)

    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        answer = _ask_plan_review(payload) if payload.get("kind") == "plan_review" else _ask_clarify(payload)
        result = graph.invoke(Command(resume=answer), config)

    if args.debug:
        plan = result.get("plan")
        print("\nPlan:")
        print(plan.model_dump_json(indent=2) if plan else "null")
        print("\nStats:")
        print(json.dumps(result.get("stats", {}), indent=2, default=str))

    markdown = brief_to_markdown(result["brief"], result["request"], result.get("stats"))
    folder = save_run(result, args.save_to)
    print()
    print(markdown)
    print(f"Saved to: {folder}")


if __name__ == "__main__":
    main(sys.argv[1:])
