"""Command-line entry point: python -m scout.cli "Engineer, Texas"."""

import json
import sys
import uuid

from langgraph.types import Command

from scout.graph import build_graph


def main(argv: list[str]) -> None:
    """Run the graph on a hiring request, prompting for clarifying answers."""
    if not argv:
        print('Usage: python -m scout.cli "<hiring request>"')
        raise SystemExit(2)

    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke({"raw_request": " ".join(argv), "clarify_rounds": 0}, config)

    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print(f"\nClarification round {payload['round']}:")
        answers = []
        for i, question in enumerate(payload["questions"], start=1):
            print(f"  {i}. {question}")
            answers.append(input("     > "))
        result = graph.invoke(Command(resume=answers), config)

    print("\nRequest:")
    print(result["request"].model_dump_json(indent=2))
    print("\nQ&A log:")
    print(json.dumps(result.get("qa_log", []), indent=2))
    print("\nWarnings:")
    print(json.dumps(result.get("warnings", []), indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
