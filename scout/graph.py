"""LangGraph wiring for the scout agent."""

import inspect

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel

from scout import schemas
from scout.nodes.analysis import aggregate, extract_skills, route_after_collect
from scout.nodes.brief import write_brief
from scout.nodes.intake import clarify, parse_request, route_after_parse
from scout.nodes.review import review_plan
from scout.nodes.search import collect_postings, fetch_postings, plan_search, route_after_fetch
from scout.state import ScoutState
from scout.tools.search import search_jobs


def make_checkpointer() -> MemorySaver:
    """Return a MemorySaver whose serializer allows every model in scout.schemas."""
    allowed = [
        (cls.__module__, name)
        for name, cls in inspect.getmembers(schemas, inspect.isclass)
        if issubclass(cls, BaseModel) and cls.__module__ == schemas.__name__
    ]
    return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    """Build and compile the scout graph."""
    builder = StateGraph(ScoutState)
    builder.add_node("parse_request", parse_request)
    builder.add_node("clarify", clarify)
    builder.add_node("plan_search", plan_search)
    builder.add_node("review_plan", review_plan)
    builder.add_node("fetch_postings", fetch_postings)
    builder.add_node("tools", ToolNode([search_jobs]))
    builder.add_node("collect_postings", collect_postings)
    builder.add_node("extract_skills", extract_skills)
    builder.add_node("aggregate", aggregate)
    builder.add_node("write_brief", write_brief)

    builder.add_edge(START, "parse_request")
    builder.add_conditional_edges(
        "parse_request",
        route_after_parse,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify", "parse_request")
    builder.add_edge("plan_search", "review_plan")
    builder.add_edge("review_plan", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {"tools": "tools", "collect_postings": "collect_postings"},
    )
    builder.add_edge("tools", "collect_postings")
    builder.add_conditional_edges(
        "collect_postings",
        route_after_collect,
        {"fetch_postings": "fetch_postings", "extract_skills": "extract_skills", "aggregate": "aggregate"},
    )
    builder.add_edge("extract_skills", "aggregate")
    builder.add_edge("aggregate", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(checkpointer=checkpointer or make_checkpointer())


if __name__ == "__main__":
    print(build_graph().get_graph().draw_mermaid())
