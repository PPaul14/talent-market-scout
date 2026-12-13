"""Minimal web API and page for the scout agent."""

import logging
import uuid
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, Response
from langgraph.types import Command
from pydantic import BaseModel, StringConstraints

from scout.config import get_settings
from scout.graph import build_graph
from scout.output import save_run
from scout.render import brief_to_markdown

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Talent Market Scout")
# One compiled graph for the process, so its MemorySaver keeps paused runs between requests.
graph = build_graph()


class RunRequest(BaseModel):
    """Body of POST /api/runs."""

    request: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
    review_plan: bool = False


class ResumeRequest(BaseModel):
    """Body of POST /api/runs/{thread_id}/resume: answers to questions, or a plan approval/edit."""

    answers: list[str] | dict[str, Any]


def _config(thread_id: str) -> dict:
    """Run config for a thread."""
    return {"configurable": {"thread_id": thread_id}, "max_concurrency": 3}


def _respond(thread_id: str, result: dict) -> dict:
    """API response for a paused or finished run."""
    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        response = {"thread_id": thread_id, "status": "needs_input", "kind": payload["kind"]}
        if payload["kind"] == "plan_review":
            return {**response, "plan": payload["plan"]}
        return {**response, "round": payload["round"], "questions": payload["questions"]}
    return {
        "thread_id": thread_id,
        "status": "done",
        "brief": result["brief"].model_dump(mode="json"),
        "stats": jsonable_encoder(result.get("stats", {})),
        "markdown": brief_to_markdown(result["brief"], result["request"], result.get("stats")),
        "saved_to": str(save_run(result)),
    }


def _run(thread_id: str, graph_input: Any) -> dict:
    """Invoke the graph; any failure becomes a 500 without details for the browser."""
    try:
        return _respond(thread_id, graph.invoke(graph_input, _config(thread_id)))
    except Exception as exc:
        logger.exception("Run %s failed", thread_id)
        raise HTTPException(status_code=500, detail=f"Run failed: {type(exc).__name__}") from None


@app.get("/")
def index() -> FileResponse:
    """The single-page UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    """Service status, LLM provider and which job sources are configured (never keys)."""
    settings = get_settings()
    adzuna = bool(settings.adzuna_enabled and settings.adzuna_app_id and settings.adzuna_app_key)
    jooble = sorted(code.lower() for code, key in settings.jooble_keys.items() if key)
    return {"status": "ok", "llm_provider": settings.llm_provider, "sources": {"adzuna": adzuna, "jooble": jooble}}


@app.post("/api/runs")
def start_run(body: RunRequest) -> dict:
    """Start a run for a hiring request."""
    thread_id = str(uuid.uuid4())
    return _run(thread_id, {"raw_request": body.request, "clarify_rounds": 0, "review_plan": body.review_plan})


@app.post("/api/runs/{thread_id}/resume")
def resume_run(thread_id: str, body: ResumeRequest) -> dict:
    """Answer the clarifying questions, or approve or edit the plan, of a paused run."""
    state = graph.get_state(_config(thread_id))
    if not state.values:
        raise HTTPException(status_code=404, detail="Run not found.")
    if not state.interrupts:
        raise HTTPException(status_code=409, detail="This run is not waiting for answers.")
    expected = dict if state.interrupts[0].value.get("kind") == "plan_review" else list
    if not isinstance(body.answers, expected):
        raise HTTPException(status_code=422, detail="Answers do not match what the run is waiting for.")
    return _run(thread_id, Command(resume=body.answers))


@app.get("/api/runs/{thread_id}/brief.md")
def download_markdown(thread_id: str) -> Response:
    """The finished brief as a Markdown download."""
    state = graph.get_state(_config(thread_id))
    values = state.values
    if not values.get("brief") or state.next:
        raise HTTPException(status_code=404, detail="Brief not found.")
    markdown = brief_to_markdown(values["brief"], values["request"], values.get("stats"))
    return Response(
        content=markdown,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="brief.md"'},
    )
