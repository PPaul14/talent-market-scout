# Talent Market Scout — design write-up

## Architecture

The agent is a LangGraph `StateGraph` over a typed state (`ScoutState`, a `TypedDict`) whose values are validated Pydantic models. The flow is: `parse_request` → (clear?) → `clarify` → `plan_search` → `fetch_postings` → `tools` → `collect_postings` → (enough?) → `extract_skills` ×N → `aggregate` → `write_brief`.

The guiding rule is **the LLM handles language, code handles numbers**. The model parses the request, plans title variants, decides which `search_jobs` tool calls to make, extracts skills from posting text and writes sentences. Every figure in the brief — counts, recency, salary median and middle 50%, skill shares, confidence tags — is computed in plain Python in `aggregate` and `build_facts`, so each number traces back to specific postings.

State fields have explicit reducers: most fields are replaced, while `qa_log`, `warnings` and `skill_batches` use `operator.add`. That matters for `skill_batches`, because skill extraction fans out with the `Send` API (one task per batch of 40 postings, `max_concurrency=3` to stay within free-tier rate limits), and parallel writes must be appended rather than overwrite each other. `postings` is deliberately replaced, because `collect_postings` needs the full list to deduplicate.

The two routing decisions are conditional edges: `route_after_parse` (clarify or continue) and `route_after_collect` (fetch again, fan out to batches, or skip to `aggregate` when there are no postings). Both are pure functions; any warnings are written by nodes, not routers.

Tool results use `content_and_artifact`: the model sees a short summary (counts, sample titles, errors) to decide whether to broaden, while the full postings travel as the artifact to code, so the model never re-types data it could corrupt. Routing lives in pure router functions on the graph's edges, not inside nodes, so every decision is visible in the graph and testable on its own.

## Human-in-the-loop

`clarify` calls `interrupt()` as its first statement, with the 1–3 questions as payload. LangGraph saves a checkpoint (`MemorySaver`) and returns control to the caller. The caller resumes with `Command(resume=answers)` on the same `thread_id`; LangGraph re-runs `clarify` from the top, `interrupt()` now returns the answers, and they are appended to `qa_log`. Because the node re-runs on resume, nothing expensive happens before `interrupt()` — the LLM work lives in `parse_request`.

The loop goes back through an edge (`clarify` → `parse_request`), not a loop inside a node, and is capped at 2 rounds. A vague answer is resolved into a recorded assumption: answering "any" to "Which city in Texas?" produced the assumption "Location set to Texas broadly". The web UI exposes the same mechanism over two endpoints (start, resume by `thread_id`). An optional second pause (review_plan) uses the same interrupt/resume mechanism to let the user approve or edit the search titles, location and date window before any API calls are made; invalid edits are rejected by the Pydantic schema and the proposed plan is kept.

## Structured output and confidence

Tool selection uses `bind_tools`; every other LLM call returns a Pydantic schema via `with_structured_output`. Field descriptions act as instructions, validators trim over-long lists instead of failing, and each call retries and then falls back to a second provider (Gemini → Groq by default, or the reverse). If the brief writer still fails, the brief is assembled from computed facts with a rule-based outlook. Confidence is set by rules on supporting postings (demand: High ≥ 50, Medium ≥ 25; salary: High ≥ 30 disclosed and ≥ 30% share, Medium ≥ 10; skills: High ≥ 20 postings and ≥ 25% share, Medium ≥ 8 postings or ≥ 15% share). These thresholds come from sample-size reasoning, not calibration against labelled data, which is listed under What's next.

## Failure modes (observed, not hypothetical)

- **Skill counts understate demand.** Jooble returns description snippets, so in the Bangalore sample SQL appears in only 12 of 167 postings (7%). The confidence tags reflect this, but the skill ranking is directional.
- **Salary disclosure is low in India.** Only 11 of 167 Bangalore postings disclose pay, so the band is Medium confidence. With Jooble alone it was 6 of 104 (Low). Below 5 disclosed salaries the agent reports no band at all.
- **The model occasionally corrupts characters.** Gemini twice wrote a broken currency symbol ("⁰450,000"). A text guard replaces such sentences with code-built fact text and records the replacement in the run notes.
- **The planner drifted to adjacent roles.** An early plan searched "Business Analyst" for "Data Analyst"; the prompt now restricts variants to names for the same role. The relevance filter is keyword-based, so borderline titles ("Data Product Analyst") still pass.
- **The hiring outlook is demand-side only.** No candidate-supply data is available, so the label is a proxy from posting volume and freshness, and its reason can be generic.
- **Paused runs live in memory.** Restarting the server loses a run waiting for answers.
- **Data access is fragile.** Jooble keys are per country, and the Adzuna key is limited to a 25-call trial, so an HTTP cache and per-source fallbacks keep the agent working when one source fails.
- **Edge cases degrade rather than crash.** More than 200 postings are split into batches; thin results trigger up to two broader searches, then a "limited data" warning; zero postings produce an "insufficient evidence" brief with no LLM call; API errors are retried, successful responses are cached, and a failing source falls back to the other.

## What's next

- A persistent checkpointer (SQLite/Postgres) so a paused run can be resumed later.
- A second interrupt to approve or edit the search plan before fetching.
- A LangGraph Store to remember per-user preferences such as currency.
- An evaluation set: hand-label skills on ~50 postings to measure extraction precision and recall, and set confidence thresholds from that evidence rather than from sample-size reasoning alone.
- Full posting descriptions where a source's terms allow it, and a supply-side signal for the outlook.
- Streaming progress to the UI, and deployment.
