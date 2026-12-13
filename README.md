# Talent Market Scout

A LangGraph human-in-the-loop agent that turns a hiring request such as "Data Analyst, Bangalore" into an
evidence-backed talent market brief. It asks clarifying questions when the request is ambiguous, searches
live job postings (Jooble and Adzuna), extracts the skills employers ask for, computes demand and salary
statistics in code, and writes a short brief in which every number is traced back to the postings it came from.

## Screenshots

### Home

![Home](docs/images/web_home.png)

The request form with example chips; the header shows the LLM provider and the job sources that are configured.

### Clear request — Data Analyst, Bangalore

![Clear request — Data Analyst, Bangalore](docs/images/web_brief_bangalore.png)

A clear request goes straight to search and produces the full brief: KPI tiles, insights with confidence, skills, employers, salary range and recommendations.

### Ambiguous request — the agent pauses to ask

![Ambiguous request — the agent pauses to ask](docs/images/web_clarify_texas.png)

"Engineer, Texas" is ambiguous, so the graph interrupts and asks which kind of engineer and which city before searching.

### Optional second pause — review the search plan

![Optional second pause — review the search plan](docs/images/web_plan_review.png)

With 'Let me review the search plan before searching' ticked, the agent pauses again so the user can approve or edit the titles, location and date window before any job search runs.

### Brief after answering — Civil Engineer, Austin

![Brief after answering — Civil Engineer, Austin](docs/images/web_brief_texas.png)

After the answers "civil" and "Austin", the same run resumes and produces a brief for Civil Engineer in Austin.

## How it works

### Graph

Generated with `python -m scout.graph` (`build_graph().get_graph().draw_mermaid()`):

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>])
	parse_request(parse_request)
	clarify(clarify)
	plan_search(plan_search)
	review_plan(review_plan)
	fetch_postings(fetch_postings)
	tools(tools<hr/><small><em>__tools = search_jobs</em></small>)
	collect_postings(collect_postings)
	extract_skills(extract_skills)
	aggregate(aggregate)
	write_brief(write_brief)
	__end__([<p>__end__</p>])
	__start__ --> parse_request;
	aggregate --> write_brief;
	clarify --> parse_request;
	collect_postings -.-> aggregate;
	collect_postings -.-> extract_skills;
	collect_postings -.-> fetch_postings;
	extract_skills --> aggregate;
	fetch_postings -.-> collect_postings;
	fetch_postings -.-> tools;
	parse_request -.-> clarify;
	parse_request -.-> plan_search;
	plan_search --> review_plan;
	review_plan --> fetch_postings;
	tools --> collect_postings;
	write_brief --> __end__;
```

### Nodes

| Node | What it does | LLM or code |
|---|---|---|
| `parse_request` | Extracts role, location, country, seniority, work mode and currency; decides whether the request is clear and drafts up to 3 clarifying questions. Code forces "unclear" when role or location is missing and adds a fallback question if none were drafted. | LLM (structured output) + code guard |
| `clarify` | Pauses the run with `interrupt()` and returns the user's answers to the Q&A log. | Code |
| `plan_search` | Picks 2-3 title variants for the same role and the search window. Code puts the user's role first and caps variants at 3. | LLM (structured output) + code guard |
| `review_plan` | Optional second pause, off by default. When `review_plan` is set it pauses with `interrupt()` so the user can approve the plan or edit its titles, location and date window; edits are validated against `SearchPlan` and an invalid edit keeps the proposed plan with a warning. | Code |
| `fetch_postings` | Asks the model for `search_jobs` tool calls (one per title variant; broader on retries). Code keeps at most `MAX_SEARCHES_PER_ATTEMPT` calls. | LLM (tool calling) |
| `tools` | LangGraph `ToolNode` that runs `search_jobs`, which queries Jooble and Adzuna. | Code |
| `collect_postings` | Merges results, dedupes by id and by normalised title + company + location, drops stale postings and unrelated titles, counts attempts, records warnings. | Code |
| `extract_skills` | Runs once per batch of postings (fan-out with `Send`) and lists the skills each posting explicitly names. | LLM (structured output) |
| `aggregate` | Computes demand, recency, top employers, market size, salary statistics and skill counts. | Code |
| `write_brief` | Builds facts in code, lets the model write sentences about them, then checks every number and character and assembles the final `MarketBrief`. | LLM + code guards (code-only fallback) |

### State

`ScoutState` (`scout/state.py`) is a `TypedDict`. Fields without a reducer are overwritten by the node that writes them.

| Field | Type | Written by | Reducer |
|---|---|---|---|
| `raw_request` | `str` | caller | overwrite |
| `review_plan` | `bool` | caller (input flag, default off) | overwrite |
| `request` | `ParsedRequest \| None` | `parse_request` | overwrite |
| `clarify_rounds` | `int` | `clarify` | overwrite |
| `qa_log` | `list[dict[str, str]]` | `clarify`, `review_plan` | `operator.add` |
| `plan` | `SearchPlan \| None` | `plan_search`, `review_plan` (on an edit) | overwrite |
| `messages` | `list[AnyMessage]` | `fetch_postings`, `tools` | `add_messages` |
| `postings` | `list[Posting]` | `collect_postings` | overwrite |
| `fetch_attempts` | `int` | `plan_search` (reset), `collect_postings` | overwrite |
| `skill_batches` | `list[PostingSkills]` | `extract_skills` | `operator.add` |
| `stats` | `dict` | `aggregate` | overwrite |
| `brief` | `MarketBrief \| None` | `write_brief` | overwrite |
| `assumptions` | `list[str]` | any node (the parser's assumptions live in `request.assumptions`) | `operator.add` |
| `warnings` | `list[str]` | `parse_request`, `review_plan`, `collect_postings`, `extract_skills`, `aggregate`, `write_brief` | `operator.add` |

### Routing decisions

1. **After `parse_request`** (`route_after_parse`): go to `clarify` while the request is unclear and fewer than
   `MAX_CLARIFY_ROUNDS` rounds have been asked; otherwise go to `plan_search` (with a warning if it is still
   ambiguous).
2. **After `collect_postings`** (`route_after_collect`): if there are fewer than `MIN_POSTINGS` relevant postings
   and retries remain (`fetch_attempts <= MAX_FETCH_RETRIES`), go back to `fetch_postings` to broaden the search.
   Otherwise fan out one `Send("extract_skills", {...})` per batch of `BATCH_SIZE` postings, or go straight to
   `aggregate` when there are no postings.

(`route_after_fetch` simply sends tool calls to the `tools` node.)

### The pause

`clarify` calls `interrupt({"kind": "clarify", "questions": [...], "round": n})` as its first action, so nothing runs twice when the
node is resumed. The graph is compiled with a `MemorySaver` checkpointer; the caller (CLI or web API) resumes the
same `thread_id` with `graph.invoke(Command(resume=answers), config)`. The checkpointer's serializer is given an
explicit allowlist of every Pydantic model in `scout/schemas.py`, so state round-trips as typed models.

An optional second pause sits between `plan_search` and `fetch_postings`. When the caller sets `review_plan`
(`--review-plan` in the CLI, the "Let me review the search plan before searching" checkbox in the web UI),
`review_plan` calls `interrupt({"kind": "plan_review", "plan": {...}})` before any job API call. The run resumes
with `{"approve": true}` or with any subset of `{"title_variants": [...], "location": "...", "max_days_old": n}`.
The answer is logged in `qa_log`; an edit that fails `SearchPlan` validation is rejected with a warning and the
proposed plan is used. Callers tell the two pauses apart by the payload's `kind`. With the flag off (the default),
the node returns immediately and the run behaves exactly as before.

## Design decisions

- **Numbers come from code.** The LLM only parses the request, plans title variants, chooses tool calls, extracts
  skill names and writes sentences. Every count, share, salary figure and confidence level is computed in Python
  (`scout/analysis/`) and passed to the writer as a list of facts.
- **Confidence thresholds** (`scout/analysis/confidence.py`):

  | Evidence | High | Medium | Low |
  |---|---|---|---|
  | Demand (postings) | >= 50 | 25-49 | < 25 |
  | Salary | >= 30 disclosed and >= 30% of postings disclose | >= 10 disclosed | < 10 disclosed |
  | Skill | >= 20 postings and >= 25% share | >= 8 postings or >= 15% share | otherwise |

  50 postings give a stable picture of one role in one market and 25 is the least treated as usable. A salary
  median needs enough values *and* broad disclosure, because a few disclosed salaries may not be typical. A skill is
  a clear requirement when it is both frequent and common. Top-employer confidence uses the listed employers' own
  posting count.
- **Number guard and text guard.** Each insight must cite a fact by key. If its statement contains a number that is
  not in that fact's allowed numbers, or characters outside letters, digits, basic punctuation and currency symbols,
  it is replaced with the fact's code-written sentence and a warning is recorded. The summary and outlook reason get
  the same character check. Confidence and posting counts always come from the fact, never from the model.
- **Skills** are counted at most once per posting, after alias merging (e.g. Postgres/PostgreSQL/psql ->
  PostgreSQL, ms excel/advanced excel -> Excel). Skills that just restate the role (e.g. "Data Analysis" for a Data
  Analyst) are excluded. The recommended top skills are the 5 most frequent, chosen by code.
- **Salary normalisation.** Salary text is parsed (ranges, LPA/lakhs, k, per hour/month/year, currency symbols and
  codes) and annualised. Adzuna's predicted salaries are excluded; other currencies, unknown pay periods and
  implausible values are dropped and counted. No band (and no median) is reported with fewer than 5 disclosed
  salaries.
- **Resilience.** Structured LLM calls retry, then fall back to the other provider if its key and model are set.
  If the brief writer still fails, the whole brief is assembled from the facts with a rule-based outlook. A failed
  skill-extraction batch becomes a warning instead of a crash.
- **Parallel skill extraction.** Postings are sent to `extract_skills` in batches with `Send`; runs use
  `max_concurrency: 3` to stay inside free-tier request limits.
- **Sources.** Jooble API keys are issued per country site, so `JOOBLE_KEYS` maps country codes to keys and the
  host is chosen per country. Adzuna is an optional second source (only for the countries its API supports). One
  source failing never stops the other.
- **HTTP cache.** Raw API responses are cached on disk in `.cache/http/` for `CACHE_TTL_HOURS` (keys and secrets
  are never part of the cache key); responses with zero results are never cached.

## Edge cases

| Case | How it is handled |
|---|---|
| More than 200 postings | Each search returns up to 50 postings per source and at most `MAX_SEARCHES_PER_ATTEMPT` searches run per attempt. Skill extraction is split into batches of `BATCH_SIZE` (descriptions truncated to 500 characters) and run in parallel with `max_concurrency: 3`; all statistics are plain Python. |
| Niche roles or small locations | Too few relevant postings trigger up to `MAX_FETCH_RETRIES` broader searches (wider location, more general titles, older postings). If still short, the brief says it is based on limited data and confidence drops to Low. With zero postings, an "Insufficient evidence" brief is built without calling the LLM. |
| Vague request or vague answer | Up to `MAX_CLARIFY_ROUNDS` rounds of at most 3 questions. A vague answer is resolved to the most reasonable interpretation and recorded as an assumption; blank answers are logged as "(no answer)". After the last round the run continues with a warning. |
| Missing or inconsistent salary | Many formats are parsed and annualised; predicted, foreign-currency, unknown-period and implausible values are excluded and counted. Below 5 disclosed salaries the brief states that there is not enough data instead of giving a band. |
| API rate limits, timeouts, errors | HTTP timeouts, connection errors, 429 and 5xx are retried 3 times with exponential backoff. Auth, quota and unsupported-country errors skip that source with a warning. LLM calls retry, then use the fallback provider; the writer has a code-only fallback. The web API returns only `Run failed: <ErrorType>`; details go to the server log, and keys never appear in errors or logs. |

## Setup

Requires Python 3.12 (3.11+ works).

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

macOS / Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Then fill in `.env`:

| Setting | Where to get it | Required? |
|---|---|---|
| `GOOGLE_API_KEY`, `GEMINI_MODEL` | Google AI Studio: https://aistudio.google.com/apikey; set the Gemini model id you want to use | Required if `LLM_PROVIDER=gemini`; otherwise optional fallback |
| `GROQ_API_KEY`, `GROQ_MODEL` | Groq console: https://console.groq.com/keys; set the Groq model id you want to use | Required if `LLM_PROVIDER=groq`; otherwise optional fallback |
| `JOOBLE_KEYS` | Request a key on each country site's API page, `https://<cc>.jooble.org/api/about` (e.g. `in.jooble.org`; the US site is `jooble.org/api/about`). Set as JSON: `JOOBLE_KEYS={"in": "<key>", "us": "<key>"}` | At least one job source is needed |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Adzuna developer portal: https://developer.adzuna.com/ | Optional second source (`ADZUNA_ENABLED=false` to skip) |

Check what is configured (secrets show only as `set` / `MISSING`):

```bash
python -m scout.config
```

## Run

CLI, clear request:

```bash
python -m scout.cli "Data Analyst, Bangalore"
```

CLI, ambiguous request (the agent asks questions in the terminal):

```bash
python -m scout.cli "Engineer, Texas"
```

CLI, reviewing the search plan before any job search runs (approve with Enter, or type new titles, location or
date window):

```bash
python -m scout.cli "Data Analyst, Bangalore" --review-plan
```

Options: `--review-plan` pauses to approve or edit the search plan; `--debug` also prints the search plan and statistics; `--save-to PATH` writes `brief.json`, `brief.md` and
`clarifications.json` to `PATH` instead of a new `runs/<timestamp>_<role-location>/` folder.

Web UI:

```bash
python -m uvicorn scout.web.app:app --port 8000
```

Then open http://127.0.0.1:8000.

Tests (no network, no real LLM calls):

```bash
python -m pytest -q
```

## Samples

- `samples/clear_data-analyst_bangalore/`: a clear request that goes straight to search, with the brief as JSON and
  Markdown and an empty clarification log. Generated with
  `python -m scout.cli "Data Analyst, Bangalore" --save-to samples/clear_data-analyst_bangalore`.
- `samples/ambiguous_engineer_texas/`: an ambiguous request ("Engineer" could be several professions and "Texas" is
  a whole state). `clarifications.json` shows the questions asked and the answers given before the search ran.
  Generated with `python -m scout.cli "Engineer, Texas" --save-to samples/ambiguous_engineer_texas`.

## Known limitations

- Jooble returns description snippets rather than full postings, so skill counts understate real demand.
- Salary disclosure is low in India, so salary bands are often Low confidence or missing.
- The hiring outlook uses demand-side data only (postings); candidate supply is not measured.
- `MemorySaver` is in memory: paused runs are lost when the process restarts.
- Free-tier LLM and job API rate limits can slow or fail large runs.
- The relevance filter is keyword-based (shared title words), so it can keep near-miss titles or drop unusual ones.

## Project structure

```
talent-market-scout/
├── .env.example
├── requirements.txt
├── README.md
├── samples/                  example runs (brief.json, brief.md, clarifications.json)
├── docs/
├── scout/
│   ├── config.py             settings from .env
│   ├── schemas.py            Pydantic models (request, plan, postings, brief)
│   ├── state.py              ScoutState TypedDict
│   ├── llm.py                chat models, structured output, provider fallback
│   ├── prompts.py            system prompts
│   ├── graph.py              graph wiring and checkpointer
│   ├── cli.py                command-line entry point
│   ├── output.py             saves run files
│   ├── render.py             brief -> Markdown
│   ├── nodes/
│   │   ├── intake.py         parse_request, clarify
│   │   ├── search.py         plan_search, fetch_postings, collect_postings
│   │   ├── review.py         review_plan (optional plan approval)
│   │   ├── analysis.py       fan-out router, extract_skills, aggregate
│   │   └── brief.py          write_brief and its guards
│   ├── analysis/
│   │   ├── skills.py         skill aliases, counting, role-restating check
│   │   ├── salary.py         salary parsing and statistics
│   │   ├── demand.py         volume, recency, employers, market size
│   │   └── confidence.py     confidence thresholds and facts
│   ├── tools/
│   │   ├── sources.py        Jooble and Adzuna clients
│   │   ├── search.py         search_jobs tool
│   │   └── http_cache.py     disk cache for API responses
│   └── web/
│       ├── app.py            FastAPI app
│       └── static/index.html single-page UI
└── tests/                    unit, graph and web tests with fixtures
```
