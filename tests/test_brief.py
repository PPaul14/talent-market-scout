"""Tests for the write_brief node and Markdown rendering (no real LLM)."""

import pytest
from langchain_core.messages import BaseMessage

from scout.nodes import brief as brief_node
from scout.nodes.brief import write_brief
from scout.render import brief_to_markdown
from scout.schemas import BriefDraft, InsightDraft, ParsedRequest, Posting, SearchPlan
from tests.test_confidence import STATS

REQUEST = ParsedRequest(
    role="Data Analyst",
    location="Pune",
    country_code="in",
    currency="INR",
    is_clear=True,
    assumptions=["Assumed a full-time role."],
)


def make_state(n_postings: int = 3) -> dict:
    """Graph state after aggregate."""
    return {
        "request": REQUEST,
        "plan": SearchPlan(title_variants=["Data Analyst"], location="Pune"),
        "postings": [Posting(id=f"p{i}", source="adzuna", title="Data Analyst") for i in range(n_postings)],
        "stats": STATS,
        "qa_log": [{"question": "Which city?", "answer": "Pune"}],
        "warnings": ["jooble: no API key for country 'in'"],
        "assumptions": [],
    }


def draft(insights: list[tuple[str, str]], top_skills: list[str] | None = None) -> BriefDraft:
    """A BriefDraft with the given (fact_key, statement) insights."""
    return BriefDraft(
        summary="Demand for data analysts in Pune is steady.",
        insights=[InsightDraft(fact_key=k, statement=s) for k, s in insights],
        job_title="Data Analyst",
        top_skills=top_skills or [],
        outlook_label="Competitive",
        outlook_reason="Many fresh postings; based on demand-side data only.",
    )


def use_draft(monkeypatch: pytest.MonkeyPatch, result: BriefDraft) -> None:
    """Replace the LLM writer."""
    monkeypatch.setattr(brief_node, "_call_writer", lambda messages: result)


def test_number_guard_unknown_keys_and_fact_confidence(monkeypatch: pytest.MonkeyPatch) -> None:
    use_draft(
        monkeypatch,
        draft(
            [
                ("demand_volume", "There are 104 relevant postings, and Adzuna lists 1,200 in total."),
                ("salary", "Median pay is about 9 LPA."),
                ("made_up", "Something unsupported."),
                ("skill_sql", "SQL appears in 70 of 104 postings (67%)."),
                ("demand_volume", "A duplicate about 104 postings."),
            ]
        ),
    )

    out = write_brief(make_state())
    insights = out["brief"].insights

    assert [i.statement for i in insights] == [
        "There are 104 relevant postings, and Adzuna lists 1,200 in total.",
        next(f["text"] for f in brief_node.build_facts(STATS) if f["key"] == "salary"),
        "SQL appears in 70 of 104 postings (67%).",
    ]
    assert out["warnings"] == ["Replaced insight 'salary': unsupported number"]
    assert "Replaced insight 'salary': unsupported number" in out["brief"].run_notes.warnings
    assert (insights[1].confidence, insights[1].postings_count) == ("High", 36)
    assert (insights[2].confidence, insights[2].postings_count) == ("High", 70)


def test_insights_topped_up_to_three(monkeypatch: pytest.MonkeyPatch) -> None:
    use_draft(monkeypatch, draft([("skill_sql", "SQL is the most named skill."), ("x", "a"), ("y", "b")]))

    insights = write_brief(make_state())["brief"].insights

    assert len(insights) == 3
    assert insights[0].statement == "SQL is the most named skill."
    assert insights[1].statement.startswith("104 relevant postings were analysed")
    assert insights[2].statement.startswith("The median disclosed salary is")


def test_recommendations_and_run_notes(monkeypatch: pytest.MonkeyPatch) -> None:
    use_draft(
        monkeypatch,
        draft([("demand_volume", "Demand is steady.")] * 3, top_skills=["postgres", "Power BI", "sql"]),
    )

    result = write_brief(make_state())["brief"]
    rec = result.recommendations

    assert rec.salary_band is not None
    assert (rec.salary_band.low, rec.salary_band.median, rec.salary_band.high) == (300_000, 450_000, 600_000)
    assert (rec.salary_band.currency, rec.salary_band.period) == ("INR", "year")
    assert rec.top_skills == ["Power BI", "SQL", "Excel", "Python", "Tableau"]
    notes = result.run_notes
    assert notes.questions_asked == ["Which city?"] and notes.answers_given == ["Pune"]
    assert notes.postings_analysed == 3 and notes.sources == {"adzuna": 3}
    assert notes.assumptions == ["Assumed a full-time role."]


def test_zero_postings_makes_no_llm_call(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(messages: list[BaseMessage]) -> BriefDraft:
        raise AssertionError("LLM must not be called")

    monkeypatch.setattr(brief_node, "_call_writer", fail)

    result = write_brief(make_state(n_postings=0))["brief"]

    assert result.summary.startswith("Insufficient evidence: no relevant postings were found for Data Analyst in Pune")
    assert result.insights == []
    assert result.recommendations.job_title == "Data Analyst"
    assert result.recommendations.salary_band is None
    assert result.hiring_outlook.label == "Hard to fill"


def test_markdown_has_all_sections(monkeypatch: pytest.MonkeyPatch) -> None:
    use_draft(monkeypatch, draft([("demand_volume", "There are 104 relevant postings.")] * 3, ["SQL"]))

    markdown = brief_to_markdown(write_brief(make_state())["brief"], REQUEST)

    assert markdown.startswith("# Talent market brief: Data Analyst, Pune")
    for section in ("## Summary", "## Insights", "## Recommendations", "## Hiring outlook", "## Run notes"):
        assert section in markdown
    assert "- **[High]** There are 104 relevant postings. _(104 postings)_" in markdown
    assert "₹300,000 to ₹600,000 a year" in markdown
    assert "3.0 to 6.0 LPA, median 4.5 LPA" in markdown
    assert "**Competitive** — " in markdown
    assert "Which city? → Pune" in markdown
