"""Render a MarketBrief as Markdown."""

from scout.analysis.confidence import salary_confidence
from scout.analysis.salary import format_money, to_lpa
from scout.schemas import MarketBrief, ParsedRequest, SalaryBand


def _salary_line(band: SalaryBand | None) -> str:
    """Salary band as text."""
    if band is None:
        return "Not enough disclosed salaries to recommend a band."
    line = (
        f"{format_money(band.low, band.currency)} to {format_money(band.high, band.currency)} a {band.period} "
        f"(median {format_money(band.median, band.currency)})"
    )
    if band.currency == "INR" and band.period == "year":
        line += f"; {to_lpa(band.low)} to {to_lpa(band.high)} LPA, median {to_lpa(band.median)} LPA"
    return line


def _salary_evidence(salary: dict) -> str:
    """Salary confidence and disclosure count, e.g. "_(Low confidence: based on 6 of 104 postings that disclose pay)_"."""
    level = salary_confidence(salary["n_disclosed"], salary["disclosure_share"])
    return (
        f"_({level} confidence: based on {salary['n_disclosed']} of {salary['n_total']} postings "
        "that disclose pay)_"
    )


def _bullets(items: list[str], empty: str = "None") -> list[str]:
    """Indented bullet lines, or one 'None' line."""
    return [f"  - {item}" for item in items] or [f"  - {empty}"]


def brief_to_markdown(brief: MarketBrief, request: ParsedRequest, stats: dict | None = None) -> str:
    """Return the brief as a Markdown document; stats adds the salary evidence line."""
    rec = brief.recommendations
    notes = brief.run_notes
    lines = [
        f"# Talent market brief: {request.role or 'Unknown role'}, {request.location or 'Unknown location'}",
        "",
        "## Summary",
        "",
        brief.summary,
        "",
        "## Insights",
        "",
    ]
    lines += [f"- **[{i.confidence}]** {i.statement} _({i.postings_count} postings)_" for i in brief.insights] or [
        "No insights: insufficient evidence."
    ]
    lines += [
        "",
        "## Recommendations",
        "",
        f"- **Job title:** {rec.job_title}",
        f"- **Salary band:** {_salary_line(rec.salary_band)}",
        *([f"  {_salary_evidence(stats['salary'])}"] if stats and stats.get("salary") else []),
        f"- **Top skills:** {', '.join(rec.top_skills) if rec.top_skills else 'None identified'}",
        "",
        "## Hiring outlook",
        "",
        f"**{brief.hiring_outlook.label}** — {brief.hiring_outlook.reason}",
        "",
        "## Run notes",
        "",
        "- Questions asked:",
        *_bullets([f"{q} → {a}" for q, a in zip(notes.questions_asked, notes.answers_given)]),
        f"- Postings analysed: {notes.postings_analysed}",
        f"- Sources: {', '.join(f'{s} {n}' for s, n in sorted(notes.sources.items())) or 'None'}",
        "- Assumptions:",
        *_bullets(notes.assumptions),
        "- Warnings:",
        *_bullets(notes.warnings),
    ]
    return "\n".join(lines) + "\n"
