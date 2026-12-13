"""Pydantic models shared across the graph and sent to the LLM."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ParsedRequest(BaseModel):
    """Structured view of a free-text hiring request."""

    role: str | None = Field(None, description="Job role being hired for, e.g. 'Backend Engineer'.")
    location: str | None = Field(None, description="City or region where the role is based.")
    country_code: str = Field("in", description="Two-letter ISO country code for the job search.")
    seniority: Literal["intern", "junior", "mid", "senior", "lead"] | None = Field(
        None, description="Seniority level of the role."
    )
    work_mode: Literal["remote", "onsite", "hybrid"] | None = Field(
        None, description="Where the work is done."
    )
    currency: str | None = Field(None, description="ISO currency code for salaries, e.g. 'INR'.")
    is_clear: bool = Field(description="True if the request has enough detail to search for postings.")
    ambiguity_reasons: list[str] = Field(
        default_factory=list, description="Why the request is unclear, one reason per item."
    )
    clarifying_questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Up to 3 questions that would resolve the ambiguity.",
    )
    assumptions: list[str] = Field(
        default_factory=list, description="Assumptions made to fill gaps in the request."
    )

    @field_validator("clarifying_questions", mode="before")
    @classmethod
    def _keep_first_three(cls, value: object) -> object:
        """Drop empty questions and keep at most the first 3."""
        if isinstance(value, list):
            return [q for q in value if isinstance(q, str) and q.strip()][:3]
        return value


class SearchPlan(BaseModel):
    """How to search job boards for the request."""

    title_variants: list[str] = Field(
        min_length=1, max_length=5, description="1 to 5 job title variants to search for."
    )
    location: str = Field(description="Location to search in.")
    max_days_old: int = Field(30, ge=1, le=90, description="Only include postings this many days old or newer.")
    target_postings: int = Field(60, description="Number of postings to aim to collect.")


class Posting(BaseModel):
    """A single job posting from a job board."""

    id: str = Field(description="Unique posting id, prefixed by source.")
    source: Literal["adzuna", "jooble"] = Field(description="Job board the posting came from.")
    title: str = Field(description="Job title as posted.")
    company: str | None = Field(None, description="Hiring company name.")
    location: str | None = Field(None, description="Posting location as text.")
    description: str = Field("", description="Posting description text.")
    created: datetime | None = Field(None, description="When the posting was created.")
    salary_min: float | None = Field(None, description="Lower salary bound, if given.")
    salary_max: float | None = Field(None, description="Upper salary bound, if given.")
    salary_text: str | None = Field(None, description="Salary as free text, if given.")
    salary_is_predicted: bool = Field(False, description="True if the salary is estimated by the job board.")
    url: str | None = Field(None, description="Link to the posting.")


class PostingSkills(BaseModel):
    """Skills extracted from one posting."""

    posting_id: str = Field(description="Id of the posting the skills came from.")
    skills: list[str] = Field(description="Skills named in the posting, normalised and short.")


class BatchSkills(BaseModel):
    """Skills extracted from a batch of postings."""

    items: list[PostingSkills] = Field(description="One entry per posting in the batch.")


class Insight(BaseModel):
    """A market finding backed by postings."""

    statement: str = Field(description="One-sentence finding about the talent market.")
    confidence: Literal["High", "Medium", "Low"] = Field(description="How well the data supports the finding.")
    postings_count: int = Field(ge=0, description="Number of postings that support the finding.")


class SalaryBand(BaseModel):
    """Salary range for the role."""

    currency: str = Field(description="ISO currency code, e.g. 'INR'.")
    period: Literal["year", "month"] = Field(description="Pay period the figures refer to.")
    low: float = Field(description="Lower end of the band.")
    median: float = Field(description="Median of the band.")
    high: float = Field(description="Upper end of the band.")


class Recommendations(BaseModel):
    """What the hiring team should post and offer."""

    job_title: str = Field(description="Recommended job title for the posting.")
    salary_band: SalaryBand | None = Field(None, description="Recommended salary band, if data allows.")
    top_skills: list[str] = Field(description="Most in-demand skills to list, most common first.")


class HiringOutlook(BaseModel):
    """How hard the role is likely to fill."""

    label: Literal["Favourable", "Competitive", "Hard to fill"] = Field(description="Overall hiring difficulty.")
    reason: str = Field(description="Short reason for the label.")


class RunNotes(BaseModel):
    """How the brief was produced."""

    questions_asked: list[str] = Field(description="Clarifying questions asked to the user.")
    answers_given: list[str] = Field(description="User answers, in the same order as the questions.")
    postings_analysed: int = Field(description="Number of postings analysed.")
    sources: dict[str, int] = Field(description="Postings count per job board.")
    assumptions: list[str] = Field(description="Assumptions made during the run.")
    warnings: list[str] = Field(description="Data quality or coverage warnings.")


class MarketBrief(BaseModel):
    """Final talent market brief."""

    summary: str = Field(description="Short overview of the talent market for the role.")
    insights: list[Insight] = Field(description="Key market findings.")
    recommendations: Recommendations = Field(description="Recommended title, salary and skills.")
    hiring_outlook: HiringOutlook = Field(description="How hard the role is likely to fill.")
    run_notes: RunNotes = Field(description="How the brief was produced.")


class InsightDraft(BaseModel):
    """An insight as written by the LLM, tied to one fact."""

    fact_key: str = Field(description="Key of the fact this insight states.")
    statement: str = Field(description="One-sentence insight using only that fact's numbers.")


class BriefDraft(BaseModel):
    """Brief content written by the LLM; numbers and confidence are checked in code."""

    summary: str = Field(description="2-3 sentence overview of the market for the role.")
    insights: list[InsightDraft] = Field(description="3 to 7 insights, each tied to a fact.")
    job_title: str = Field(description="Recommended job title for the posting.")
    outlook_label: Literal["Favourable", "Competitive", "Hard to fill"] = Field(description="Hiring outlook label.")
    outlook_reason: str = Field(description="One-line reason for the outlook.")

    @field_validator("insights", mode="before")
    @classmethod
    def _keep_first_seven(cls, value: object) -> object:
        """Keep at most the first 7 insights."""
        return value[:7] if isinstance(value, list) else value
