"""Pydantic schemas for job postings, intermediate LLM outputs, and the final MarketBrief."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class JobPosting(BaseModel):
    """Normalized job posting record retrieved from any Jobs API source."""

    posting_id: Optional[str] = Field(default=None, description="Provider posting identifier")
    title: str = Field(..., description="Job title from the posting")
    company: Optional[str] = Field(default=None, description="Hiring employer name, if disclosed")
    location: Optional[str] = Field(default=None, description="Posting location text")
    description: str = Field(default="", description="Full or snippet job description")
    salary_min: Optional[float] = Field(default=None, description="Minimum disclosed salary")
    salary_max: Optional[float] = Field(default=None, description="Maximum disclosed salary")
    salary_currency: Optional[str] = Field(default=None, description="Currency code (e.g., USD, INR)")
    salary_period: Optional[Literal["annual", "monthly", "hourly", "unknown"]] = Field(
        default=None,
        description="Compensation period; never silently assumed if unknown",
    )
    salary_raw: Optional[str] = Field(default=None, description="Original salary string if provided")
    date_posted: Optional[str] = Field(default=None, description="ISO timestamp or date string")
    employment_type: Optional[str] = Field(default=None, description="e.g., full_time, contract")
    work_mode: Optional[str] = Field(default=None, description="remote, hybrid, onsite, or unknown")
    experience_level: Optional[str] = Field(default=None, description="Normalized experience requirement")
    category: Optional[str] = Field(default=None, description="Job category label if provided")
    skills: list[str] = Field(default_factory=list, description="Extracted or provider-tagged skills")
    job_url: Optional[str] = Field(default=None, description="Canonical source URL for traceability")
    source: str = Field(default="adzuna", description="Primary Jobs API provider name")
    sources: list[str] = Field(default_factory=list, description="All contributing sources after dedupe")
    source_urls: dict[str, str] = Field(default_factory=dict, description="Source -> URL attribution map")
    company_domain: Optional[str] = Field(default=None, description="Employer website domain if provided")


class ClarityAssessment(BaseModel):
    """Structured LLM output for evaluating whether a hiring request is clear enough."""

    is_clear: bool = Field(
        ...,
        description="True if role and location are specific enough to run a meaningful job search.",
    )
    reasoning: str = Field(..., description="Brief justification for the clarity decision.")
    parsed_role: str = Field(..., description="Extracted role/title from the request.")
    parsed_location: str = Field(..., description="Extracted location from the request.")
    parsed_seniority: Optional[str] = Field(default=None)
    parsed_employment_type: Optional[str] = Field(default=None)
    parsed_work_mode: Optional[str] = Field(default=None)
    parsed_currency: Optional[str] = Field(default=None)
    questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 targeted clarification questions when is_clear is False; empty when True.",
    )

    @field_validator("questions")
    @classmethod
    def validate_questions_count(cls, v: list[str]) -> list[str]:
        cleaned = [q.strip() for q in v if q and q.strip()]
        return cleaned[:3]


class SearchPlan(BaseModel):
    """Structured search plan drafted before calling the Jobs API."""

    primary_title: str = Field(..., description="Primary job title to query.")
    alternative_titles: list[str] = Field(
        default_factory=list,
        description="Up to 3 closely related title variations for search coverage or broadening.",
    )
    location: str = Field(..., description="Normalized target location.")
    country_code: str = Field(default="us", description="Two-letter Adzuna country code.")
    date_range_days: int = Field(
        default=30,
        ge=1,
        le=90,
        description="Lookback window in days (max_days_old in Adzuna).",
    )
    target_postings: int = Field(default=50, ge=5, le=250)
    rationale: str = Field(default="", description="Why these titles and parameters were chosen.")


class BatchInsightExtraction(BaseModel):
    """Structured qualitative extraction from one batch of job postings."""

    batch_index: int
    posting_count: int
    key_themes: list[str] = Field(
        default_factory=list,
        description="Observed market themes grounded only in this batch's descriptions.",
    )
    role_title_variants_observed: list[str] = Field(
        default_factory=list,
        description="Actual job title variants seen in the batch.",
    )
    seniority_signals: list[str] = Field(
        default_factory=list,
        description="Observed seniority requirements (e.g., '3-5 years experience').",
    )
    additional_skills_observed: list[str] = Field(
        default_factory=list,
        description="Additional domain skills noticed in descriptions.",
    )
    evidence_posting_ids: list[str] = Field(
        default_factory=list,
        description="Posting IDs or URLs backing the observed themes.",
    )


class EmployerCount(BaseModel):
    """Top hiring employer summary backed by posting URLs, locations, and job titles."""

    company: str
    posting_count: int = Field(..., ge=1)
    locations: list[str] = Field(default_factory=list)
    job_titles: list[str] = Field(default_factory=list)
    sample_urls: list[str] = Field(default_factory=list)


class DemandSummary(BaseModel):
    """Demand & volume metrics distinguishing API totals, retrieved, and unique analysed postings."""

    api_total_reported: Optional[int] = Field(
        default=None,
        description="Un-deduplicated sum of index match counts reported by APIs that expose totals.",
    )
    api_totals_by_source: dict[str, int] = Field(default_factory=dict)
    postings_retrieved: int = Field(..., ge=0)
    valid_postings_count: int = Field(default=0, ge=0)
    rejected_postings_count: int = Field(default=0, ge=0)
    unique_postings_analysed: int = Field(..., ge=0)
    duplicates_removed: int = Field(..., ge=0)
    recent_postings_7d: int = Field(default=0, ge=0)
    recent_postings_30d: int = Field(default=0, ge=0)
    unknown_date_count: int = Field(default=0, ge=0)
    location_distribution: dict[str, int] = Field(default_factory=dict)
    location_classification: dict[str, int] = Field(default_factory=dict)
    category_distribution: dict[str, int] = Field(default_factory=dict)
    work_mode_distribution: dict[str, int] = Field(default_factory=dict)
    experience_distribution: dict[str, int] = Field(default_factory=dict)
    employment_type_distribution: dict[str, int] = Field(default_factory=dict)
    source_distribution: dict[str, int] = Field(default_factory=dict)
    source_comparison: list[dict[str, Any]] = Field(default_factory=list)
    unique_companies_count: int = Field(default=0, ge=0)
    top_employers: list[EmployerCount] = Field(default_factory=list)
    undisclosed_company_count: int = Field(default=0, ge=0)
    evidence_notes: list[str] = Field(default_factory=list)


class SalarySummary(BaseModel):
    """Compensation statistics in one consistent currency and period."""

    currency: Optional[str] = Field(default=None)
    period: Optional[Literal["annual", "monthly", "hourly"]] = Field(default=None)
    sample_size: int = Field(
        default=0,
        ge=0,
        description="Number of comparable valid postings in the reported currency & period.",
    )
    disclosed_count: int = Field(default=0, ge=0)
    disclosed_percentage: float = Field(default=0.0, ge=0.0, le=100.0)
    minimum: Optional[float] = Field(default=None)
    percentile_25: Optional[float] = Field(default=None)
    median: Optional[float] = Field(default=None)
    average: Optional[float] = Field(default=None)
    percentile_75: Optional[float] = Field(default=None)
    maximum: Optional[float] = Field(default=None)
    middle_50_range: Optional[str] = Field(
        default=None,
        description="Formatted 25th-75th percentile salary range when data is sufficient.",
    )
    sufficient_data: bool = Field(
        default=False,
        description="True only when enough comparable disclosed salaries exist.",
    )
    period_breakdown: dict[str, int] = Field(
        default_factory=dict,
        description="Counts by normalized (currency, period) subset before primary selection.",
    )
    category_summaries: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Independent salary stats per (currency, period) without mixing pay periods.",
    )
    conversion_notes: list[str] = Field(default_factory=list)
    excluded_count: int = Field(default=0, ge=0)
    exclusion_reasons: list[str] = Field(default_factory=list)


class SkillSummary(BaseModel):
    """Skill demand frequency counted at most once per unique posting."""

    skill_name: str
    posting_count: int = Field(..., ge=1)
    percentage_of_postings: float = Field(..., ge=0.0, le=100.0)
    required_count: int = Field(default=0, ge=0)
    preferred_count: int = Field(default=0, ge=0)
    mentioned_count: int = Field(default=0, ge=0)
    title_keyword_count: int = Field(default=0, ge=0)
    unspecified_count: int = Field(default=0, ge=0)
    skill_category: Literal["technical", "methodology", "soft"] = Field(default="technical")
    source_type: Literal["extracted"] = Field(
        default="extracted",
        description="Distinguishes observed extracted skills from AI recommendations.",
    )


ConfidenceLabel = Literal["High", "Medium", "Low"]
OutlookLabel = Literal["Favourable", "Balanced", "Competitive", "Hard to fill", "Insufficient evidence"]


class Insight(BaseModel):
    """Evidence-backed market finding with explicit confidence tag and posting count."""

    finding: str = Field(..., min_length=5)
    confidence: ConfidenceLabel
    supporting_postings_count: int = Field(..., ge=0)
    evidence: str = Field(..., min_length=5)
    source_urls: list[str] = Field(default_factory=list)


class Recommendation(BaseModel):
    """Actionable recruiting recommendation grounded in analysed data."""

    suggested_job_title: str
    suggested_salary_band: Optional[str] = Field(
        default=None,
        description="Recommended salary band ONLY when salary data is sufficient; otherwise None.",
    )
    salary_band_supported: bool = Field(default=False)
    top_skills_to_highlight: list[str] = Field(default_factory=list)
    rationale: str


class HiringOutlook(BaseModel):
    """Overall hiring difficulty rating with an evidence-backed one-line reason."""

    outlook: OutlookLabel
    reason: str = Field(..., min_length=5)
    assessment_basis: Literal["indicative", "comparative"] = Field(default="indicative")
    metrics_used: dict[str, Any] = Field(default_factory=dict)


class RunNotes(BaseModel):
    """Full auditability trail for the scout run."""

    original_request: str
    clarification_questions: list[str] = Field(default_factory=list)
    clarification_answers: dict[str, str] = Field(default_factory=dict)
    search_queries: list[str] = Field(default_factory=list)
    search_attempts: int = Field(..., ge=0)
    postings_retrieved: int = Field(..., ge=0)
    unique_postings_analysed: int = Field(..., ge=0)
    duplicates_removed: int = Field(default=0, ge=0)
    confidence_thresholds_used: str = Field(
        default=(
            "High: >= 20 supporting postings with consistent evidence; "
            "Medium: 8-19 postings or partial disclosure; "
            "Low: < 8 postings or thin/incomplete evidence."
        )
    )
    assumptions: list[str] = Field(default_factory=list)
    missing_data: list[str] = Field(default_factory=list)
    api_limitations: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    audit_log: list[str] = Field(default_factory=list)


class BriefNarrativeDraft(BaseModel):
    """LLM-generated structured narrative validated before merging deterministic metrics."""

    summary: str = Field(..., description="2-3 concise sentences summarizing the hiring market.")
    insights: list[Insight] = Field(..., min_length=1, max_length=6)
    recommendations: Recommendation
    hiring_outlook: HiringOutlook


class MarketBrief(BaseModel):
    """Complete structured Talent Market Brief exported to JSON and Markdown."""

    role: str
    location: str
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    summary: str
    demand_summary: DemandSummary
    salary_summary: SalarySummary
    top_skills: list[SkillSummary] = Field(default_factory=list)
    skill_cooccurrence: list[dict[str, Any]] = Field(default_factory=list)
    historical_trends: dict[str, Any] = Field(default_factory=dict)
    insights: list[Insight] = Field(default_factory=list)
    recommendations: Recommendation
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    search_criteria: dict[str, Any] = Field(default_factory=dict)
    data_layers: dict[str, Any] = Field(default_factory=dict)
    evidence_urls: list[str] = Field(default_factory=list)
