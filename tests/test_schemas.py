"""Tests for Pydantic schemas, validation rules, JSON output, and Markdown rendering."""

import json

import pytest
from pydantic import ValidationError

from src.schemas import (
    ClarityAssessment,
    DemandSummary,
    HiringOutlook,
    Insight,
    MarketBrief,
    Recommendation,
    RunNotes,
    SalarySummary,
    SkillSummary,
)
from src.utils.formatting import render_market_brief_markdown


def test_clarity_assessment_caps_questions_at_three():
    item = ClarityAssessment(
        is_clear=False,
        reasoning="Too broad",
        parsed_role="Engineer",
        parsed_location="Texas",
        questions=["Q1?", "Q2?", "Q3?", "Q4?"],
    )
    assert len(item.questions) == 3
    assert item.questions == ["Q1?", "Q2?", "Q3?"]


def test_insight_confidence_literal_enforced():
    with pytest.raises(ValidationError):
        Insight(
            finding="High demand observed",
            confidence="Very High",  # type: ignore[arg-type]
            supporting_postings_count=10,
            evidence="10 postings found.",
        )


def test_hiring_outlook_literal_enforced():
    with pytest.raises(ValidationError):
        HiringOutlook(
            outlook="Impossible",  # type: ignore[arg-type]
            reason="Too few candidates.",
        )


def test_zero_postings_produces_insufficient_evidence_never_hard_to_fill():
    from src.services.analysis_service import synthesize_market_brief

    brief = synthesize_market_brief(
        role="Data Analyst",
        location="Bangalore",
        original_request="Data Analyst, Bangalore",
        clarification_questions=[],
        clarification_answers={},
        search_queries=["Attempt 1: Data Analyst @ Bangalore"],
        search_attempts=1,
        demand=DemandSummary(
            api_total_reported=0,
            postings_retrieved=0,
            unique_postings_analysed=0,
            duplicates_removed=0,
        ),
        salary=SalarySummary(sufficient_data=False),
        skills=[],
        merged_batches={},
        unique_postings=[],
        assumptions=[],
        missing_data=["Zero postings"],
        api_limitations=[],
        errors=[],
        audit_log=[],
    )
    assert brief.hiring_outlook.outlook == "Insufficient evidence"
    assert brief.recommendations.salary_band_supported is False
    assert brief.recommendations.suggested_salary_band is None


def test_market_brief_json_and_markdown_contain_required_sections():
    brief = MarketBrief(
        role="Data Analyst",
        location="Bangalore",
        summary="Hiring demand for Data Analysts in Bangalore is active across fintech and SaaS firms. SQL and Python dominate requirements.",
        demand_summary=DemandSummary(
            api_total_reported=120,
            postings_retrieved=25,
            unique_postings_analysed=22,
            duplicates_removed=3,
            recent_postings_7d=10,
            recent_postings_30d=22,
        ),
        salary_summary=SalarySummary(
            currency="INR",
            period="annual",
            disclosed_count=8,
            disclosed_percentage=36.4,
            minimum=600000.0,
            percentile_25=800000.0,
            median=1100000.0,
            percentile_75=1500000.0,
            maximum=2200000.0,
            middle_50_range="₹800,000 – ₹1,500,000 (annual)",
            sufficient_data=True,
        ),
        top_skills=[
            SkillSummary(skill_name="SQL", posting_count=19, percentage_of_postings=86.4),
            SkillSummary(skill_name="Python", posting_count=14, percentage_of_postings=63.6),
        ],
        insights=[
            Insight(
                finding="SQL is the core baseline requirement.",
                confidence="High",
                supporting_postings_count=19,
                evidence="Mentioned in 19 of 22 postings.",
                source_urls=["https://example.com/job/1"],
            )
        ],
        recommendations=Recommendation(
            suggested_job_title="Data Analyst",
            suggested_salary_band="₹800,000 – ₹1,500,000 (annual)",
            salary_band_supported=True,
            top_skills_to_highlight=["SQL", "Python"],
            rationale="Aligned with observed middle 50% pay and top extracted skills.",
        ),
        hiring_outlook=HiringOutlook(
            outlook="Competitive",
            reason="22 unique postings across multiple employers indicate active competition for SQL/Python talent.",
        ),
        run_notes=RunNotes(
            original_request="Data Analyst, Bangalore",
            search_attempts=1,
            postings_retrieved=25,
            unique_postings_analysed=22,
            duplicates_removed=3,
        ),
        evidence_urls=["https://example.com/job/1"],
    )

    json_str = brief.model_dump_json(indent=2)
    parsed = json.loads(json_str)
    MarketBrief.model_validate(parsed)

    md = render_market_brief_markdown(brief)
    for heading in (
        "## Summary",
        "## Hiring Outlook",
        "## Demand & Volume",
        "## Compensation Analysis",
        "## Top Requested Skills",
        "## Key Insights",
        "## Recommendations for Job Description",
        "## Run Notes & Methodology",
    ):
        assert heading in md
    assert "https://example.com/job/1" in md
