"""Unit tests for multi-source adapters, fault isolation, smart deduplication, analytics, recommendations, and exports."""

from __future__ import annotations

import httpx

from src.config import clear_settings_cache, redact_secrets
from src.schemas import MarketBrief
from src.services.analysis_service import (
    compute_demand_summary,
    record_and_compare_history,
    run_quantitative_analysis,
    synthesize_market_brief,
)
from src.services.recommendation_service import CandidatePreferences, recommend_jobs
from src.tools.jobs_api import fetch_jobs_multi_source
from src.tools.sources.arbeitnow import ArbeitnowSource, parse_arbeitnow_posting
from src.tools.sources.base import JobSearchQuery, JobSource, SourceFetchResult, sanitize_job_url
from src.utils.location import summarize_location_intelligence
from src.utils.skills import analyze_skills
from src.tools.sources.jooble import JoobleSource, parse_jooble_posting
from src.tools.sources.theirstack import TheirStackSource, parse_theirstack_posting
from src.utils.deduplication import deduplicate_job_postings
from src.utils.export import (
    export_market_brief_pdf,
    export_postings_csv,
    export_salary_analysis_report,
    export_skills_demand_report,
    export_source_comparison_report,
)
from src.utils.salary import analyze_compensation


def test_parse_jooble_and_secret_redaction(monkeypatch):
    monkeypatch.setenv("JOOBLE_API_KEY", "secret-jooble-key-12345")
    clear_settings_cache()

    raw = {
        "id": 4455,
        "title": "Senior Data Analyst",
        "company": "Acme Analytics",
        "location": "Bangalore, India",
        "snippet": "<b>SQL</b>, Python, and Power BI required. Hybrid role.",
        "salary": "₹12,00,000 - ₹16,00,000 per year",
        "type": "Full-time",
        "link": "https://jooble.org/jdp/4455",
        "updated": "2026-12-10T10:00:00Z",
        "source": "naukri",
    }
    parsed = parse_jooble_posting(raw, country_code="in")
    assert parsed is not None
    assert parsed["source"] == "jooble"
    assert parsed["sources"] == ["jooble"]
    assert parsed["salary_currency"] == "INR"
    assert parsed["salary_period"] == "annual"
    assert parsed["work_mode"] == "hybrid"
    assert parsed["experience_level"] == "Senior"
    assert "SQL" in parsed["skills"]

    masked = redact_secrets("Error calling https://jooble.org/api/secret-jooble-key-12345 timeout")
    assert "secret-jooble-key-12345" not in masked
    assert "***REDACTED***" in masked


def test_parse_theirstack_usd_salary_not_mislabeled():
    raw = {
        "id": "ts-1",
        "job_title": "Data Analyst",
        "description": "Remote full-time role requiring SQL and dbt.",
        "location": "Bengaluru",
        "remote": True,
        "seniority": "mid",
        "employment_type": "full_time",
        "min_annual_salary_usd": 45000,
        "max_annual_salary_usd": 65000,
        "salary_currency": "INR",  # must NOT overwrite USD field!
        "url": "https://company.example.com/jobs/ts-1",
        "company_object": {
            "name": "GlobalTech",
            "domain": "globaltech.com",
            "technologies": [{"name": "Snowflake", "slug": "snowflake"}],
        },
    }
    parsed = parse_theirstack_posting(raw)
    assert parsed is not None
    assert parsed["salary_currency"] == "USD"
    assert parsed["salary_period"] == "annual"
    assert parsed["salary_min"] == 45000.0
    assert parsed["work_mode"] == "remote"
    assert "Snowflake" in parsed["skills"]


def test_theirstack_402_handled_gracefully(monkeypatch):
    monkeypatch.setenv("THEIRSTACK_API_KEY", "dummy-ts-token")
    monkeypatch.setenv("ENABLE_THEIRSTACK", "true")
    clear_settings_cache()

    client = httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(402, json={"error": "no credits"})))
    res = TheirStackSource().fetch(JobSearchQuery(job_title="Data Analyst", location="Bangalore", country_code="in"), client=client)
    assert res.status == "error"
    assert res.error_type == "quota_exhausted"


def test_arbeitnow_parsing_and_filtering():
    raw = {
        "slug": "data-analyst-berlin-1",
        "company_name": "EuroData GmbH",
        "title": "Data Analyst (SQL / Python)",
        "description": "<p>Hybrid role in Berlin. 3+ years experience with SQL and Python.</p>",
        "remote": False,
        "url": "https://www.arbeitnow.com/view/data-analyst-berlin-1",
        "tags": ["Data", "Analytics"],
        "job_types": ["full time"],
        "location": "Berlin, Germany",
        "created_at": 1765324800,
    }
    parsed = parse_arbeitnow_posting(raw)
    assert parsed is not None
    assert parsed["source"] == "arbeitnow"
    assert parsed["work_mode"] == "hybrid"
    assert parsed["employment_type"] == "full_time"
    assert parsed["experience_level"] == "Mid-level"


def test_multi_source_fault_isolation_continues_when_one_api_fails():
    class HealthySource(JobSource):
        name = "jooble"
        requires_auth = True

        def is_configured(self) -> bool:
            return True

        def is_enabled(self) -> bool:
            return True

        def fetch(self, query: JobSearchQuery, client=None) -> SourceFetchResult:
            return SourceFetchResult(
                source="jooble",
                status="ok",
                postings=[
                    {
                        "posting_id": "j-1",
                        "title": query.job_title,
                        "company": "HealthyCo",
                        "location": query.location,
                        "description": "SQL and Python",
                        "source": "jooble",
                        "sources": ["jooble"],
                        "job_url": "https://jooble.org/jdp/1",
                    }
                ],
                api_total_reported=10,
            )

    class FailingSource(JobSource):
        name = "adzuna"
        requires_auth = True

        def is_configured(self) -> bool:
            return True

        def is_enabled(self) -> bool:
            return True

        def fetch(self, query: JobSearchQuery, client=None) -> SourceFetchResult:
            raise RuntimeError("Simulated Adzuna outage")

    res = fetch_jobs_multi_source(
        JobSearchQuery(job_title="Data Analyst", location="Bangalore", country_code="in"),
        source_instances=[FailingSource(), HealthySource()],
    )
    assert res["status"] == "ok"
    assert res["retrieved_count"] == 1
    assert res["providers_used"] == ["jooble"]
    statuses = {s["source"]: s["status"] for s in res["source_statuses"]}
    assert statuses == {"adzuna": "error", "jooble": "ok"}


def test_smart_deduplication_keeps_best_quality_and_merges_sources():
    postings = [
        # Lower quality snippet on Jooble
        {
            "posting_id": "j1",
            "title": "Senior Data Analyst",
            "company": "Target Corporation",
            "location": "Bangalore",
            "description": "SQL required.",
            "job_url": "https://jooble.org/jdp/999",
            "source": "jooble",
            "sources": ["jooble"],
        },
        # Richer duplicate on Adzuna (different URL, same company+title+location)
        {
            "posting_id": "a1",
            "title": "Senior Data Analyst",
            "company": "Target Corp",
            "location": "Bengaluru, Karnataka",
            "description": "Requires SQL, Python, Tableau, and Power BI. " * 10,
            "salary_min": 1200000.0,
            "salary_max": 1800000.0,
            "salary_currency": "INR",
            "salary_period": "annual",
            "job_url": "https://www.adzuna.in/details/555",
            "source": "adzuna",
            "sources": ["adzuna"],
        },
        # Distinct job at the SAME company -> must NOT be removed
        {
            "posting_id": "a2",
            "title": "Staff Machine Learning Engineer",
            "company": "Target Corp",
            "location": "Bengaluru, Karnataka",
            "description": "PyTorch and Kubernetes.",
            "job_url": "https://www.adzuna.in/details/556",
            "source": "adzuna",
            "sources": ["adzuna"],
        },
    ]
    unique, dups = deduplicate_job_postings(postings)
    assert dups == 1
    assert len(unique) == 2
    merged_analyst = next(p for p in unique if "Data Analyst" in p["title"])
    assert set(merged_analyst["sources"]) == {"jooble", "adzuna"}
    assert merged_analyst["salary_min"] == 1200000.0


def test_advanced_analytics_distributions_average_cooccurrence_and_history(tmp_path):
    postings = [
        {
            "posting_id": "1",
            "title": "Senior Data Analyst",
            "company": "Alpha",
            "location": "Bangalore",
            "description": "SQL, Python, Power BI, 5+ years experience. Remote.",
            "salary_min": 1000000.0,
            "salary_max": 1400000.0,
            "salary_currency": "INR",
            "salary_period": "annual",
            "work_mode": "remote",
            "experience_level": "Senior",
            "employment_type": "full_time",
            "source": "adzuna",
            "sources": ["adzuna"],
            "job_url": "https://example.com/1",
        },
        {
            "posting_id": "2",
            "title": "Data Analyst",
            "company": "Beta",
            "location": "Bangalore",
            "description": "SQL, Python, Tableau. Hybrid.",
            "salary_min": 800000.0,
            "salary_max": 1000000.0,
            "salary_currency": "INR",
            "salary_period": "annual",
            "work_mode": "hybrid",
            "experience_level": "Mid-level",
            "employment_type": "full_time",
            "source": "jooble",
            "sources": ["jooble"],
            "job_url": "https://example.com/2",
        },
        {
            "posting_id": "3",
            "title": "Junior Data Analyst",
            "company": "Gamma",
            "location": "Bangalore",
            "description": "SQL, Excel. On-site contract.",
            "salary_min": 600000.0,
            "salary_max": 600000.0,
            "salary_currency": "INR",
            "salary_period": "annual",
            "work_mode": "onsite",
            "experience_level": "Entry / Junior",
            "employment_type": "contract",
            "source": "adzuna",
            "sources": ["adzuna", "jooble"],
            "job_url": "https://example.com/3",
        },
    ]
    demand, salary, skills, cooccurrence = run_quantitative_analysis(
        unique_postings=postings,
        api_total_reported=50,
        postings_retrieved=4,
        duplicates_removed=1,
        preferred_currency="INR",
        source_statuses=[
            {"source": "adzuna", "status": "ok", "retrieved_count": 2, "api_total_reported": 30},
            {"source": "jooble", "status": "ok", "retrieved_count": 2, "api_total_reported": 20},
        ],
    )
    assert demand.unique_companies_count == 3
    assert demand.work_mode_distribution == {"Remote": 1, "Hybrid": 1, "On-site": 1}
    assert demand.employment_type_distribution == {"Full-time": 2, "Contract": 1}
    assert demand.source_distribution == {"adzuna": 2, "jooble": 2}
    assert salary.sufficient_data is True
    assert salary.median == 900000.0
    assert salary.average == 900000.0
    assert any(pair["pair"] == "Python + SQL" and pair["cooccurrence_count"] == 2 for pair in cooccurrence)

    # First run -> Insufficient historical data; second run -> comparison available
    h1 = record_and_compare_history(role="Data Analyst", location="Bangalore", skills=skills, unique_count=3, history_dir=str(tmp_path))
    assert h1["available"] is False
    assert "insufficient historical data" in h1["message"].lower()

    h2 = record_and_compare_history(role="Data Analyst", location="Bangalore", skills=skills, unique_count=3, history_dir=str(tmp_path))
    assert h2["available"] is True
    assert h2["prior_snapshots"] == 1


def test_job_recommendations_scoring_and_disclaimer():
    postings = [
        {
            "title": "Data Analyst",
            "company": "IdealCo",
            "location": "Bangalore",
            "description": "SQL, Python, Power BI. Remote.",
            "salary_min": 1200000.0,
            "salary_max": 1600000.0,
            "salary_currency": "INR",
            "salary_period": "annual",
            "work_mode": "remote",
            "experience_level": "Mid-level",
            "employment_type": "full_time",
            "source": "adzuna",
            "sources": ["adzuna"],
            "job_url": "https://example.com/ideal",
        },
        {
            "title": "Java Architect",
            "company": "OtherCo",
            "location": "London",
            "description": "Java and Spring Boot. On-site.",
            "work_mode": "onsite",
            "experience_level": "Lead / Principal",
            "employment_type": "contract",
            "source": "jooble",
            "sources": ["jooble"],
            "job_url": "https://example.com/other",
        },
    ]
    prefs = CandidatePreferences(
        skills=["SQL", "Python"],
        experience_level="Mid-level",
        preferred_location="Bangalore",
        expected_salary_min=1000000.0,
        preferred_currency="INR",
        employment_type="full_time",
        work_mode="remote",
    )
    rec = recommend_jobs(postings, prefs)
    assert rec["recommendations"][0]["company"] == "IdealCo"
    assert rec["recommendations"][0]["match_score"] > rec["recommendations"][1]["match_score"]
    assert "does not guarantee" in rec["disclaimer"].lower()


def test_exports_csv_pdf_and_specialized_reports():
    postings = [
        {
            "posting_id": "1",
            "title": "Data Analyst",
            "company": "Acme",
            "location": "Bangalore",
            "description": "SQL and Python.",
            "salary_min": 1000000.0,
            "salary_max": 1400000.0,
            "salary_currency": "INR",
            "salary_period": "annual",
            "work_mode": "hybrid",
            "experience_level": "Mid-level",
            "employment_type": "full_time",
            "skills": ["Python", "SQL"],
            "source": "adzuna",
            "sources": ["adzuna", "jooble"],
            "date_posted": "2026-12-10T00:00:00Z",
            "job_url": "https://example.com/1",
        },
        {
            "posting_id": "2",
            "title": "Data Analyst",
            "company": "Beta",
            "location": "Bangalore",
            "description": "SQL and Tableau.",
            "salary_min": 900000.0,
            "salary_max": 1100000.0,
            "salary_currency": "INR",
            "salary_period": "annual",
            "source": "jooble",
            "sources": ["jooble"],
            "job_url": "https://example.com/2",
        },
        {
            "posting_id": "3",
            "title": "Data Analyst",
            "company": "Gamma",
            "location": "Bangalore",
            "description": "SQL and Power BI.",
            "salary_min": 1100000.0,
            "salary_max": 1300000.0,
            "salary_currency": "INR",
            "salary_period": "annual",
            "source": "adzuna",
            "sources": ["adzuna"],
            "job_url": "https://example.com/3",
        },
    ]
    demand, salary, skills, cooccurrence = run_quantitative_analysis(
        postings, 10, 3, 0, preferred_currency="INR"
    )
    class _BrokenLLM:
        def with_structured_output(self, _cls):
            raise RuntimeError("offline unit test")

    brief = synthesize_market_brief(
        role="Data Analyst",
        location="Bangalore",
        original_request="Data Analyst, Bangalore",
        clarification_questions=[],
        clarification_answers={},
        search_queries=["Attempt 1: Data Analyst @ Bangalore"],
        search_attempts=1,
        demand=demand,
        salary=salary,
        skills=skills,
        skill_cooccurrence=cooccurrence,
        merged_batches={},
        unique_postings=postings,
        assumptions=[],
        missing_data=[],
        api_limitations=[],
        errors=[],
        audit_log=["Run complete"],
        llm=_BrokenLLM(),
    )
    # synthesize_market_brief handles llm=None by falling back cleanly when needed? Wait: if GOOGLE_API_KEY is unset it falls back!
    csv_out = export_postings_csv(postings, brief)
    assert "Data Analyst" in csv_out and "adzuna; jooble" in csv_out

    pdf_bytes = export_market_brief_pdf(brief, postings)
    assert pdf_bytes.startswith(b"%PDF-")

    src_rep = export_source_comparison_report(brief)
    assert "Job-Source Comparison Report" in src_rep

    sk_rep = export_skills_demand_report(brief)
    assert "Skills-Demand Report" in sk_rep

    sal_rep = export_salary_analysis_report(brief)
    assert "Salary Analysis Report" in sal_rep and "Average" in sal_rep


def test_source_status_separation_and_placeholder_sanitization():
    q = JobSearchQuery(
        job_title="Data Analyst",
        location="Bangalore",
        employment_type="Full-Time",
        work_mode="Not specified",
        company_name="None",
        seniority="Any",
        salary_min=0,
    )
    assert q.employment_type == "full_time"
    assert q.work_mode == ""
    assert q.company_name == ""
    assert q.seniority == ""
    assert q.salary_min is None

    statuses = [
        {"source": "adzuna", "configured": True, "enabled": True, "status": "ok", "retrieved_count": 20},
        {"source": "arbeitnow", "configured": True, "enabled": True, "status": "ok", "retrieved_count": 0},
        {"source": "jooble", "configured": True, "enabled": True, "status": "error", "error_type": "rate_limit", "retrieved_count": 0},
        {"source": "theirstack", "configured": False, "enabled": False, "status": "skipped", "error_type": "missing_credentials", "retrieved_count": 0},
        {"source": "remotive", "configured": True, "enabled": True, "status": "error", "error_type": "timeout", "retrieved_count": 0},
    ]
    demand = compute_demand_summary([], None, 0, 0, source_statuses=statuses)
    by_src = {r["source"]: r for r in demand.source_comparison}
    assert by_src["adzuna"]["detailed_status"] == "jobs_retrieved"
    assert by_src["arbeitnow"]["detailed_status"] == "no_matching_jobs"
    assert by_src["jooble"]["detailed_status"] == "rate_limited"
    assert by_src["theirstack"]["detailed_status"] == "authentication_failed"
    assert by_src["remotive"]["detailed_status"] == "request_failed"


def test_salary_currency_normalization_sample_size_and_100pct_match_guard():
    postings = [
        {"salary_min": 1000000, "salary_max": 1200000, "salary_currency": "₹", "salary_period": "annual"},
        {"salary_min": 1200000, "salary_max": 1400000, "salary_currency": "Rs.", "salary_period": "annual"},
        {"salary_min": 1400000, "salary_max": 1600000, "salary_currency": "INR", "salary_period": "annual"},
        {"salary_min": 80000, "salary_max": 100000, "salary_currency": "INR", "salary_period": "monthly"},
    ]
    sal = analyze_compensation(postings, preferred_currency="INR")
    assert sal.sufficient_data is True
    assert sal.currency == "INR"
    assert sal.period == "annual"
    assert sal.sample_size == 3
    assert sal.period_breakdown == {"INR/annual": 3, "INR/monthly": 1}

    # Partial/undisclosed posting must NEVER score 100%
    rec_partial = recommend_jobs(
        [
            {
                "title": "Data Analyst",
                "company": "Acme",
                "location": "Bangalore",
                "description": "SQL required",
                "work_mode": "unknown",
                "job_url": "https://example.com/1",
            }
        ],
        CandidatePreferences(skills=["SQL"], preferred_location="Bangalore", work_mode="remote"),
    )
    assert rec_partial["recommendations"][0]["match_score"] < 100.0

    # All selected criteria explicitly verified -> 100% allowed
    rec_exact = recommend_jobs(
        [
            {
                "title": "Data Analyst",
                "company": "Acme",
                "location": "Bangalore",
                "description": "SQL required. Remote.",
                "work_mode": "remote",
                "job_url": "https://example.com/2",
            }
        ],
        CandidatePreferences(skills=["SQL"], preferred_location="Bangalore", work_mode="remote"),
    )
    assert rec_exact["recommendations"][0]["match_score"] == 100.0
    assert rec_exact["recommendations"][0]["criteria_verified"] == "3/3"

    # URL sanitization never fabricates URLs and blocks unsafe schemes
    assert sanitize_job_url("https://example.com/job/1") == "https://example.com/job/1"
    assert sanitize_job_url("javascript:alert(1)") is None
    assert sanitize_job_url("") is None


def test_location_classification_skill_separation_outlook_and_7_criteria_recommendation():
    # 1. Location intelligence
    loc_postings = [
        {"location": "Bangalore, Karnataka", "work_mode": "onsite"},
        {"location": "Hyderabad, Telangana", "work_mode": "onsite"},
        {"location": "Remote - India", "work_mode": "remote"},
        {"location": "Worldwide", "work_mode": "remote"},
        {"location": "Austin, Texas", "work_mode": "onsite"},
        {"location": "", "work_mode": "unknown"},
    ]
    loc_summary = summarize_location_intelligence(
        loc_postings, searched_location="Bangalore", searched_country_code="in"
    )
    assert loc_summary == {
        "In Searched City": 1,
        "Elsewhere in Searched Country": 1,
        "Country-Restricted Remote": 1,
        "Worldwide Remote": 1,
        "Outside Searched Country": 1,
        "Unspecified": 1,
    }

    # 2. Skill extraction separates required, preferred, mentioned, and title keywords
    skills = analyze_skills(
        [
            {
                "title": "Python Backend Engineer",
                "description": (
                    "We build cloud platforms with AWS. "
                    "Required: Docker, Communication skills. "
                    "Nice to have: Kubernetes."
                ),
            }
        ],
        top_n=10,
    )
    by_sk = {s.skill_name: s for s in skills}
    assert by_sk["Docker"].required_count == 1
    assert by_sk["Kubernetes"].preferred_count == 1
    assert by_sk["AWS"].mentioned_count == 1
    assert by_sk["Python"].title_keyword_count == 1
    assert by_sk["Python"].required_count == 0
    # Soft skills are never inflated as required technical skills
    assert by_sk["Communication"].skill_category == "soft"
    assert by_sk["Communication"].required_count == 0

    # 3. 7-criteria recommendation & location-only 100% block
    loc_only = recommend_jobs(
        [{"title": "Office Assistant", "company": "Co", "location": "Bangalore", "description": "Admin"}],
        CandidatePreferences(preferred_location="Bangalore"),
    )
    assert loc_only["recommendations"][0]["match_score"] < 100.0

    multi_rec = recommend_jobs(
        [
            {
                "title": "Machine Learning Engineer",
                "company": "AI Corp",
                "location": "Bangalore",
                "description": "PyTorch, Python, AWS. Nice to have: Docker. Full-time hybrid.",
                "work_mode": "hybrid",
                "experience_level": "Senior",
                "employment_type": "full_time",
                "job_url": "https://example.com/ml",
            }
        ],
        CandidatePreferences(
            target_role="Machine Learning Engineer",
            skills=["PyTorch", "Python"],
            preferred_skills=["Docker"],
            preferred_location="Bangalore",
            experience_level="Senior",
            work_mode="hybrid",
            employment_type="full_time",
        ),
    )
    top = multi_rec["recommendations"][0]
    assert top["criteria_evaluated"] == 7
    assert top["criteria_verified"] == "7/7"
    assert top["match_score"] == 100.0
    assert top["unavailable_fields"] == []
