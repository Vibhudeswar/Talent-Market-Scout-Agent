"""End-to-end LangGraph workflow tests: clear path, max-2 retries, >200 batch Send API, and errors."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool

from src.graph.workflow import build_scout_graph
from src.schemas import (
    BatchInsightExtraction,
    BriefNarrativeDraft,
    ClarityAssessment,
    HiringOutlook,
    Insight,
    Recommendation,
    SearchPlan,
)


class FakeWorkflowLLM:
    def with_structured_output(self, schema_cls: type[Any]) -> RunnableLambda:
        def _invoke(messages: Any) -> Any:
            name = schema_cls.__name__
            if name == "ClarityAssessment":
                return ClarityAssessment(
                    is_clear=True,
                    reasoning="Specific role and city.",
                    parsed_role="Data Analyst",
                    parsed_location="Bangalore",
                    questions=[],
                )
            if name == "SearchPlan":
                return SearchPlan(
                    primary_title="Data Analyst",
                    alternative_titles=["Business Data Analyst", "Reporting Analyst"],
                    location="Bangalore",
                    country_code="in",
                    date_range_days=30,
                    target_postings=50,
                    rationale="Standard Bangalore Data Analyst search.",
                )
            if name == "BatchInsightExtraction":
                return BatchInsightExtraction(
                    batch_index=0,
                    posting_count=50,
                    key_themes=["SQL and Python dominate"],
                    role_title_variants_observed=["Data Analyst"],
                    seniority_signals=["2-4 years"],
                    additional_skills_observed=["SQL"],
                    evidence_posting_ids=["id-1"],
                )
            if name == "BriefNarrativeDraft":
                return BriefNarrativeDraft(
                    summary="Data Analyst hiring in Bangalore is active with strong SQL and Python demand.",
                    insights=[
                        Insight(
                            finding="SQL is the most requested skill.",
                            confidence="High",
                            supporting_postings_count=20,
                            evidence="Observed across retrieved postings.",
                            source_urls=["https://example.com/1"],
                        )
                    ],
                    recommendations=Recommendation(
                        suggested_job_title="Data Analyst",
                        suggested_salary_band="INR 800,000 - 1,400,000",
                        salary_band_supported=True,
                        top_skills_to_highlight=["SQL", "Python"],
                        rationale="Based on observed data.",
                    ),
                    hiring_outlook=HiringOutlook(
                        outlook="Competitive",
                        reason="Active hiring across multiple companies.",
                    ),
                )
            raise AssertionError(f"Unexpected schema {name}")

        return RunnableLambda(_invoke)

    def bind_tools(self, _tools: list[Any]) -> RunnableLambda:
        def _invoke(messages: Any) -> AIMessage:
            has_tool_msg = any(getattr(m, "type", "") == "tool" for m in messages)
            if not has_tool_msg:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_jobs",
                            "args": {"job_title": "Data Analyst", "location": "Bangalore"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                )
            return AIMessage(content="Done.")

        return RunnableLambda(_invoke)


def _mock_tool_returning(total_items: int, api_error: bool = False):
    call_counter = {"n": 0}

    @tool
    def search_jobs(
        job_title: str,
        location: str = "",
        country_code: str = "",
        max_days_old: int = 30,
        results_limit: int = 50,
        employment_type: str = "",
    ) -> dict[str, Any]:
        """Mock search_jobs tool."""
        call_counter["n"] += 1
        if api_error:
            return {
                "status": "error",
                "error_type": "rate_limit",
                "message": "HTTP 429 rate limit",
                "api_total_reported": None,
                "postings": [],
            }
        postings = [
            {
                "posting_id": f"call{call_counter['n']}-id-{i}",
                "title": job_title,
                "company": f"Employer {i % 5}",
                "location": location or "Bangalore",
                "description": "Requires SQL, Python, and Tableau.",
                "salary_min": 800000.0,
                "salary_max": 1400000.0,
                "salary_currency": "INR",
                "salary_period": "annual",
                "date_posted": "2026-12-10T00:00:00Z",
                "employment_type": "full_time",
                "category": "IT Jobs",
                "job_url": f"https://example.com/{call_counter['n']}/{i}",
                "source": "adzuna",
            }
            for i in range(1, total_items + 1)
        ]
        return {
            "status": "ok",
            "api_total_reported": total_items * 2,
            "retrieved_count": len(postings),
            "postings": postings,
            "warnings": [],
        }

    return search_jobs


def test_clear_request_skips_clarification_and_completes():
    graph = build_scout_graph(llm=FakeWorkflowLLM(), tools=[_mock_tool_returning(15)])
    res = graph.invoke(
        {"user_request": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "clear-1"}},
    )
    assert "__interrupt__" not in res
    assert res["is_request_clear"] is True
    assert res["clarification_questions"] == []
    assert res["search_attempt"] == 1
    demand = res["market_brief"]["demand_summary"]
    assert demand["unique_postings_analysed"] == 15
    assert demand["location_distribution"] == {"Bangalore": 15}
    assert demand["category_distribution"] == {"IT Jobs": 15}
    assert len(res["market_brief"]["run_notes"]["search_queries"]) == 1


def test_search_broadening_stops_at_max_two_retries():
    # Return only 2 postings per call (< default threshold 10), triggering retry 1 and retry 2, then stopping.
    graph = build_scout_graph(llm=FakeWorkflowLLM(), tools=[_mock_tool_returning(2)])
    res = graph.invoke(
        {"user_request": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "retry-cap-1"}},
    )
    # 1 initial search + 2 broadening retries = 3 total attempts (never > 3)
    assert res["search_attempt"] == 3
    assert len(res["broadening_history"]) == 2
    assert res["market_brief"]["demand_summary"]["unique_postings_analysed"] == 6
    assert any(
        "small sample" in a.lower()
        for a in res["market_brief"]["run_notes"]["assumptions"]
    )


def test_large_dataset_over_200_postings_processed_in_batches_via_send():
    # 220 postings with batch_size=50 -> 5 Send batches
    graph = build_scout_graph(llm=FakeWorkflowLLM(), tools=[_mock_tool_returning(220)])
    res = graph.invoke(
        {"user_request": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "large-220"}},
    )
    assert res["market_brief"]["demand_summary"]["unique_postings_analysed"] == 220
    assert len(res["batch_analyses"]) == 5
    assert res["analysis_results"]["batches_merged"] == 5


def test_api_error_does_not_crash_and_records_honest_failure():
    graph = build_scout_graph(llm=FakeWorkflowLLM(), tools=[_mock_tool_returning(0, api_error=True)])
    res = graph.invoke(
        {"user_request": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "api-error-1"}},
    )
    assert res["search_attempt"] == 3
    assert res["market_brief"]["demand_summary"]["unique_postings_analysed"] == 0
    assert res["market_brief"]["hiring_outlook"]["outlook"] == "Insufficient evidence"
    assert any("HTTP 429" in e for e in res["market_brief"]["run_notes"]["errors"])


def test_missing_llm_key_halts_cleanly_at_handle_errors(monkeypatch):
    from src.config import clear_settings_cache

    monkeypatch.setenv("LLM_PROVIDER", "google")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    clear_settings_cache()

    # Pass llm=None so fetch_job_postings hits missing GOOGLE_API_KEY and halts in handle_errors
    graph = build_scout_graph(tools=[_mock_tool_returning(0)])
    res = graph.invoke(
        {"user_request": "Data Analyst, Bangalore"},
        config={"configurable": {"thread_id": "missing-llm-key"}},
    )
    assert res["fatal_error"] is not None
    assert "GOOGLE_API_KEY" in res["fatal_error"]
    assert res["market_brief"]["hiring_outlook"]["outlook"] == "Insufficient evidence"
    assert res["search_attempt"] == 1


def test_empty_request_routes_to_handle_errors():
    graph = build_scout_graph(llm=FakeWorkflowLLM(), tools=[_mock_tool_returning(0)])
    res = graph.invoke(
        {"user_request": "   "},
        config={"configurable": {"thread_id": "empty-req"}},
    )
    assert res["fatal_error"] is not None
    assert res["market_brief"] is not None
    assert "could not complete" in res["market_brief"]["summary"].lower()
