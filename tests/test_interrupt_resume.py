"""Tests for LangGraph human-in-the-loop interrupt(), Command(resume=...), checkpointing, and Store."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langgraph.types import Command

from src.graph.nodes import _ClarifiedTarget
from src.graph.workflow import (
    build_scout_graph,
    create_default_checkpointer,
    create_default_store,
)
from src.schemas import (
    BatchInsightExtraction,
    BriefNarrativeDraft,
    ClarityAssessment,
    HiringOutlook,
    Insight,
    Recommendation,
    SearchPlan,
)


class FakeScoutLLM:
    """Deterministic fake LLM supporting both `with_structured_output` and `bind_tools`."""

    def __init__(self, *, is_clear: bool = False):
        self.is_clear = is_clear
        self.tool_round = 0

    def with_structured_output(self, schema_cls: type[Any]) -> RunnableLambda:
        def _invoke(_messages: Any) -> Any:
            name = schema_cls.__name__
            if name == "ClarityAssessment":
                if self.is_clear:
                    return ClarityAssessment(
                        is_clear=True,
                        reasoning="Specific role and city.",
                        parsed_role="Data Analyst",
                        parsed_location="Bangalore",
                        questions=[],
                    )
                return ClarityAssessment(
                    is_clear=False,
                    reasoning="Both 'Engineer' and 'Texas' are too broad.",
                    parsed_role="Engineer",
                    parsed_location="Texas",
                    questions=[
                        "Which engineering discipline (e.g., Software, Mechanical, Civil)?",
                        "Should we target all of Texas or a specific city like Austin?",
                    ],
                )
            if name == "_ClarifiedTarget":
                return _ClarifiedTarget(
                    job_role="Software Engineer",
                    location="Austin, Texas",
                    currency="USD",
                )
            if name == "SearchPlan":
                return SearchPlan(
                    primary_title="Software Engineer",
                    alternative_titles=["Backend Engineer"],
                    location="Austin, Texas",
                    country_code="us",
                    date_range_days=30,
                    target_postings=20,
                    rationale="Targeted post-clarification search.",
                )
            if name == "BatchInsightExtraction":
                return BatchInsightExtraction(
                    batch_index=0,
                    posting_count=12,
                    key_themes=["Python and cloud skills are common."],
                    role_title_variants_observed=["Software Engineer"],
                    seniority_signals=["Mid to Senior"],
                    additional_skills_observed=["Python"],
                    evidence_posting_ids=["job-1"],
                )
            if name == "BriefNarrativeDraft":
                return BriefNarrativeDraft(
                    summary="Software Engineer hiring in Austin, Texas shows steady activity across 12 unique postings.",
                    insights=[
                        Insight(
                            finding="Python is frequently requested.",
                            confidence="Medium",
                            supporting_postings_count=10,
                            evidence="Observed in 10 of 12 postings.",
                            source_urls=["https://example.com/job/1"],
                        )
                    ],
                    recommendations=Recommendation(
                        suggested_job_title="Software Engineer",
                        suggested_salary_band="$120,000 – $150,000 (annual)",
                        salary_band_supported=True,
                        top_skills_to_highlight=["Python", "SQL"],
                        rationale="Grounded in observed postings.",
                    ),
                    hiring_outlook=HiringOutlook(
                        outlook="Competitive",
                        reason="Multiple employers competing for Python talent in Austin.",
                    ),
                )
            raise AssertionError(f"Unexpected schema {name}")

        return RunnableLambda(_invoke)

    def bind_tools(self, _tools: list[Any]) -> RunnableLambda:
        def _invoke(messages: Any) -> AIMessage:
            # First turn emits tool_call; second turn (after ToolMessage) finishes.
            has_tool_msg = any(getattr(m, "type", "") == "tool" for m in messages)
            if not has_tool_msg:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_jobs",
                            "args": {"job_title": "Software Engineer", "location": "Austin, Texas"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                )
            return AIMessage(content="Tool search completed.")

        return RunnableLambda(_invoke)


def _make_mock_tool(count: int = 12):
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
        postings = [
            {
                "posting_id": f"job-{i}",
                "title": job_title,
                "company": f"Company {i % 4}",
                "location": location or "Austin, Texas",
                "description": "Looking for Python, SQL, and AWS experience.",
                "salary_min": 115000.0 + (i * 1000),
                "salary_max": 145000.0 + (i * 1000),
                "salary_currency": "USD",
                "salary_period": "annual",
                "date_posted": "2026-12-10T00:00:00Z",
                "employment_type": "full_time",
                "job_url": f"https://example.com/job/{i}",
                "source": "adzuna",
            }
            for i in range(1, count + 1)
        ]
        return {
            "status": "ok",
            "api_total_reported": count * 3,
            "retrieved_count": len(postings),
            "postings": postings,
            "warnings": [],
        }

    return search_jobs


def test_ambiguous_request_pauses_and_resumes_same_thread_with_store():
    checkpointer = create_default_checkpointer()
    store = create_default_store()
    graph = build_scout_graph(
        checkpointer=checkpointer,
        store=store,
        llm=FakeScoutLLM(is_clear=False),
        tools=[_make_mock_tool(12)],
    )

    config = {"configurable": {"thread_id": "thread-ambiguous-1"}}

    # Step 1: Initial invocation pauses at clarify_request
    paused_result = graph.invoke(
        {"user_request": "Engineer, Texas", "user_id": "recruiter_alice"},
        config=config,
    )

    assert "__interrupt__" in paused_result
    interrupt_val = paused_result["__interrupt__"][0].value
    assert interrupt_val["type"] == "clarification_needed"
    questions = interrupt_val["questions"]
    assert 1 <= len(questions) <= 3

    # Verify checkpoint state is preserved while paused
    snapshot = graph.get_state(config)
    assert snapshot.values["user_request"] == "Engineer, Texas"
    assert snapshot.values["is_request_clear"] is False
    assert snapshot.values["search_attempt"] == 0

    # Step 2: Resume on the exact same thread using Command(resume=...)
    answers = {
        questions[0]: "Software Engineer",
        questions[1]: "Austin, Texas",
    }
    resumed_result = graph.invoke(Command(resume=answers), config=config)

    assert "__interrupt__" not in resumed_result
    assert resumed_result["job_role"] == "Software Engineer"
    assert resumed_result["location"] == "Austin, Texas"
    assert resumed_result["clarification_answers"] == answers
    assert resumed_result["search_attempt"] == 1
    assert resumed_result["market_brief"] is not None
    assert resumed_result["market_brief"]["run_notes"]["clarification_questions"] == questions
    assert resumed_result["market_brief"]["run_notes"]["clarification_answers"] == answers

    # Verify LangGraph Store persisted user currency preference for future runs
    stored = store.get(("user_preferences", "recruiter_alice"), "scout_prefs")
    assert stored is not None
    assert stored.value["currency"] == "USD"


def test_optional_second_pause_for_plan_approval():
    graph = build_scout_graph(
        llm=FakeScoutLLM(is_clear=True),
        tools=[_make_mock_tool(12)],
    )
    config = {"configurable": {"thread_id": "thread-plan-approval"}}

    paused = graph.invoke(
        {"user_request": "Data Analyst, Bangalore", "require_plan_approval": True},
        config=config,
    )
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["type"] == "approve_search_plan"

    final = graph.invoke(
        Command(resume={"primary_title": "Senior Data Analyst"}),
        config=config,
    )
    assert final["search_plan"]["primary_title"] == "Senior Data Analyst"
    assert final["market_brief"] is not None
