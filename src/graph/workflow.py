"""LangGraph StateGraph construction with MemorySaver checkpointing and optional Store."""

from __future__ import annotations

from functools import partial
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from src.graph.nodes import (
    analyse_batch,
    analyse_market,
    approve_search_plan,
    broaden_search,
    check_posting_count,
    check_request_clarity,
    clarify_request,
    deduplicate_postings,
    fetch_job_postings,
    generate_market_brief,
    handle_errors,
    intake_request,
    plan_search,
)
from src.graph.routing import (
    route_after_fetch,
    route_after_intake,
    route_after_plan,
    route_on_clarity,
    route_on_posting_count,
    route_to_batch_analysis,
)
from src.state import MarketScoutState


def create_default_checkpointer() -> MemorySaver:
    """Create the default in-memory checkpointer for HITL pause/resume."""
    return MemorySaver()


def create_default_store() -> InMemoryStore:
    """Create the default LangGraph Store for cross-run user preferences."""
    return InMemoryStore()


def build_scout_graph(
    *,
    checkpointer: Any | None = None,
    store: Any | None = None,
    llm: Any | None = None,
    tools: list[Any] | None = None,
) -> Any:
    """Build and compile the Talent Market Scout LangGraph StateGraph.

    Accepts optional `llm`, `tools`, `checkpointer`, and `store` parameters for
    clean dependency injection in automated tests and Streamlit sessions.
    """
    active_checkpointer = checkpointer if checkpointer is not None else create_default_checkpointer()
    active_store = store if store is not None else create_default_store()

    builder = StateGraph(MarketScoutState)

    # Register all explicitly separated workflow nodes.
    builder.add_node("intake_request", partial(intake_request, store=active_store))
    builder.add_node("check_request_clarity", partial(check_request_clarity, llm=llm))
    builder.add_node("clarify_request", partial(clarify_request, llm=llm))
    builder.add_node("plan_search", partial(plan_search, llm=llm))
    builder.add_node("approve_search_plan", approve_search_plan)
    builder.add_node("fetch_job_postings", partial(fetch_job_postings, llm=llm, tools=tools))
    builder.add_node("deduplicate_postings", deduplicate_postings)
    builder.add_node("check_posting_count", check_posting_count)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("analyse_market", analyse_market)
    builder.add_node("analyse_batch", partial(analyse_batch, llm=llm))
    builder.add_node(
        "generate_market_brief",
        partial(generate_market_brief, llm=llm, store=active_store),
    )
    builder.add_node("handle_errors", handle_errors)

    # Edges and conditional routing decisions.
    builder.add_edge(START, "intake_request")
    builder.add_conditional_edges(
        "intake_request",
        route_after_intake,
        {
            "check_request_clarity": "check_request_clarity",
            "handle_errors": "handle_errors",
        },
    )
    builder.add_conditional_edges(
        "check_request_clarity",
        route_on_clarity,
        {
            "plan_search": "plan_search",
            "clarify_request": "clarify_request",
        },
    )
    builder.add_edge("clarify_request", "plan_search")
    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {
            "approve_search_plan": "approve_search_plan",
            "fetch_job_postings": "fetch_job_postings",
        },
    )
    builder.add_edge("approve_search_plan", "fetch_job_postings")
    builder.add_conditional_edges(
        "fetch_job_postings",
        route_after_fetch,
        {
            "deduplicate_postings": "deduplicate_postings",
            "handle_errors": "handle_errors",
        },
    )
    builder.add_edge("deduplicate_postings", "check_posting_count")
    builder.add_conditional_edges(
        "check_posting_count",
        route_on_posting_count,
        {
            "analyse_market": "analyse_market",
            "broaden_search": "broaden_search",
        },
    )
    builder.add_edge("broaden_search", "fetch_job_postings")
    builder.add_conditional_edges(
        "analyse_market",
        route_to_batch_analysis,
        ["analyse_batch", "generate_market_brief"],
    )
    builder.add_edge("analyse_batch", "generate_market_brief")
    builder.add_edge("generate_market_brief", END)
    builder.add_edge("handle_errors", END)

    return builder.compile(checkpointer=active_checkpointer, store=active_store)
