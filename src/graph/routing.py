"""Conditional routing functions for the Talent Market Scout StateGraph."""

from __future__ import annotations

from langgraph.types import Send

from src.config import get_settings
from src.services.analysis_service import split_postings_into_batches
from src.state import MarketScoutState


def route_after_intake(state: MarketScoutState) -> str:
    """Route to handle_errors if intake failed validation, else check_request_clarity."""
    if state.get("fatal_error"):
        return "handle_errors"
    return "check_request_clarity"


def route_on_clarity(state: MarketScoutState) -> str:
    """Decision 1: Route to clarify_request (HITL pause) if ambiguous, else plan_search."""
    if state.get("is_request_clear", False):
        return "plan_search"
    return "clarify_request"


def route_after_plan(state: MarketScoutState) -> str:
    """Optional recommended Decision: pause for plan approval if enabled, else fetch."""
    if state.get("require_plan_approval") and not state.get("plan_approved", False):
        return "approve_search_plan"
    return "fetch_job_postings"


def route_after_fetch(state: MarketScoutState) -> str:
    """Route to handle_errors if fetching hit a fatal configuration error, else deduplicate."""
    if state.get("fatal_error"):
        return "handle_errors"
    return "deduplicate_postings"


def route_on_posting_count(state: MarketScoutState) -> str:
    """Decision 2: Route to analyse_market if enough postings (or retries used up), else broaden_search."""
    if state.get("enough_postings", False):
        return "analyse_market"
    return "broaden_search"


def route_to_batch_analysis(state: MarketScoutState) -> list[Send] | str:
    """Fan out postings into batches via LangGraph Send API (or skip straight to brief if 0)."""
    unique = state.get("unique_job_postings") or []
    if not unique:
        return "generate_market_brief"

    settings = get_settings()
    batch_size = settings.analysis_batch_size
    batches = split_postings_into_batches(unique, batch_size=batch_size)
    role = state.get("job_role") or state.get("user_request") or "Role"
    location = state.get("location") or "Location"

    return [
        Send(
            "analyse_batch",
            {
                "batch_index": idx,
                "total_batches": len(batches),
                "job_role": role,
                "location": location,
                "postings_batch": batch,
            },
        )
        for idx, batch in enumerate(batches)
    ]
