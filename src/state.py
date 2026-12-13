"""Typed LangGraph state definitions for the Talent Market Scout Agent."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Optional, TypedDict


class MarketScoutState(TypedDict, total=False):
    """Primary TypedDict state shared across all nodes in the Scout StateGraph.

    Every field has a single clear responsibility so the state is easy to trace
    and explain field-by-field during inspection or live walkthroughs.
    """

    # --- User Request & Intake ---
    # Raw hiring request text (e.g., "Data Analyst, Bangalore" or "Engineer, Texas").
    # Written by: caller / intake_request. Read by: check_request_clarity, generate_market_brief.
    user_request: str

    # Optional user identifier used to read/write long-term preferences in LangGraph Store.
    # Written by: caller / intake_request. Read by: intake_request, generate_market_brief.
    user_id: str

    # Parsed job role / title (e.g., "Data Analyst").
    # Written by: intake_request, check_request_clarity, clarify_request. Read by: plan_search, analyse_market.
    job_role: Optional[str]

    # Parsed target location (e.g., "Bangalore" or "Austin, Texas").
    # Written by: intake_request, check_request_clarity, clarify_request. Read by: plan_search, analyse_market.
    location: Optional[str]

    # Two-letter Adzuna country code derived from location or default settings (e.g., "in", "us").
    # Written by: intake_request, clarify_request, plan_search. Read by: fetch_job_postings.
    country_code: Optional[str]

    # Optional seniority filter/context (e.g., "Senior", "Mid-level", "Junior").
    # Written by: intake_request, check_request_clarity, clarify_request. Read by: plan_search, analyse_market.
    seniority: Optional[str]

    # Optional employment type (e.g., "full_time", "part_time", "contract").
    # Written by: intake_request, check_request_clarity, clarify_request. Read by: plan_search, fetch_job_postings.
    employment_type: Optional[str]

    # Optional work mode (e.g., "remote", "hybrid", "onsite").
    # Written by: intake_request, check_request_clarity, clarify_request. Read by: plan_search, analyse_market.
    work_mode: Optional[str]

    # Preferred output currency for compensation summary (e.g., "INR", "USD", "GBP").
    # Written by: intake_request (including Store lookup), clarify_request. Read by: analyse_market.
    currency: Optional[str]

    # Optional advanced search filters supplied from UI/CLI.
    salary_min: Optional[float]
    salary_max: Optional[float]
    required_skills: list[str]
    company_filter: Optional[str]
    enabled_sources: Optional[list[str]]

    # Optional flag enabling a second HITL pause to approve/edit the search plan before fetching.
    # Defaults to False so clear requests proceed straight through without extra pauses.
    require_plan_approval: bool

    # --- Step 2: Clarity & Human-in-the-Loop Clarification ---
    # Routing flag: True if request has enough specificity to search; False if ambiguous.
    # Written by: check_request_clarity, clarify_request. Read by: clarity routing edge.
    is_request_clear: bool

    # Short explanation of why the request was classified as clear or ambiguous.
    # Written by: check_request_clarity. Read by: clarify_request, run_notes.
    clarity_reasoning: Optional[str]

    # 1-3 targeted clarification questions generated when the request is ambiguous.
    # Written by: check_request_clarity. Read by: clarify_request (interrupt payload), generate_market_brief.
    clarification_questions: list[str]

    # Mapping from clarification question -> user's answer supplied via Command(resume=...).
    # Written by: clarify_request. Read by: plan_search, generate_market_brief.
    clarification_answers: dict[str, str]

    # --- Step 3: Search Planning, Fetching, Deduplication & Retries ---
    # Structured search plan dictionary (primary_title, alternative_titles, location, date_range_days, target_postings).
    # Written by: plan_search, approve_search_plan, broaden_search. Read by: fetch_job_postings.
    search_plan: Optional[dict[str, Any]]

    # Whether the search plan was approved (True by default unless second pause rejects/edits).
    # Written by: plan_search, approve_search_plan. Read by: routing / fetch_job_postings.
    plan_approved: bool

    # Number of search cycles completed (1 = initial search, 2 = retry 1, 3 = retry 2).
    # Written by: intake_request (0), fetch_job_postings (+1). Read by: check_posting_count, generate_market_brief.
    search_attempt: int

    # Maximum search-broadening retries permitted (hard-capped at 2).
    # Written by: intake_request. Read by: check_posting_count, posting-count routing edge.
    maximum_retries: int

    # History of broadening changes applied across retries.
    # Written by: broaden_search. Read by: generate_market_brief.
    broadening_history: list[str]

    # Exact search queries executed by tool calls (accumulated across attempts).
    # Written by: fetch_job_postings. Read by: generate_market_brief.
    search_queries: Annotated[list[str], operator.add]

    # API-specific limitations or fallback provider notices recorded during fetching.
    # Written by: fetch_job_postings. Read by: generate_market_brief.
    api_limitations: Annotated[list[str], operator.add]

    # Per-source execution telemetry across fetch cycles (source, status, count, latency, error).
    source_statuses: Annotated[list[dict[str, Any]], operator.add]

    # Raw postings accumulated across all fetch attempts (dicts matching JobPosting schema).
    # Written by: fetch_job_postings. Read by: deduplicate_postings.
    raw_job_postings: list[dict[str, Any]]

    # Total matching postings reported by the Jobs API across queries (distinct from retrieved count).
    # Written by: fetch_job_postings. Read by: analyse_market, generate_market_brief.
    api_total_reported: Optional[int]

    # Deduplicated postings kept for analysis (dicts matching JobPosting schema).
    # Written by: deduplicate_postings. Read by: check_posting_count, analyse_market, generate_market_brief.
    unique_job_postings: list[dict[str, Any]]

    # Count of raw postings retrieved before deduplication.
    # Written by: deduplicate_postings. Read by: generate_market_brief.
    total_postings: int

    # Count of duplicate postings removed during deduplication.
    # Written by: deduplicate_postings. Read by: analyse_market, generate_market_brief.
    duplicates_removed: int

    # Routing flag: True if enough unique postings are available OR retries are exhausted.
    # Written by: check_posting_count. Read by: posting-count routing edge.
    enough_postings: bool

    # --- Step 4: Market Analysis & Large-Dataset Batching ---
    # Batch analysis partial outputs merged via operator.add (supports LangGraph Send API fan-out).
    # Written by: analyse_batch. Read by: merge_batch_analyses / analyse_market.
    batch_analyses: Annotated[list[dict[str, Any]], operator.add]

    # Computed demand & volume metrics (postings count, recency, top employers).
    # Written by: prepare_analysis / analyse_market. Read by: generate_market_brief.
    demand_data: Optional[dict[str, Any]]

    # Computed compensation statistics (min, max, median, p25, p75, disclosure %, currency, period).
    # Written by: prepare_analysis / analyse_market. Read by: generate_market_brief.
    salary_data: Optional[dict[str, Any]]

    # Extracted & normalized technical skills list (counted once per posting).
    # Written by: prepare_analysis / analyse_market. Read by: generate_market_brief.
    skills_data: Optional[list[dict[str, Any]]]

    # Top co-occurring skill pairs extracted across postings.
    skill_cooccurrence: Optional[list[dict[str, Any]]]

    # Historical snapshot trend comparison for this role/location.
    historical_trends: Optional[dict[str, Any]]

    # Top hiring employers summary list.
    # Written by: prepare_analysis / analyse_market. Read by: generate_market_brief.
    employer_data: Optional[list[dict[str, Any]]]

    # Combined qualitative + quantitative analysis context passed to brief generation.
    # Written by: merge_batch_analyses / analyse_market. Read by: generate_market_brief.
    analysis_results: Optional[dict[str, Any]]

    # --- Step 5: Structured Output & Run Notes ---
    # Validated MarketBrief dictionary serialized from the Pydantic MarketBrief schema.
    # Written by: generate_market_brief, handle_errors. Read by: caller / Streamlit UI / export.
    market_brief: Optional[dict[str, Any]]

    # Human-readable Markdown rendering of the MarketBrief.
    # Written by: generate_market_brief, handle_errors. Read by: caller / Streamlit UI / export.
    market_brief_markdown: Optional[str]

    # Non-fatal warnings or API errors accumulated during execution (uses operator.add reducer).
    # Written by: any node. Read by: generate_market_brief, handle_errors.
    error_messages: Annotated[list[str], operator.add]

    # Step-by-step audit trail of decisions, assumptions, HITL pauses, and data caveats.
    # Written by: all nodes. Read by: generate_market_brief, handle_errors.
    run_notes: Annotated[list[str], operator.add]

    # Fatal unrecoverable error string triggering routing to handle_errors.
    # Written by: any node on fatal failure. Read by: routing edges, handle_errors.
    fatal_error: Optional[str]


class BatchAnalysisState(TypedDict):
    """State slice sent to each parallel `analyse_batch` worker via LangGraph `Send`."""

    batch_index: int
    total_batches: int
    job_role: str
    location: str
    postings_batch: list[dict[str, Any]]
