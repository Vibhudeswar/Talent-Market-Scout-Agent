"""LangGraph node functions for the Talent Market Scout Agent."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.store.base import BaseStore
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from src.config import get_llm_with_fallback, get_settings, redact_secrets
from src.schemas import DemandSummary, SalarySummary, SkillSummary
from src.services.analysis_service import (
    analyse_posting_batch,
    merge_batch_analyses,
    record_and_compare_history,
    run_quantitative_analysis,
    synthesize_market_brief,
)
from src.services.search_service import (
    create_search_plan,
    evaluate_request_clarity,
    execute_tool_calling_search,
)
from src.state import BatchAnalysisState, MarketScoutState
from src.tools.jobs_api import infer_country_code
from src.tools.sources.base import (
    clean_optional_filter,
    normalize_employment_type,
    normalize_work_mode_filter,
)
from src.utils.deduplication import deduplicate_job_postings
from src.utils.formatting import render_market_brief_markdown

logger = logging.getLogger(__name__)


class _ClarifiedTarget(BaseModel):
    """Structured extraction to merge clarification answers into role and location."""

    job_role: str = Field(..., description="Clarified specific job role/title.")
    location: str = Field(..., description="Clarified specific target location.")
    seniority: str | None = Field(default=None)
    employment_type: str | None = Field(default=None)
    work_mode: str | None = Field(default=None)
    currency: str | None = Field(default=None)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def intake_request(
    state: MarketScoutState,
    *,
    store: BaseStore | None = None,
) -> dict[str, Any]:
    """Node 1: Parse initial request, initialize counters, and load user preferences from Store."""
    settings = get_settings()
    raw_request = (state.get("user_request") or "").strip()
    job_role = (state.get("job_role") or "").strip() or None
    location = (state.get("location") or "").strip() or None
    currency = (state.get("currency") or "").strip().upper() or None
    user_id = (state.get("user_id") or "default_user").strip()

    notes: list[str] = [f"[{_now_iso()}] Intake received request: {raw_request!r}."]

    # Bonus: read persisted currency preference from LangGraph Store if not explicitly supplied.
    if not currency and store is not None:
        try:
            pref_item = store.get(("user_preferences", user_id), "scout_prefs")
            if pref_item and isinstance(pref_item.value, dict):
                saved_currency = pref_item.value.get("currency")
                if saved_currency:
                    currency = str(saved_currency).upper()
                    notes.append(
                        f"Loaded preferred currency '{currency}' from LangGraph Store for user '{user_id}'."
                    )
        except Exception as exc:
            logger.debug("Store lookup skipped: %s", exc)

    # Light comma split fallback if caller only provided user_request (e.g., "Data Analyst, Bangalore").
    if raw_request and (not job_role or not location) and "," in raw_request:
        parts = [p.strip() for p in raw_request.split(",", 1)]
        if not job_role and parts[0]:
            job_role = parts[0]
        if not location and len(parts) > 1 and parts[1]:
            location = parts[1]

    if not raw_request and job_role:
        raw_request = f"{job_role}, {location}" if location else job_role

    if not raw_request and not job_role:
        return {
            "fatal_error": "Empty hiring request. Please provide at least a job role and location.",
            "error_messages": ["Empty hiring request provided at intake."],
            "run_notes": notes,
        }

    return {
        "user_request": raw_request,
        "user_id": user_id,
        "job_role": job_role,
        "location": location,
        "country_code": infer_country_code(location),
        "seniority": clean_optional_filter(state.get("seniority")) or None,
        "employment_type": normalize_employment_type(clean_optional_filter(state.get("employment_type"))) or None,
        "work_mode": normalize_work_mode_filter(state.get("work_mode")) or None,
        "company_filter": clean_optional_filter(state.get("company_filter")) or None,
        "currency": clean_optional_filter(currency).upper() or None,
        "require_plan_approval": bool(state.get("require_plan_approval", False)),
        "search_attempt": 0,
        "maximum_retries": min(int(state.get("maximum_retries", settings.max_search_retries)), 2),
        "broadening_history": [],
        "search_queries": [],
        "api_limitations": [],
        "source_statuses": [],
        "raw_job_postings": [],
        "unique_job_postings": [],
        "total_postings": 0,
        "duplicates_removed": 0,
        "clarification_questions": [],
        "clarification_answers": {},
        "batch_analyses": [],
        "skill_cooccurrence": [],
        "historical_trends": None,
        "error_messages": [],
        "fatal_error": None,
        "run_notes": notes,
    }


def check_request_clarity(
    state: MarketScoutState,
    *,
    llm: Any | None = None,
) -> dict[str, Any]:
    """Node 2: Decide whether the request is clear enough or requires 1-3 clarifying questions."""
    user_request = state.get("user_request", "")
    try:
        assessment = evaluate_request_clarity(
            user_request=user_request,
            job_role=state.get("job_role"),
            location=state.get("location"),
            seniority=state.get("seniority"),
            employment_type=state.get("employment_type"),
            work_mode=state.get("work_mode"),
            currency=state.get("currency"),
            llm=llm,
        )
    except Exception as exc:
        logger.warning("Clarity LLM failed (%s); applying safe heuristic clarity check.", exc)
        role = (state.get("job_role") or "").strip()
        loc = (state.get("location") or "").strip()
        if (not role or not loc) and user_request:
            # Parse natural phrasing like "Find engineers in Texas" or "Find Data Analyst jobs in Bangalore"
            m = re.match(
                r"^(?:find|search|looking\s+for|need|hire)?\s*(.+?)\s+(?:jobs?\s+)?(?:in|at|near)\s+(.+?)[\.\s]*$",
                user_request,
                flags=re.IGNORECASE,
            )
            if m:
                role = role or m.group(1).strip()
                loc = loc or m.group(2).strip()
        generic_roles = {
            "engineer", "engineers", "developer", "developers",
            "manager", "managers", "analyst", "analysts",
            "consultant", "consultants", "specialist", "specialists",
        }
        generic_locs = {"usa", "us", "india", "uk", "texas", "california", "remote", ""}
        is_clear = bool(
            role and loc and role.lower() not in generic_roles and loc.lower() not in generic_locs
        )
        questions: list[str] = []
        if not is_clear:
            if not role or role.lower() in generic_roles:
                questions.append(
                    f"Which specific discipline or specialization do you mean by '{role or user_request}'?"
                )
            if not loc or loc.lower() in generic_locs:
                questions.append(
                    f"Should the search cover all of '{loc or 'the region'}' or a specific city/metro?"
                )
            questions.append("What seniority level (e.g., Junior, Mid-level, Senior) should we target?")
        return {
            "is_request_clear": is_clear,
            "clarity_reasoning": f"Heuristic clarity fallback used (LLM error: {exc}).",
            "clarification_questions": questions[:3],
            "job_role": role or user_request,
            "location": loc or "",
            "error_messages": [f"Clarity check fallback triggered: {exc}"],
            "run_notes": [
                f"[{_now_iso()}] Clarity check fallback -> is_request_clear={is_clear}."
            ],
        }

    questions = assessment.questions if not assessment.is_clear else []
    if not assessment.is_clear and not questions:
        questions = [
            f"Could you clarify the specific job title or specialization for '{assessment.parsed_role}'?",
            f"Could you confirm the target city or region for '{assessment.parsed_location}'?",
        ]

    resolved_role = assessment.parsed_role or state.get("job_role") or user_request
    resolved_loc = assessment.parsed_location or state.get("location") or ""

    updates: dict[str, Any] = {
        "is_request_clear": assessment.is_clear,
        "clarity_reasoning": assessment.reasoning,
        "clarification_questions": questions,
        "job_role": resolved_role,
        "location": resolved_loc,
        "country_code": infer_country_code(resolved_loc),
        "run_notes": [
            f"[{_now_iso()}] Clarity check: is_request_clear={assessment.is_clear} "
            f"({assessment.reasoning})"
        ],
    }
    parsed_sen = clean_optional_filter(assessment.parsed_seniority)
    parsed_emp = normalize_employment_type(clean_optional_filter(assessment.parsed_employment_type))
    parsed_wm = normalize_work_mode_filter(assessment.parsed_work_mode)
    parsed_cur = clean_optional_filter(assessment.parsed_currency)
    if parsed_sen and not state.get("seniority"):
        updates["seniority"] = parsed_sen
    if parsed_emp and not state.get("employment_type"):
        updates["employment_type"] = parsed_emp
    if parsed_wm and not state.get("work_mode"):
        updates["work_mode"] = parsed_wm
    if parsed_cur and not state.get("currency"):
        updates["currency"] = parsed_cur.upper()

    return updates


def _normalize_resume_answers(
    questions: list[str],
    resume_payload: Any,
) -> dict[str, str]:
    """Normalize user answers supplied via Command(resume=...) into {question: answer}."""
    if isinstance(resume_payload, dict):
        if "answers" in resume_payload and isinstance(resume_payload["answers"], dict):
            resume_payload = resume_payload["answers"]
        mapped: dict[str, str] = {}
        for idx, q in enumerate(questions):
            if q in resume_payload:
                mapped[q] = str(resume_payload[q]).strip()
            elif str(idx) in resume_payload:
                mapped[q] = str(resume_payload[str(idx)]).strip()
            elif f"q{idx + 1}" in resume_payload:
                mapped[q] = str(resume_payload[f"q{idx + 1}"]).strip()
        # Preserve any extra direct keys if questions didn't match verbatim.
        if not mapped:
            for k, v in resume_payload.items():
                mapped[str(k)] = str(v).strip()
        return mapped

    if isinstance(resume_payload, list):
        return {
            q: str(resume_payload[i]).strip() if i < len(resume_payload) else ""
            for i, q in enumerate(questions)
        }

    text = str(resume_payload or "").strip()
    if len(questions) == 1:
        return {questions[0]: text}
    return {q: text if idx == 0 else "" for idx, q in enumerate(questions)}


def clarify_request(
    state: MarketScoutState,
    *,
    llm: Any | None = None,
) -> dict[str, Any]:
    """Node 3 (HITL): Pause execution with interrupt() and resume with Command(resume=...)."""
    questions = state.get("clarification_questions") or [
        "Which specific role specialization and city/region should we target?"
    ]
    interrupt_payload = {
        "type": "clarification_needed",
        "original_request": state.get("user_request", ""),
        "reasoning": state.get("clarity_reasoning", ""),
        "questions": questions,
    }

    # Graph pauses here and preserves full state in the checkpointer.
    user_response = interrupt(interrupt_payload)

    answers = _normalize_resume_answers(questions, user_response)
    non_empty_answers = [a for a in answers.values() if a]
    empty_or_vague = [
        q
        for q, a in answers.items()
        if not a or a.strip().lower() in {"any", "anywhere", "not sure", "na", "n/a", "none"}
    ]

    notes: list[str] = [
        f"[{_now_iso()}] Graph paused at clarify_request and resumed with {len(non_empty_answers)} "
        f"non-empty answer(s) out of {len(questions)} question(s)."
    ]
    if empty_or_vague:
        notes.append(
            f"Incomplete/vague clarification answer(s) for {len(empty_or_vague)} question(s); "
            "proceeding with best available search scope and noting uncertainty."
        )

    if not non_empty_answers:
        notes.append(
            "User provided empty clarification answers; proceeding with original request terms and marking caveat."
        )
        return {
            "clarification_answers": answers,
            "is_request_clear": True,
            "run_notes": notes,
        }

    # Refine job_role & location from the clarification Q&A.
    current_role = state.get("job_role") or state.get("user_request") or ""
    current_loc = state.get("location") or ""
    qa_summary = "\n".join(f"Q: {q}\nA: {a}" for q, a in answers.items())

    refined_role = current_role
    refined_loc = current_loc
    updates: dict[str, Any] = {
        "clarification_answers": answers,
        "is_request_clear": True,
    }

    try:
        model = llm or get_llm_with_fallback(temperature=0.0)
        structured = model.with_structured_output(_ClarifiedTarget)
        merged: _ClarifiedTarget = structured.invoke(
            [
                SystemMessage(
                    content=(
                        "Combine the original hiring request and the user's clarification answers "
                        "into a crisp target job_role and location. If an answer is vague (e.g. "
                        "'anywhere' or 'not sure'), keep the best specific available value."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Original request: {state.get('user_request')}\n"
                        f"Initial role: {current_role}\n"
                        f"Initial location: {current_loc}\n"
                        f"Clarification Q&A:\n{qa_summary}"
                    )
                ),
            ]
        )
        if merged.job_role.strip():
            refined_role = merged.job_role.strip()
        if merged.location.strip():
            refined_loc = merged.location.strip()
        p_sen = clean_optional_filter(merged.seniority)
        p_emp = normalize_employment_type(clean_optional_filter(merged.employment_type))
        p_wm = normalize_work_mode_filter(merged.work_mode)
        p_cur = clean_optional_filter(merged.currency)
        if p_sen and not state.get("seniority"):
            updates["seniority"] = p_sen
        if p_emp and not state.get("employment_type"):
            updates["employment_type"] = p_emp
        if p_wm and not state.get("work_mode"):
            updates["work_mode"] = p_wm
        if p_cur and not state.get("currency"):
            updates["currency"] = p_cur.upper()
    except Exception as exc:
        logger.warning("Failed to refine target via LLM after resume (%s); using simple merge.", exc)
        # Deterministic fallback: combine first answer into role if it wasn't empty.
        ans_list = list(answers.values())
        if ans_list and ans_list[0]:
            refined_role = ans_list[0]
        if len(ans_list) > 1 and ans_list[1]:
            refined_loc = ans_list[1]

    updates["job_role"] = refined_role
    updates["location"] = refined_loc
    updates["country_code"] = infer_country_code(refined_loc)
    notes.append(f"Refined search target -> role={refined_role!r}, location={refined_loc!r}.")
    updates["run_notes"] = notes
    return updates


def plan_search(
    state: MarketScoutState,
    *,
    llm: Any | None = None,
) -> dict[str, Any]:
    """Node 4: Draft a structured search plan (primary title, alternatives, location, dates)."""
    settings = get_settings()
    role = state.get("job_role") or state.get("user_request") or "Software Engineer"
    location = state.get("location") or ""

    try:
        plan = create_search_plan(
            user_request=state.get("user_request", ""),
            job_role=role,
            location=location,
            seniority=state.get("seniority"),
            employment_type=state.get("employment_type"),
            work_mode=state.get("work_mode"),
            required_skills=state.get("required_skills"),
            company_filter=state.get("company_filter"),
            clarification_answers=state.get("clarification_answers"),
            llm=llm,
        )
        plan_dict = plan.model_dump()
    except Exception as exc:
        logger.warning("Search plan LLM failed (%s); using deterministic plan.", exc)
        plan_dict = {
            "primary_title": f"{state.get('seniority')} {role}".strip()
            if state.get("seniority")
            else role,
            "alternative_titles": [role],
            "location": location,
            "country_code": infer_country_code(location),
            "date_range_days": 30,
            "target_postings": settings.target_postings,
            "rationale": f"Deterministic fallback plan (LLM error: {exc}).",
        }

    return {
        "search_plan": plan_dict,
        "plan_approved": not bool(state.get("require_plan_approval", False)),
        "run_notes": [
            f"[{_now_iso()}] Drafted search plan: primary={plan_dict['primary_title']!r}, "
            f"alternatives={plan_dict.get('alternative_titles')}, "
            f"location={plan_dict.get('location')!r}, country={plan_dict.get('country_code')!r}."
        ],
    }


def approve_search_plan(state: MarketScoutState) -> dict[str, Any]:
    """Optional Recommended HITL Node: Pause to let the user approve or edit the search plan."""
    plan = state.get("search_plan") or {}
    decision = interrupt(
        {
            "type": "approve_search_plan",
            "search_plan": plan,
        }
    )

    updated_plan = dict(plan)
    if isinstance(decision, dict):
        # Allow partial edits to primary_title, location, alternative_titles, date_range_days.
        for key in (
            "primary_title",
            "alternative_titles",
            "location",
            "country_code",
            "date_range_days",
            "target_postings",
        ):
            if key in decision and decision[key]:
                updated_plan[key] = decision[key]
        if updated_plan.get("location") and not decision.get("country_code"):
            updated_plan["country_code"] = infer_country_code(updated_plan["location"])

    return {
        "search_plan": updated_plan,
        "plan_approved": True,
        "run_notes": [
            f"[{_now_iso()}] Search plan approved/updated via second HITL pause: "
            f"primary={updated_plan.get('primary_title')!r}, location={updated_plan.get('location')!r}."
        ],
    }


def fetch_job_postings(
    state: MarketScoutState,
    *,
    llm: Any | None = None,
    tools: list[Any] | None = None,
) -> dict[str, Any]:
    """Node 5: Execute real job search via LLM tool calling + ToolNode."""
    attempt = int(state.get("search_attempt", 0)) + 1
    plan = state.get("search_plan") or {}
    existing_raw = list(state.get("raw_job_postings") or [])

    try:
        result = execute_tool_calling_search(
            search_plan=plan,
            search_attempt=attempt,
            employment_type=state.get("employment_type"),
            work_mode=state.get("work_mode"),
            company_name=state.get("company_filter"),
            salary_min=state.get("salary_min"),
            required_skills=state.get("required_skills"),
            enabled_sources=state.get("enabled_sources"),
            llm=llm,
            tools=tools,
        )
    except ValueError as exc:
        # Missing LLM API key or invalid provider config is fatal; halt cleanly into handle_errors.
        safe_exc = redact_secrets(str(exc))
        logger.error("Configuration error during fetch_job_postings: %s", safe_exc)
        return {
            "search_attempt": attempt,
            "fatal_error": safe_exc,
            "error_messages": [safe_exc],
            "run_notes": [f"[{_now_iso()}] Fatal configuration error on attempt {attempt}: {safe_exc}"],
        }
    except Exception as exc:
        safe_exc = redact_secrets(str(exc))
        logger.exception("Tool-calling execution failed on attempt %d", attempt)
        return {
            "search_attempt": attempt,
            "error_messages": [f"Search attempt {attempt} tool-calling error: {safe_exc}"],
            "run_notes": [f"[{_now_iso()}] Search attempt {attempt} failed: {safe_exc}"],
        }

    new_postings = result.get("postings") or []
    combined_raw = existing_raw + new_postings
    reported = result.get("api_total_reported")
    prev_reported = state.get("api_total_reported")
    best_reported = max(
        [x for x in (reported, prev_reported) if isinstance(x, int)],
        default=None,
    )

    executed_calls = result.get("tool_calls_executed") or []
    query_strings = [
        f"Attempt {attempt}: {tc.get('args', {}).get('job_title', '')} @ "
        f"{tc.get('args', {}).get('location', '') or 'any'} "
        f"(country={tc.get('args', {}).get('country_code', '') or 'auto'})"
        for tc in executed_calls
    ]
    tool_summary = ", ".join(
        f"{tc.get('name')}({tc.get('args')})" for tc in executed_calls
    )
    errors = [redact_secrets(e) for e in (result.get("errors") or [])]
    limitations = [redact_secrets(w) for w in (result.get("api_limitations") or [])]
    source_statuses = result.get("source_statuses") or []

    notes = [
        f"[{_now_iso()}] Search attempt {attempt} executed tool calls [{tool_summary or 'none'}] "
        f"and retrieved {len(new_postings)} posting(s) (cumulative raw: {len(combined_raw)})."
    ]
    if source_statuses:
        src_summary = ", ".join(
            f"{st.get('source')}:{st.get('detailed_status') or st.get('status')}({st.get('retrieved_count', 0)})"
            for st in source_statuses
        )
        notes.append(f"Attempt {attempt} source telemetry: {src_summary}")
    if limitations:
        notes.append(f"Attempt {attempt} provider notes: {'; '.join(limitations)}")
    if errors:
        notes.append(f"Attempt {attempt} warnings/errors: {'; '.join(errors)}")

    return {
        "search_attempt": attempt,
        "raw_job_postings": combined_raw,
        "api_total_reported": best_reported,
        "search_queries": query_strings,
        "api_limitations": limitations,
        "source_statuses": source_statuses,
        "error_messages": errors,
        "run_notes": notes,
    }


def deduplicate_postings(state: MarketScoutState) -> dict[str, Any]:
    """Node 6: Validate and deduplicate postings using ID, normalized URL, and similarity matching."""
    raw = state.get("raw_job_postings") or []
    valid_raw = [p for p in raw if isinstance(p, dict) and (p.get("title") or "").strip()]
    rejected = len(raw) - len(valid_raw)
    unique, dups = deduplicate_job_postings(valid_raw)
    return {
        "unique_job_postings": unique,
        "total_postings": len(raw),
        "duplicates_removed": dups,
        "run_notes": [
            f"[{_now_iso()}] Deduplication complete: {len(unique)} unique postings retained "
            f"from {len(raw)} raw ({len(valid_raw)} valid, {rejected} rejected, {dups} duplicates removed)."
        ],
    }


def check_posting_count(state: MarketScoutState) -> dict[str, Any]:
    """Node 7: Evaluate whether enough unique postings exist or max 2 retries are used up."""
    settings = get_settings()
    unique_count = len(state.get("unique_job_postings") or [])
    attempt = int(state.get("search_attempt", 1))
    max_retries = min(int(state.get("maximum_retries", settings.max_search_retries)), 2)
    retries_used = max(0, attempt - 1)
    threshold = settings.min_postings_threshold

    if unique_count >= threshold:
        enough = True
        msg = (
            f"[{_now_iso()}] Posting count check passed: {unique_count} >= threshold ({threshold}). "
            "Proceeding to market analysis."
        )
    elif retries_used >= max_retries:
        enough = True
        msg = (
            f"[{_now_iso()}] Posting count ({unique_count}) is below threshold ({threshold}), "
            f"but maximum retries ({max_retries}) have been reached. Proceeding with limited sample."
        )
    else:
        enough = False
        msg = (
            f"[{_now_iso()}] Insufficient postings ({unique_count} < {threshold}). "
            f"Broadening search (retry {retries_used + 1} of {max_retries})."
        )

    return {
        "enough_postings": enough,
        "run_notes": [msg],
    }


def broaden_search(state: MarketScoutState) -> dict[str, Any]:
    """Node 8: Widen search title, date range, or location scope for the next retry."""
    plan = dict(state.get("search_plan") or {})
    history = list(state.get("broadening_history") or [])
    attempt = int(state.get("search_attempt", 1))

    primary = plan.get("primary_title") or state.get("job_role") or ""
    alts = list(plan.get("alternative_titles") or [])
    location = plan.get("location") or ""
    date_days = int(plan.get("date_range_days") or 30)

    changes: list[str] = []

    updates: dict[str, Any] = {}
    if attempt == 1:
        # Retry 1: try first alternative title (or strip seniority words) and widen date window.
        stripped = re.sub(
            r"\b(senior|sr\.?|junior|jr\.?|lead|principal|staff|mid[\s-]?level|entry[\s-]?level)\b",
            "",
            primary,
            flags=re.IGNORECASE,
        ).strip()
        if stripped and stripped != primary and not (state.get("unique_job_postings") or []):
            plan["primary_title"] = stripped
            changes.append(f"removed seniority qualifier -> '{stripped}'")
        elif alts:
            new_primary = alts.pop(0)
            if primary and primary not in alts:
                alts.append(primary)
            plan["primary_title"] = new_primary
            plan["alternative_titles"] = alts
            changes.append(f"switched primary_title to '{new_primary}'")

        new_days = min(60, max(date_days + 30, 45))
        if new_days != date_days:
            plan["date_range_days"] = new_days
            changes.append(f"expanded date_range_days to {new_days}")
    else:
        # Retry 2: broaden location if 'City, State' -> 'State', try another title, max 90 days.
        if alts:
            new_primary = alts.pop(0)
            plan["primary_title"] = new_primary
            plan["alternative_titles"] = alts
            changes.append(f"switched primary_title to '{new_primary}'")

        if "," in location:
            broader_loc = location.split(",", 1)[1].strip()
            if broader_loc:
                plan["location"] = broader_loc
                changes.append(f"broadened location '{location}' -> '{broader_loc}'")
        new_days = 90
        if date_days < new_days:
            plan["date_range_days"] = new_days
            changes.append("expanded date_range_days to 90")

        if not (state.get("unique_job_postings") or []):
            if state.get("required_skills"):
                updates["required_skills"] = []
                changes.append("relaxed required_skills query filter")
            if state.get("work_mode"):
                updates["work_mode"] = None
                changes.append("relaxed work_mode filter")

    summary = "; ".join(changes) if changes else "re-running with broader default window (90 days)"
    history.append(f"Retry {attempt}: {summary}")

    updates.update(
        {
            "search_plan": plan,
            "broadening_history": history,
            "run_notes": [f"[{_now_iso()}] Broadened search before retry: {summary}."],
        }
    )
    return updates


def analyse_market(state: MarketScoutState) -> dict[str, Any]:
    """Node 9: Compute deterministic demand, salary, skills, co-occurrence, and employer metrics."""
    unique = state.get("unique_job_postings") or []
    raw = state.get("raw_job_postings") or []
    valid_cnt = len([p for p in raw if isinstance(p, dict) and (p.get("title") or "").strip()]) if raw else len(unique)
    rejected_cnt = max(0, len(raw) - valid_cnt) if raw else 0
    role = state.get("job_role") or state.get("user_request") or "Role"
    location = state.get("location") or "Location"
    cc = state.get("country_code") or infer_country_code(location)

    demand, salary, skills, cooccurrence = run_quantitative_analysis(
        unique_postings=unique,
        api_total_reported=state.get("api_total_reported"),
        postings_retrieved=int(state.get("total_postings", len(unique))),
        duplicates_removed=int(state.get("duplicates_removed", 0)),
        preferred_currency=state.get("currency"),
        source_statuses=list(state.get("source_statuses") or []),
        searched_location=location,
        searched_country_code=cc,
        valid_postings_count=valid_cnt,
        rejected_postings_count=rejected_cnt,
    )
    historical_trends = record_and_compare_history(
        role=role,
        location=location,
        skills=skills,
        unique_count=len(unique),
    )

    return {
        "demand_data": demand.model_dump(),
        "salary_data": salary.model_dump(),
        "skills_data": [s.model_dump() for s in skills],
        "skill_cooccurrence": cooccurrence,
        "historical_trends": historical_trends,
        "employer_data": [e.model_dump() for e in demand.top_employers],
        "run_notes": [
            f"[{_now_iso()}] Quantitative analysis complete across {len(unique)} unique postings "
            f"(companies: {demand.unique_companies_count}, salary disclosed: {salary.disclosed_percentage}%, "
            f"skills extracted: {len(skills)}, co-occurrence pairs: {len(cooccurrence)})."
        ],
    }


def analyse_batch(
    state: BatchAnalysisState,
    *,
    llm: Any | None = None,
) -> dict[str, Any]:
    """Node 9b: Analyse one batch of postings (invoked sequentially or in parallel via Send API)."""
    extraction = analyse_posting_batch(
        batch_index=state["batch_index"],
        total_batches=state["total_batches"],
        job_role=state["job_role"],
        location=state["location"],
        postings_batch=state["postings_batch"],
        llm=llm,
    )
    return {"batch_analyses": [extraction]}


def generate_market_brief(
    state: MarketScoutState,
    *,
    llm: Any | None = None,
    store: BaseStore | None = None,
) -> dict[str, Any]:
    """Node 10: Merge batch analyses, generate Pydantic MarketBrief, render Markdown, and save Store prefs."""
    unique = state.get("unique_job_postings") or []
    demand_dict = state.get("demand_data")
    salary_dict = state.get("salary_data")
    skills_list = state.get("skills_data") or []

    if demand_dict is None or salary_dict is None:
        raw = state.get("raw_job_postings") or []
        valid_cnt = len([p for p in raw if isinstance(p, dict) and (p.get("title") or "").strip()]) if raw else len(unique)
        rejected_cnt = max(0, len(raw) - valid_cnt) if raw else 0
        loc_val = state.get("location") or ""
        demand, salary, skills, cooccurrence = run_quantitative_analysis(
            unique_postings=unique,
            api_total_reported=state.get("api_total_reported"),
            postings_retrieved=int(state.get("total_postings", len(unique))),
            duplicates_removed=int(state.get("duplicates_removed", 0)),
            preferred_currency=state.get("currency"),
            source_statuses=list(state.get("source_statuses") or []),
            searched_location=loc_val,
            searched_country_code=state.get("country_code") or infer_country_code(loc_val),
            valid_postings_count=valid_cnt,
            rejected_postings_count=rejected_cnt,
        )
    else:
        demand = DemandSummary.model_validate(demand_dict)
        salary = SalarySummary.model_validate(salary_dict)
        skills = [SkillSummary.model_validate(s) for s in skills_list]
        cooccurrence = list(state.get("skill_cooccurrence") or [])

    merged = merge_batch_analyses(state.get("batch_analyses") or [])
    role = state.get("job_role") or state.get("user_request") or "Unknown Role"
    location = state.get("location") or "Unspecified Location"
    historical_trends = state.get("historical_trends") or {
        "available": False,
        "message": "Insufficient historical data.",
        "prior_snapshots": 0,
        "emerging_skills": [],
    }
    search_criteria = {
        "user_request": state.get("user_request", ""),
        "role": role,
        "location": location,
        "seniority": state.get("seniority"),
        "employment_type": state.get("employment_type"),
        "work_mode": state.get("work_mode"),
        "currency": state.get("currency"),
        "salary_min": state.get("salary_min"),
        "salary_max": state.get("salary_max"),
        "required_skills": state.get("required_skills") or [],
        "company_filter": state.get("company_filter"),
        "enabled_sources": state.get("enabled_sources"),
    }

    settings = get_settings()
    assumptions: list[str] = []
    missing_data: list[str] = []
    api_limitations: list[str] = list(
        dict.fromkeys(
            [
                *(state.get("api_limitations") or []),
                "Public Jobs API responses may return snippet descriptions rather than full HTML job pages; "
                "skills appearing only outside returned snippets are not visible.",
            ]
        )
    )

    if len(unique) < settings.min_postings_threshold:
        assumptions.append(
            f"Small sample caveat: only {len(unique)} unique posting(s) found after "
            f"{state.get('search_attempt', 1)} search attempt(s); conclusions are directional."
        )
    if state.get("broadening_history"):
        assumptions.append(
            "Search broadening applied: " + " | ".join(state["broadening_history"])
        )
    if not salary.sufficient_data:
        missing_data.append("Insufficient comparable non-predicted salary disclosures.")
    if demand.undisclosed_company_count > 0:
        missing_data.append(
            f"{demand.undisclosed_company_count} posting(s) lacked company names."
        )
    if demand.unknown_date_count > 0:
        missing_data.append(f"{demand.unknown_date_count} posting(s) lacked posting dates.")

    brief = synthesize_market_brief(
        role=role,
        location=location,
        original_request=state.get("user_request", ""),
        clarification_questions=state.get("clarification_questions") or [],
        clarification_answers=state.get("clarification_answers") or {},
        search_queries=list(state.get("search_queries") or []),
        search_attempts=int(state.get("search_attempt", 0)),
        demand=demand,
        salary=salary,
        skills=skills,
        skill_cooccurrence=cooccurrence,
        historical_trends=historical_trends,
        search_criteria=search_criteria,
        merged_batches=merged,
        unique_postings=unique,
        assumptions=assumptions,
        missing_data=missing_data,
        api_limitations=api_limitations,
        errors=list(state.get("error_messages") or []),
        audit_log=list(state.get("run_notes") or []),
        llm=llm,
    )

    markdown = render_market_brief_markdown(brief)

    # Bonus: persist user currency preference into LangGraph Store if available.
    user_id = state.get("user_id") or "default_user"
    pref_currency = state.get("currency") or salary.currency
    if store is not None and pref_currency:
        try:
            store.put(
                ("user_preferences", user_id),
                "scout_prefs",
                {"currency": pref_currency, "last_role": role, "last_location": location},
            )
        except Exception as exc:
            logger.debug("Store write skipped: %s", exc)

    return {
        "analysis_results": merged,
        "market_brief": brief.model_dump(),
        "market_brief_markdown": markdown,
        "run_notes": [f"[{_now_iso()}] Generated validated MarketBrief JSON & Markdown."],
    }


def handle_errors(state: MarketScoutState) -> dict[str, Any]:
    """Node 11: Produce a clean, honest failure brief when an unrecoverable error occurs."""
    fatal = state.get("fatal_error") or "An unexpected workflow error occurred."
    errors = list(state.get("error_messages") or [])
    if fatal not in errors:
        errors.append(fatal)

    demand = DemandSummary(
        api_total_reported=state.get("api_total_reported"),
        postings_retrieved=int(state.get("total_postings", 0)),
        unique_postings_analysed=len(state.get("unique_job_postings") or []),
        duplicates_removed=int(state.get("duplicates_removed", 0)),
    )
    salary = SalarySummary(sufficient_data=False, conversion_notes=["Skipped due to workflow error."])

    brief = synthesize_market_brief(
        role=state.get("job_role") or "Unknown Role",
        location=state.get("location") or "Unknown Location",
        original_request=state.get("user_request", ""),
        clarification_questions=state.get("clarification_questions") or [],
        clarification_answers=state.get("clarification_answers") or {},
        search_attempts=int(state.get("search_attempt", 0)),
        demand=demand,
        salary=salary,
        skills=[],
        merged_batches={},
        unique_postings=[],
        assumptions=["Run halted by fatal error; no market data was fabricated."],
        missing_data=["Full run aborted before completion."],
        api_limitations=[],
        errors=errors,
        audit_log=list(state.get("run_notes") or []),
    )
    brief.summary = f"The Talent Market Scout run could not complete: {fatal}"
    markdown = render_market_brief_markdown(brief)
    return {
        "market_brief": brief.model_dump(),
        "market_brief_markdown": markdown,
    }
