"""Search planning, clarity assessment, and LLM tool-calling execution service."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.prebuilt import ToolNode

from src.config import get_llm_with_fallback, get_settings
from src.schemas import ClarityAssessment, SearchPlan
from src.tools.jobs_api import infer_country_code, search_jobs
from src.tools.sources.base import (
    clean_optional_filter,
    normalize_employment_type,
    normalize_work_mode_filter,
)

logger = logging.getLogger(__name__)


def _invoke_structured_with_retry(
    schema_cls: type[Any],
    messages: list[Any],
    max_attempts: int = 2,
    llm: Any | None = None,
) -> Any:
    """Invoke an LLM with structured output and retry once on transient/parse failure."""
    model = llm or get_llm_with_fallback(temperature=0.0)
    structured_llm = model.with_structured_output(schema_cls)
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return structured_llm.invoke(messages)
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "Structured output attempt %d/%d for %s failed: %s",
                attempt,
                max_attempts,
                schema_cls.__name__,
                exc,
            )
    raise RuntimeError(f"Structured output failed for {schema_cls.__name__}: {last_exc}")


def evaluate_request_clarity(
    user_request: str,
    job_role: str | None = None,
    location: str | None = None,
    seniority: str | None = None,
    employment_type: str | None = None,
    work_mode: str | None = None,
    currency: str | None = None,
    llm: Any | None = None,
) -> ClarityAssessment:
    """Determine if a hiring request is specific enough to search or needs 1-3 clarifying questions."""
    system_prompt = (
        "You are a Talent Market Scout evaluating whether a hiring request is specific enough "
        "to search a live job postings API meaningfully.\n"
        "Rules:\n"
        "1. Mark is_clear=True if BOTH a specific job role/function (e.g., 'Data Analyst', "
        "'Backend Python Engineer', 'Registered Nurse') AND a sufficiently actionable location "
        "(e.g., 'Bangalore', 'Austin, Texas', 'London', 'Remote US') are present.\n"
        "2. Mark is_clear=False ONLY when searching as-is would return overly broad or wrong results:\n"
        "   - Generic role like 'Engineer', 'Developer', 'Manager', 'Analyst', 'Consultant' without discipline.\n"
        "   - Broad state/country-only location when city/region clarity matters (e.g., 'Texas', 'India', 'USA') "
        "OR missing location altogether.\n"
        "3. When is_clear=False, ask 1 to 3 short, targeted, practical questions. Never ask fluff questions "
        "(do not ask for company name, team size, or unnecessary details).\n"
        "4. When is_clear=True, questions MUST be an empty list []."
    )

    context_parts = [f"Raw user request: {user_request}"]
    if job_role:
        context_parts.append(f"Supplied role: {job_role}")
    if location:
        context_parts.append(f"Supplied location: {location}")
    if seniority:
        context_parts.append(f"Supplied seniority: {seniority}")
    if employment_type:
        context_parts.append(f"Supplied employment_type: {employment_type}")
    if work_mode:
        context_parts.append(f"Supplied work_mode: {work_mode}")
    if currency:
        context_parts.append(f"Supplied currency: {currency}")

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content="\n".join(context_parts)),
    ]
    return _invoke_structured_with_retry(ClarityAssessment, messages, llm=llm)


def create_search_plan(
    user_request: str,
    job_role: str,
    location: str,
    seniority: str | None = None,
    employment_type: str | None = None,
    work_mode: str | None = None,
    required_skills: list[str] | None = None,
    company_filter: str | None = None,
    clarification_answers: dict[str, str] | None = None,
    llm: Any | None = None,
) -> SearchPlan:
    """Create a structured SearchPlan grounded in the user request and any clarification answers."""
    settings = get_settings()
    inferred_cc = infer_country_code(location)

    qa_text = ""
    if clarification_answers:
        qa_lines = [f"- Q: {q}\n  A: {a}" for q, a in clarification_answers.items()]
        qa_text = "\nClarification Q&A:\n" + "\n".join(qa_lines)

    system_prompt = (
        "You are a Talent Market Scout drafting a focused multi-source job-search plan.\n"
        "Rules:\n"
        "- Choose a crisp primary_title reflecting the user's role (include seniority if requested).\n"
        "- Provide 2 to 3 realistic alternative_titles (close industry synonyms, not unrelated roles).\n"
        "- Keep location concise and API-friendly (e.g., 'Bangalore', 'Austin, Texas').\n"
        f"- Use two-letter country_code (suggested: '{inferred_cc}').\n"
        "- Set date_range_days (usually 30; up to 60 for niche roles) and target_postings.\n"
        "- Explain your choices briefly in rationale."
    )
    human_prompt = (
        f"Original request: {user_request}\n"
        f"Role: {job_role}\n"
        f"Location: {location}\n"
        f"Seniority: {seniority or 'Not specified'}\n"
        f"Employment type: {employment_type or 'Not specified'}\n"
        f"Work mode: {work_mode or 'Not specified'}\n"
        f"Required skills: {', '.join(required_skills or []) or 'Not specified'}\n"
        f"Target company: {company_filter or 'Not specified'}\n"
        f"Default target postings: {settings.target_postings}"
        f"{qa_text}"
    )

    plan = _invoke_structured_with_retry(
        SearchPlan,
        [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)],
        llm=llm,
    )
    if not plan.country_code:
        plan.country_code = inferred_cc
    return plan


def _parse_tool_message_payload(content: Any) -> dict[str, Any]:
    if isinstance(content, dict):
        return content
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {"status": "error", "error_type": "malformed_tool_output", "message": str(content)}


def execute_tool_calling_search(
    search_plan: dict[str, Any],
    search_attempt: int,
    employment_type: str | None = None,
    work_mode: str | None = None,
    company_name: str | None = None,
    salary_min: float | None = None,
    required_skills: list[str] | None = None,
    enabled_sources: list[str] | None = None,
    llm: Any | None = None,
    tools: list[Any] | None = None,
) -> dict[str, Any]:
    """Use LangChain tool binding and LangGraph ToolNode to fetch real job postings.

    The LLM decides which title/query arguments to pass to `search_jobs`.
    Tools are executed via `ToolNode` and results are returned to the LLM.
    """
    active_tools = tools or [search_jobs]
    model = llm or get_llm_with_fallback(temperature=0.0)
    llm_with_tools = model.bind_tools(active_tools)
    tool_node = ToolNode(active_tools)

    primary_title = search_plan.get("primary_title", "")
    alt_titles = search_plan.get("alternative_titles") or []
    location = search_plan.get("location", "")
    country_code = search_plan.get("country_code", "")
    date_range_days = int(search_plan.get("date_range_days", 30))
    target_postings = int(search_plan.get("target_postings", 50))

    system_prompt = (
        "You are executing a multi-source job market search using the `search_jobs` tool.\n"
        "Call `search_jobs` with the planned title, location, and optional filters.\n"
        "On search attempt 1, query the primary_title.\n"
        "On broadened retry attempts (attempt >= 2), query the alternative titles and/or wider location "
        "or longer max_days_old specified in the search plan.\n"
        "After receiving tool outputs, verify whether the query succeeded and summarize briefly without "
        "making up any numbers."
    )
    human_prompt = (
        f"Search Attempt: {search_attempt}\n"
        f"Primary Title: {primary_title}\n"
        f"Alternative Titles: {alt_titles}\n"
        f"Location: {location}\n"
        f"Country Code: {country_code}\n"
        f"Max Days Old: {date_range_days}\n"
        f"Target Postings: {target_postings}\n"
        f"Employment Type Filter: {employment_type or ''}\n"
        f"Work Mode Filter: {work_mode or ''}\n"
        f"Company Filter: {company_name or ''}\n"
        f"Minimum Salary Filter: {salary_min if salary_min is not None else ''}\n"
        f"Required Skills: {required_skills or []}\n"
        f"Enabled Sources: {enabled_sources or 'default_configured'}\n"
        "Please invoke `search_jobs` now."
    )

    messages: list[Any] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]

    collected_postings: list[dict[str, Any]] = []
    api_totals: list[int] = []
    tool_errors: list[str] = []
    api_limitations: list[str] = []
    source_statuses: list[dict[str, Any]] = []
    tool_calls_executed: list[dict[str, Any]] = []

    # Allow up to 2 tool-calling turns per fetch cycle to prevent infinite loops.
    for _turn in range(2):
        ai_msg = llm_with_tools.invoke(messages)
        messages.append(ai_msg)

        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls:
            if _turn == 0 and not collected_postings and not tool_errors:
                # Deterministic fallback if the LLM omitted a tool call on turn 0
                tool_calls = [
                    {
                        "name": active_tools[0].name,
                        "args": {
                            "job_title": primary_title,
                            "location": location,
                            "country_code": country_code or infer_country_code(location),
                            "max_days_old": date_range_days,
                            "results_limit": target_postings,
                        },
                        "id": "fallback_search_call",
                        "type": "tool_call",
                    }
                ]
            else:
                break

        # Enforce caller's explicit source selection and sanitize optional filters
        clean_emp = normalize_employment_type(clean_optional_filter(employment_type)) or ""
        clean_wm = normalize_work_mode_filter(work_mode)
        clean_comp = clean_optional_filter(company_name)
        clean_skills = [clean_optional_filter(s) for s in (required_skills or []) if clean_optional_filter(s)]
        planned_cc = clean_optional_filter(country_code).lower() or infer_country_code(location)

        normalized_calls: list[dict[str, Any]] = []
        for tc in tool_calls:
            args = dict(tc.get("args") or {})
            if tc.get("name") == "search_jobs" and tools is None:
                if not clean_optional_filter(args.get("job_title")):
                    args["job_title"] = primary_title
                if not clean_optional_filter(args.get("location")) and location:
                    args["location"] = location
                if not clean_optional_filter(args.get("country_code")):
                    args["country_code"] = planned_cc
                if enabled_sources is not None:
                    args["sources"] = enabled_sources

                # Sanitize optional filter args so LLM placeholders like 'Not specified'/'Any' never filter out jobs
                arg_emp = normalize_employment_type(clean_optional_filter(args.get("employment_type"))) or ""
                args["employment_type"] = clean_emp or arg_emp

                arg_wm = normalize_work_mode_filter(args.get("work_mode"))
                args["work_mode"] = clean_wm or arg_wm

                arg_comp = clean_optional_filter(args.get("company_name"))
                args["company_name"] = clean_comp or arg_comp

                if salary_min is not None and salary_min > 0:
                    args["salary_min"] = salary_min
                elif args.get("salary_min") is not None and float(args["salary_min"] or 0) <= 0:
                    args["salary_min"] = None

                if clean_skills:
                    args["required_skills"] = clean_skills
                elif args.get("required_skills"):
                    args["required_skills"] = [
                        clean_optional_filter(s) for s in args["required_skills"] if clean_optional_filter(s)
                    ]

            tc_copy = dict(tc)
            tc_copy["args"] = args
            normalized_calls.append(tc_copy)
            tool_calls_executed.append({"name": tc.get("name"), "args": args})

        ai_msg_for_exec = ai_msg
        if hasattr(ai_msg, "model_copy"):
            try:
                ai_msg_for_exec = ai_msg.model_copy(update={"tool_calls": normalized_calls})
            except Exception:
                ai_msg_for_exec = ai_msg

        if not getattr(ai_msg_for_exec, "tool_calls", None):
            from langchain_core.messages import AIMessage

            ai_msg_for_exec = AIMessage(content="", tool_calls=normalized_calls)

        tool_result = tool_node.invoke({"messages": [ai_msg_for_exec]})
        tool_messages = tool_result.get("messages", [])
        messages.extend(tool_messages)

        for tm in tool_messages:
            if not isinstance(tm, ToolMessage):
                continue
            payload = _parse_tool_message_payload(tm.content)
            for st in payload.get("source_statuses") or []:
                if isinstance(st, dict):
                    source_statuses.append(st)
            if payload.get("status") == "error":
                err_msg = payload.get("message") or "Unknown Jobs API error"
                tool_errors.append(f"[{payload.get('error_type', 'error')}] {err_msg}")
            else:
                postings = payload.get("postings") or []
                if isinstance(postings, list):
                    collected_postings.extend(postings)
                reported = payload.get("api_total_reported")
                if isinstance(reported, int):
                    api_totals.append(reported)
                for w in payload.get("warnings") or []:
                    api_limitations.append(str(w))

        # After gathering postings on the first tool round, break unless zero postings & 2nd round can retry.
        if collected_postings or tool_errors:
            # Let the model see the tool results once to complete the tool-calling loop cleanly.
            final_ack = llm_with_tools.invoke(messages)
            messages.append(final_ack)
            break

    return {
        "postings": collected_postings,
        "api_total_reported": max(api_totals) if api_totals else None,
        "tool_calls_executed": tool_calls_executed,
        "source_statuses": source_statuses,
        "api_limitations": list(dict.fromkeys(api_limitations)),
        "errors": tool_errors,
    }
