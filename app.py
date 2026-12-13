"""Streamlit SaaS web interface for the Talent Market Scout Agent."""

from __future__ import annotations

import json
import os
import uuid
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
from langgraph.types import Command

from src.config import clear_settings_cache, get_api_status
from src.graph.workflow import (
    build_scout_graph,
    create_default_checkpointer,
    create_default_store,
)
from src.services.recommendation_service import CandidatePreferences, recommend_jobs
from src.tools.sources.base import check_url_availability, sanitize_job_url
from src.utils.export import (
    export_market_brief_pdf,
    export_postings_csv,
    export_salary_analysis_report,
    export_skills_demand_report,
    export_source_comparison_report,
)

st.set_page_config(
    page_title="Talent Market Scout Agent",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Clean SaaS Styling ---
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
    .saas-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
        padding: 1.4rem 1.75rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
        border: 1px solid #334155;
    }
    .saas-header h1 { margin: 0; font-size: 1.75rem; font-weight: 700; letter-spacing: -0.02em; color: #ffffff; }
    .saas-header p { margin: 0.35rem 0 0 0; font-size: 0.95rem; color: #cbd5e1; }
    .job-card {
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
        background-color: #ffffff;
    }
    .job-card-title { font-size: 1.05rem; font-weight: 600; color: #0f172a; margin-bottom: 0.2rem; }
    .job-card-meta { font-size: 0.86rem; color: #475569; margin-bottom: 0.5rem; }
    .badge {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        margin-right: 0.35rem;
        margin-bottom: 0.25rem;
        background: #f1f5f9;
        color: #1e293b;
        border: 1px solid #cbd5e1;
    }
    .badge-source { background: #eff6ff; color: #1d4ed8; border-color: #bfdbfe; }
    .badge-salary { background: #ecfdf5; color: #047857; border-color: #a7f3d0; }
    .badge-score { background: #fef3c7; color: #92400e; border-color: #fde68a; }
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SEARCH_SUGGESTIONS = [
    {"label": "Data Analyst — Bangalore", "role": "Data Analyst", "location": "Bangalore", "currency": "INR"},
    {"label": "Software Engineer — Bangalore", "role": "Software Engineer", "location": "Bangalore", "currency": "INR"},
    {"label": "Backend Engineer — Austin, Texas", "role": "Backend Engineer", "location": "Austin, Texas", "currency": "USD"},
    {"label": "Machine Learning Engineer — Remote", "role": "Machine Learning Engineer", "location": "Remote", "currency": "USD"},
]


@st.cache_resource
def get_compiled_graph() -> Any:
    """Keep a single compiled graph + checkpointer + store across Streamlit reruns."""
    checkpointer = create_default_checkpointer()
    store = create_default_store()
    return build_scout_graph(checkpointer=checkpointer, store=store)


def _extract_interrupt_payload(
    graph: Any,
    config: dict[str, Any],
    result: dict[str, Any],
) -> Any:
    """Read interrupt payload from invoke result or LangGraph state snapshot."""
    if "__interrupt__" in result and result["__interrupt__"]:
        first = result["__interrupt__"][0]
        return getattr(first, "value", first)
    snapshot = graph.get_state(config)
    if snapshot and snapshot.tasks:
        for task in snapshot.tasks:
            if getattr(task, "interrupts", None):
                return task.interrupts[0].value
    return None


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "thread_id": str(uuid.uuid4()),
        "user_id": "streamlit_user",
        "phase": "idle",  # idle | paused | completed | error
        "interrupt_payload": None,
        "final_state": None,
        "error_text": None,
        "recent_searches": [],
        "pending_clear": False,
        "pending_prefill": None,
        "last_prefill_request": "",
        "f_request": "",
        "f_title": "",
        "f_location": "",
        "f_experience": "",
        "f_employment": "",
        "f_work_mode": "",
        "f_currency": "",
        "f_salary_min": 0,
        "f_salary_max": 0,
        "f_skills": "",
        "f_company": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Apply pre-widget clears/prefills before Streamlit instantiates form widgets.
    if st.session_state.get("pending_clear"):
        st.session_state.pending_clear = False
        for k in (
            "f_request",
            "f_title",
            "f_location",
            "f_experience",
            "f_employment",
            "f_work_mode",
            "f_currency",
            "f_skills",
            "f_company",
            "last_prefill_request",
        ):
            st.session_state[k] = ""
        st.session_state.f_salary_min = 0
        st.session_state.f_salary_max = 0
        st.session_state.phase = "idle"
        st.session_state.final_state = None
        st.session_state.interrupt_payload = None
        st.session_state.error_text = None

    prefill = st.session_state.get("pending_prefill")
    if isinstance(prefill, dict):
        st.session_state.pending_prefill = None
        st.session_state.f_request = prefill.get("request", "")
        st.session_state.f_title = prefill.get("title", "")
        st.session_state.f_location = prefill.get("location", "")
        st.session_state.f_currency = prefill.get("currency", "")
        st.session_state.f_experience = prefill.get("experience", "")
        st.session_state.f_employment = prefill.get("employment", "")
        st.session_state.f_work_mode = prefill.get("work_mode", "")
        st.session_state.f_skills = prefill.get("skills", "")
        st.session_state.f_company = prefill.get("company", "")
        st.session_state.f_salary_min = int(prefill.get("salary_min") or 0)
        st.session_state.f_salary_max = int(prefill.get("salary_max") or 0)
        st.session_state.last_prefill_request = st.session_state.f_request


def _apply_suggestion(item: dict[str, str]) -> None:
    st.session_state.pending_prefill = {
        "request": item["label"],
        "title": item["role"],
        "location": item["location"],
        "currency": item["currency"],
    }


def _format_posting_salary(posting: dict[str, Any]) -> str:
    s_min = posting.get("salary_min")
    s_max = posting.get("salary_max")
    cur = posting.get("salary_currency") or ""
    per = posting.get("salary_period") or ""
    if s_min is None and s_max is None:
        return "Not disclosed"
    if s_min is not None and s_max is not None and s_min != s_max:
        base = f"{cur} {s_min:,.0f} - {s_max:,.0f}".strip()
    else:
        val = s_min if s_min is not None else s_max
        base = f"{cur} {val:,.0f}".strip()
    return f"{base} ({per})" if per and per != "unknown" else base


def _dict_to_df(dist: dict[str, int], key_col: str, val_col: str = "Postings") -> pd.DataFrame:
    return pd.DataFrame({key_col: list(dist.keys()), val_col: list(dist.values())})


def _bar_chart(df: pd.DataFrame, x_col: str, y_col: str, *, horizontal: bool = False, color: str = "#2563eb") -> alt.Chart:
    if horizontal:
        return (
            alt.Chart(df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=color)
            .encode(
                x=alt.X(f"{y_col}:Q", title=f"{y_col} (Count)"),
                y=alt.Y(f"{x_col}:N", sort="-x", title=x_col),
                tooltip=[x_col, y_col],
            )
            .properties(height=max(220, min(420, len(df) * 28)))
        )
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=color)
        .encode(
            x=alt.X(f"{x_col}:N", sort="-y", title=x_col, axis=alt.Axis(labelAngle=-25)),
            y=alt.Y(f"{y_col}:Q", title=f"{y_col} (Count)"),
            tooltip=[x_col, y_col],
        )
        .properties(height=280)
    )


def _arc_chart(df: pd.DataFrame, cat_col: str, val_col: str, *, donut: bool = False) -> alt.Chart:
    inner = 55 if donut else 0
    return (
        alt.Chart(df)
        .mark_arc(innerRadius=inner, outerRadius=105)
        .encode(
            theta=alt.Theta(field=val_col, type="quantitative"),
            color=alt.Color(field=cat_col, type="nominal", legend=alt.Legend(title=cat_col)),
            tooltip=[cat_col, val_col],
        )
        .properties(height=280)
    )


_init_session_state()
graph = get_compiled_graph()

# --- Header ---
st.markdown(
    """
    <div class="saas-header">
        <h1>Talent Market Scout Agent</h1>
        <p>Multi-source talent market intelligence, salary benchmarking, skill demand analytics, and explainable job recommendations.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar: Multi-Source API Status, Source Selection, Keys & Recent Searches ---
with st.sidebar:
    st.header("Platform & Source Status")
    api_status = get_api_status()

    if api_status["llm_ready"]:
        st.success(f"LLM Ready: `{api_status['llm_provider']}` / `{api_status['llm_model']}`")
    else:
        st.error(f"LLM Missing: `{api_status['llm_missing']}`")

    sources_meta = api_status.get("sources") or {}
    available_source_names: list[str] = []
    default_selected_sources: list[str] = []

    for src_name, meta in sources_meta.items():
        if meta.get("configured"):
            available_source_names.append(src_name)
            if meta.get("enabled"):
                default_selected_sources.append(src_name)

    selected_sources = st.multiselect(
        "Active Job Sources",
        options=available_source_names,
        default=default_selected_sources,
        help="Adzuna & Jooble are primary sources. TheirStack, Arbeitnow, and Remotive are optional additional sources.",
    )

    last_source_map: dict[str, dict[str, Any]] = {}
    if st.session_state.get("phase") == "completed" and st.session_state.get("final_state"):
        last_brief = (st.session_state.final_state or {}).get("market_brief") or {}
        for row in (last_brief.get("demand_summary") or {}).get("source_comparison") or []:
            last_source_map[str(row.get("source") or "").lower()] = row

    for src_name, meta in sources_meta.items():
        opt_tag = " (Optional)" if src_name in {"theirstack", "arbeitnow", "remotive"} else ""
        if not meta.get("configured"):
            st.caption(f"○ `{src_name.title()}`: Not configured (missing credentials)")
        elif src_name not in selected_sources:
            st.caption(f"◐ `{src_name.title()}`: Configured (Disabled in sidebar){opt_tag}")
        elif src_name in last_source_map:
            row = last_source_map[src_name]
            d_stat = row.get("detailed_status")
            cnt = int(row.get("retrieved_count", 0))
            if d_stat == "jobs_retrieved":
                st.caption(f"● `{src_name.title()}`: Request ok — **{cnt} jobs retrieved**{opt_tag}")
            elif d_stat == "no_matching_jobs":
                st.caption(f"◑ `{src_name.title()}`: Request ok — **0 matching jobs**{opt_tag}")
            elif d_stat == "rate_limited":
                st.caption(f"▲ `{src_name.title()}`: Rate limited{opt_tag}")
            elif d_stat == "authentication_failed":
                st.caption(f"✕ `{src_name.title()}`: Authentication failed{opt_tag}")
            else:
                st.caption(f"✕ `{src_name.title()}`: Request failed ({row.get('error_type') or 'error'}){opt_tag}")
        else:
            st.caption(f"● `{src_name.title()}`: Configured & Enabled{opt_tag}")

    with st.expander("Configure Session API Keys (Optional)"):
        st.caption("Held in memory for this session only; never written to disk or logs.")
        provider_choice = st.selectbox(
            "LLM Provider",
            options=["google", "openai"],
            index=0 if api_status["llm_provider"] == "google" else 1,
        )
        llm_key_input = st.text_input("LLM API Key", type="password")
        adzuna_id_input = st.text_input("ADZUNA_APP_ID", type="password")
        adzuna_key_input = st.text_input("ADZUNA_APP_KEY", type="password")
        jooble_key_input = st.text_input("JOOBLE_API_KEY", type="password")
        theirstack_key_input = st.text_input("THEIRSTACK_API_KEY", type="password")
        if st.button("Apply Session Keys"):
            os.environ["LLM_PROVIDER"] = provider_choice
            if provider_choice == "google":
                os.environ["LLM_MODEL"] = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
                if llm_key_input.strip():
                    os.environ["GOOGLE_API_KEY"] = llm_key_input.strip()
            else:
                os.environ["LLM_MODEL"] = "gpt-4o-mini"
                if llm_key_input.strip():
                    os.environ["OPENAI_API_KEY"] = llm_key_input.strip()
            if adzuna_id_input.strip():
                os.environ["ADZUNA_APP_ID"] = adzuna_id_input.strip()
            if adzuna_key_input.strip():
                os.environ["ADZUNA_APP_KEY"] = adzuna_key_input.strip()
            if jooble_key_input.strip():
                os.environ["JOOBLE_API_KEY"] = jooble_key_input.strip()
                os.environ["ENABLE_JOOBLE"] = "true"
            if theirstack_key_input.strip():
                os.environ["THEIRSTACK_API_KEY"] = theirstack_key_input.strip()
                os.environ["ENABLE_THEIRSTACK"] = "true"
            clear_settings_cache()
            st.rerun()

    if st.session_state.recent_searches:
        st.divider()
        st.subheader("Recent Searches")
        for idx, rec_item in enumerate(st.session_state.recent_searches[:5]):
            if st.button(rec_item["label"], key=f"recent_{idx}", use_container_width=True):
                st.session_state.pending_prefill = {
                    "request": rec_item["request"],
                    "title": rec_item.get("title", ""),
                    "location": rec_item.get("location", ""),
                    "currency": rec_item.get("currency", ""),
                    "experience": rec_item.get("experience", ""),
                    "employment": rec_item.get("employment", ""),
                    "work_mode": rec_item.get("work_mode", ""),
                    "skills": rec_item.get("skills", ""),
                    "company": rec_item.get("company", ""),
                    "salary_min": rec_item.get("salary_min", 0),
                    "salary_max": rec_item.get("salary_max", 0),
                }
                st.rerun()

    st.divider()
    st.caption(f"Execution Status: `{st.session_state.phase.upper()}`")
    st.caption(f"Thread ID: `{st.session_state.thread_id}`")
    if st.button("Reset Session", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.phase = "idle"
        st.session_state.interrupt_payload = None
        st.session_state.final_state = None
        st.session_state.error_text = None
        st.rerun()

api_status = get_api_status()

# --- Search Suggestions Bar ---
st.caption("Quick Search Suggestions:")
sug_cols = st.columns(len(SEARCH_SUGGESTIONS))
for col, item in zip(sug_cols, SEARCH_SUGGESTIONS):
    if col.button(item["label"], use_container_width=True):
        _apply_suggestion(item)
        st.rerun()

# --- Search Form ---
with st.form("search_form"):
    user_request = st.text_area(
        "Hiring Request",
        key="f_request",
        placeholder="e.g., Data Analyst, Bangalore  or  Find engineers in Texas",
        height=70,
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        job_title_input = st.text_input("Job Title", key="f_title", placeholder="e.g., Data Analyst")
    with c2:
        location_input = st.text_input("Location", key="f_location", placeholder="e.g., Bangalore")
    with c3:
        seniority = st.selectbox(
            "Experience Level",
            options=["", "Entry / Junior", "Mid-level", "Senior", "Lead / Principal"],
            key="f_experience",
            format_func=lambda x: "Any" if x == "" else x,
        )
    with c4:
        company_filter = st.text_input("Company Name (optional)", key="f_company", placeholder="e.g., IBM, Oracle")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        employment_type = st.selectbox(
            "Employment Type",
            options=["", "full_time", "part_time", "contract", "internship"],
            key="f_employment",
            format_func=lambda x: "Any" if x == "" else x.replace("_", " ").title(),
        )
    with c6:
        work_mode = st.selectbox(
            "Work Mode",
            options=["", "remote", "hybrid", "onsite"],
            key="f_work_mode",
            format_func=lambda x: "Any" if x == "" else ("On-site" if x == "onsite" else x.title()),
        )
    with c7:
        salary_min = st.number_input("Min Annual Salary (optional)", min_value=0, step=5000, key="f_salary_min")
    with c8:
        salary_max = st.number_input("Max Annual Salary (optional)", min_value=0, step=5000, key="f_salary_max")

    c9, c10 = st.columns([2, 1])
    with c9:
        required_skills_raw = st.text_input(
            "Required Skills (comma-separated, optional)",
            key="f_skills",
            placeholder="e.g., SQL, Python, Power BI, Tableau",
        )
    with c10:
        currency = st.text_input("Preferred Currency (optional)", key="f_currency", placeholder="e.g., INR, USD, GBP")

    require_plan_approval = st.checkbox(
        "Pause for search-plan approval before fetching (optional second HITL checkpoint)",
        value=False,
    )

    btn1, btn2, _ = st.columns([1.4, 1.0, 3.6])
    with btn1:
        submitted = st.form_submit_button("Search Talent Market", type="primary", use_container_width=True)
    with btn2:
        clear_clicked = st.form_submit_button("Clear Filters", use_container_width=True)

if clear_clicked:
    st.session_state.pending_clear = True
    st.rerun()

if submitted:
    # Sync combined request cleanly when explicit title/location are supplied or edited
    req_text = user_request.strip()
    title_text = job_title_input.strip()
    loc_text = location_input.strip()
    if title_text and loc_text and (
        not req_text or req_text == st.session_state.get("last_prefill_request", "")
    ):
        combined_req = f"{title_text}, {loc_text}"
    elif not req_text and (title_text or loc_text):
        combined_req = ", ".join(p for p in (title_text, loc_text) if p)
    else:
        combined_req = req_text

    parsed_skills = [s.strip() for s in required_skills_raw.split(",") if s.strip()]
    sal_min_val = float(salary_min) if salary_min and salary_min > 0 else None
    sal_max_val = float(salary_max) if salary_max and salary_max > 0 else None

    if not combined_req:
        st.warning("Please enter a hiring request or provide at least a Job Title and Location.")
    elif sal_min_val and sal_max_val and sal_min_val > sal_max_val:
        st.warning("Minimum salary cannot exceed maximum salary.")
    elif not selected_sources:
        st.warning("Select at least one active job source in the sidebar.")
    elif not api_status["llm_ready"]:
        st.error(
            f"Cannot start agent: `{api_status['llm_missing']}` is not configured. "
            "Add your key to `.env` or enter a session key in the sidebar."
        )
    else:
        recent_entry = {
            "label": combined_req[:42],
            "request": combined_req,
            "title": title_text,
            "location": loc_text,
            "currency": currency.strip().upper(),
            "experience": seniority,
            "employment": employment_type,
            "work_mode": work_mode,
            "skills": required_skills_raw.strip(),
            "company": company_filter.strip(),
            "salary_min": int(salary_min or 0),
            "salary_max": int(salary_max or 0),
        }
        st.session_state.recent_searches = [
            recent_entry,
            *[r for r in st.session_state.recent_searches if r["request"] != combined_req],
        ][:6]

        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.phase = "idle"
        st.session_state.final_state = None
        st.session_state.interrupt_payload = None
        st.session_state.error_text = None
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        initial_input = {
            "user_request": combined_req,
            "user_id": st.session_state.user_id,
            "job_role": title_text or None,
            "location": loc_text or None,
            "seniority": seniority or None,
            "employment_type": employment_type or None,
            "work_mode": work_mode or None,
            "currency": currency.strip().upper() or None,
            "salary_min": sal_min_val,
            "salary_max": sal_max_val,
            "required_skills": parsed_skills,
            "company_filter": company_filter.strip() or None,
            "enabled_sources": selected_sources,
            "require_plan_approval": require_plan_approval,
        }
        with st.spinner("Running multi-source LangGraph Scout (clarity -> parallel APIs -> dedupe -> analytics)..."):
            try:
                result = graph.invoke(initial_input, config=config)
                payload = _extract_interrupt_payload(graph, config, result)
                if payload is not None:
                    st.session_state.phase = "paused"
                    st.session_state.interrupt_payload = payload
                else:
                    st.session_state.phase = "completed"
                    st.session_state.final_state = result
                st.rerun()
            except Exception as exc:
                st.session_state.phase = "error"
                st.session_state.error_text = str(exc)
                st.rerun()

# --- Human-in-the-Loop Pause & Resume ---
if st.session_state.phase == "error":
    st.error(f"Workflow execution error: {st.session_state.error_text}")

elif st.session_state.phase == "paused" and st.session_state.interrupt_payload:
    payload = st.session_state.interrupt_payload
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    ptype = payload.get("type")

    if ptype == "clarification_needed":
        st.info(
            f"**Paused at `clarify_request` (`interrupt()`)** on thread `{st.session_state.thread_id}`. "
            "Answer the clarifying questions below to resume from the exact checkpoint."
        )
        if payload.get("reasoning"):
            st.caption(f"Reason: {payload['reasoning']}")

        questions = payload.get("questions") or []
        with st.form("clarification_form"):
            answers: dict[str, str] = {}
            for idx, q in enumerate(questions):
                answers[q] = st.text_input(q, key=f"clarify_q_{idx}")
            resumed = st.form_submit_button("Resume Agent", type="primary")

        if resumed:
            with st.spinner("Resuming LangGraph execution from checkpoint..."):
                try:
                    result = graph.invoke(Command(resume=answers), config=config)
                    next_payload = _extract_interrupt_payload(graph, config, result)
                    if next_payload is not None:
                        st.session_state.interrupt_payload = next_payload
                    else:
                        st.session_state.phase = "completed"
                        st.session_state.interrupt_payload = None
                        st.session_state.final_state = result
                    st.rerun()
                except Exception as exc:
                    st.session_state.phase = "error"
                    st.session_state.error_text = str(exc)
                    st.rerun()

    elif ptype == "approve_search_plan":
        st.info(f"**Paused at `approve_search_plan` (`interrupt()`)** on thread `{st.session_state.thread_id}`.")
        plan = payload.get("search_plan") or {}
        with st.form("approve_plan_form"):
            p_title = st.text_input("Primary Job Title", value=plan.get("primary_title", ""))
            p_loc = st.text_input("Location", value=plan.get("location", ""))
            p_alts = st.text_input(
                "Alternative Titles (comma-separated)",
                value=", ".join(plan.get("alternative_titles") or []),
            )
            p_days = st.number_input("Date Range (days)", min_value=1, max_value=90, value=int(plan.get("date_range_days", 30)))
            approved = st.form_submit_button("Approve & Resume Agent", type="primary")

        if approved:
            edited = {
                "primary_title": p_title.strip(),
                "location": p_loc.strip(),
                "alternative_titles": [t.strip() for t in p_alts.split(",") if t.strip()],
                "date_range_days": int(p_days),
            }
            with st.spinner("Fetching postings across sources and running market analysis..."):
                try:
                    result = graph.invoke(Command(resume=edited), config=config)
                    st.session_state.phase = "completed"
                    st.session_state.interrupt_payload = None
                    st.session_state.final_state = result
                    st.rerun()
                except Exception as exc:
                    st.session_state.phase = "error"
                    st.session_state.error_text = str(exc)
                    st.rerun()

# --- Completed Market Brief & SaaS Dashboard ---
if st.session_state.phase == "completed" and st.session_state.final_state:
    state = st.session_state.final_state
    brief = state.get("market_brief")
    markdown_text = state.get("market_brief_markdown") or ""
    unique_postings = state.get("unique_job_postings") or []
    fatal_error = state.get("fatal_error")

    if not brief:
        st.warning("Workflow completed without producing a market brief.")
    else:
        d = brief["demand_summary"]
        s = brief["salary_summary"]
        rn = brief["run_notes"]
        top_skills = brief.get("top_skills") or []
        source_comp = d.get("source_comparison") or []
        sources_with_jobs = sum(1 for row in source_comp if int(row.get("retrieved_count", 0)) > 0)
        sources_req_ok = sum(1 for row in source_comp if row.get("status") == "ok")
        sources_failed = sum(1 for row in source_comp if row.get("status") == "error")
        total_sources_checked = len(source_comp) or 1

        if fatal_error:
            st.error(f"Run halted with error: {fatal_error}")
        elif d["unique_postings_analysed"] == 0:
            st.warning(
                f"Search completed for **{brief['role']}** in **{brief['location']}**, "
                f"but **0 unique postings** were retrieved "
                f"({sources_with_jobs}/{total_sources_checked} source(s) returned jobs; "
                f"{sources_req_ok} request(s) succeeded with empty results, {sources_failed} failed). "
                "See the Source Comparison and Audit & Data Layers tabs for per-API diagnostics."
            )
        else:
            per_src_counts = ", ".join(
                f"{row.get('source').title()}: {row.get('retrieved_count', 0)}"
                for row in source_comp
                if row.get("enabled", True)
            )
            st.success(
                f"Market Intelligence Ready: **{brief['role']}** in **{brief['location']}** — "
                f"**{d['unique_postings_analysed']}** unique postings from **{sources_with_jobs}/{total_sources_checked}** "
                f"source(s) returning jobs ({per_src_counts}) across {rn['search_attempts']} search cycle(s)."
            )

        if rn.get("errors"):
            with st.expander("API Source Warnings / Partial Failures", expanded=(d["unique_postings_analysed"] == 0)):
                for err in rn["errors"]:
                    st.warning(err)

        # Primary 5 KPI Cards
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Jobs Retrieved", f"{d['postings_retrieved']:,}")
        k2.metric("Unique Jobs", f"{d['unique_postings_analysed']:,}", delta=f"-{d['duplicates_removed']} dupes" if d["duplicates_removed"] else None)
        k3.metric("Companies Hiring", d.get("unique_companies_count") or len(d.get("top_employers") or []))
        k4.metric(
            "Sources With Jobs",
            f"{sources_with_jobs} / {total_sources_checked}",
            delta=f"{sources_req_ok} ok / {sources_failed} failed" if source_comp else None,
        )
        k5.metric("Jobs With Salary Info", f"{s['disclosed_count']} ({s['disclosed_percentage']}%)")

        # Main Navigation Tabs
        (
            tab_overview,
            tab_demand,
            tab_salary,
            tab_skills,
            tab_sources,
            tab_match,
            tab_postings,
            tab_exports,
            tab_audit,
        ) = st.tabs(
            [
                "Overview",
                "Demand & Distribution",
                "Salary Intelligence",
                "Skills & Trends",
                "Source Comparison",
                "Job Recommendations",
                "Job Postings",
                "Exports & Reports",
                "Audit & Data Layers",
            ]
        )

        # 1. Overview
        with tab_overview:
            col_sum, col_out = st.columns([2, 1])
            with col_sum:
                st.subheader("Executive Summary")
                st.write(brief["summary"])
            with col_out:
                outlook = brief["hiring_outlook"]
                basis = outlook.get("assessment_basis", "indicative").title()
                st.subheader(f"Outlook: {outlook['outlook']} ({basis})")
                if outlook["outlook"] == "Insufficient evidence":
                    st.warning(outlook["reason"])
                else:
                    st.info(outlook["reason"])
                if outlook.get("metrics_used"):
                    om = outlook["metrics_used"]
                    st.caption(
                        f"Metrics used: {om.get('unique_postings_analysed', 0)} unique postings, "
                        f"{om.get('unique_companies', 0)} companies, "
                        f"{om.get('recent_7d_share', 0)}% posted in last 7d."
                    )

            if d["unique_postings_analysed"] == 0:
                st.warning(
                    "No job postings were retrieved for the active search criteria, so market insights "
                    "and AI job-description recommendations cannot be generated from real data."
                )
                if source_comp:
                    st.markdown("**Per-Source Retrieval Breakdown**")
                    for row in source_comp:
                        st.write(
                            f"- **{str(row.get('source') or '').title()}**: "
                            f"{row.get('status_label') or row.get('status')} "
                            f"({row.get('retrieved_count', 0)} retrieved)"
                            + (f" — {row['message']}" if row.get("message") else "")
                        )
            else:
                st.subheader("Evidence-Backed Market Insights")
                for ins in brief.get("insights") or []:
                    st.markdown(
                        f"- **[{ins['confidence']} Confidence | {ins['supporting_postings_count']} postings]** "
                        f"{ins['finding']}  \n  *Evidence:* {ins['evidence']}"
                    )
                    if ins.get("source_urls"):
                        links = " | ".join(f"[Source {i + 1}]({u})" for i, u in enumerate(ins["source_urls"][:3]))
                        st.caption(f"Sources: {links}")

                st.divider()
                st.subheader("AI Job Description Recommendations")
                st.caption("Generated by LLM from retrieved metrics (recommendations are advisory, not verified market facts).")
                rec = brief["recommendations"]
                st.write(f"- **Suggested Job Title:** {rec['suggested_job_title']}")
                if rec.get("salary_band_supported") and rec.get("suggested_salary_band"):
                    st.write(f"- **Suggested Salary Band:** {rec['suggested_salary_band']}")
                else:
                    st.write("- **Suggested Salary Band:** Insufficient data — no benchmark salary band recommended.")
                if rec.get("top_skills_to_highlight"):
                    st.write(f"- **Top Skills to Lead With:** {', '.join(rec['top_skills_to_highlight'])}")
                st.write(f"- **Rationale:** {rec['rationale']}")

        # 2. Demand & Distribution Charts
        with tab_demand:
            if d["unique_postings_analysed"] == 0:
                st.info("Insufficient data: 0 postings available for demand visualizations.")
            else:
                ch1, ch2 = st.columns(2)
                with ch1:
                    st.markdown("**Location Intelligence (Geography & Remote Scope)**")
                    loc_cls = d.get("location_classification") or {}
                    if loc_cls:
                        st.altair_chart(_bar_chart(_dict_to_df(loc_cls, "Location Scope"), "Location Scope", "Postings", color="#0284c7"), width="stretch")
                    st.markdown("**Top Posting Locations (Raw Labels)**")
                    loc_dist = d.get("location_distribution") or {}
                    if loc_dist:
                        st.altair_chart(_bar_chart(_dict_to_df(loc_dist, "Location"), "Location", "Postings"), width="stretch")
                    else:
                        st.info("Insufficient location data.")
                with ch2:
                    st.markdown("**Top Hiring Companies**")
                    employers = d.get("top_employers") or []
                    if employers:
                        emp_df = pd.DataFrame(
                            {"Company": [e["company"] for e in employers], "Postings": [e["posting_count"] for e in employers]}
                        )
                        st.altair_chart(_bar_chart(emp_df, "Company", "Postings", color="#0f766e"), width="stretch")
                    else:
                        st.info("Insufficient company disclosure data.")

                ch3, ch4, ch5 = st.columns(3)
                with ch3:
                    st.markdown("**Work Mode Distribution (Donut)**")
                    wm_dist = d.get("work_mode_distribution") or {}
                    if wm_dist:
                        st.altair_chart(_arc_chart(_dict_to_df(wm_dist, "Work Mode"), "Work Mode", "Postings", donut=True), width="stretch")
                    else:
                        st.info("Insufficient work mode data.")
                with ch4:
                    st.markdown("**Employment Type Distribution (Pie)**")
                    emp_dist = d.get("employment_type_distribution") or {}
                    if emp_dist:
                        st.altair_chart(_arc_chart(_dict_to_df(emp_dist, "Employment Type"), "Employment Type", "Postings", donut=False), width="stretch")
                    else:
                        st.info("Insufficient employment type data.")
                with ch5:
                    st.markdown("**Experience-Level Distribution**")
                    exp_dist = d.get("experience_distribution") or {}
                    if exp_dist:
                        st.altair_chart(_bar_chart(_dict_to_df(exp_dist, "Experience Level"), "Experience Level", "Postings", color="#7c3aed"), width="stretch")
                    else:
                        st.info("Insufficient experience data.")

                if d.get("top_employers"):
                    st.markdown("**Top Employers Detail**")
                    emp_tbl = pd.DataFrame(
                        [
                            {
                                "Company": e["company"],
                                "Postings": e["posting_count"],
                                "Locations": ", ".join(e.get("locations") or []) or "N/A",
                                "Sample Titles": ", ".join(e.get("job_titles") or []) or "N/A",
                                "Sample Posting": e["sample_urls"][0] if e.get("sample_urls") else None,
                            }
                            for e in d["top_employers"]
                        ]
                    )
                    st.dataframe(
                        emp_tbl,
                        width="stretch",
                        hide_index=True,
                        column_config={"Sample Posting": st.column_config.LinkColumn("Sample Posting")},
                    )

        # 3. Salary Intelligence
        with tab_salary:
            st.subheader("Compensation Intelligence")
            sample_n = s.get("sample_size") or 0
            st.write(
                f"Disclosed pay in **{s['disclosed_count']}** of **{d['unique_postings_analysed']}** "
                f"unique postings (**{s['disclosed_percentage']}%**) | Comparable Sample Size: **{sample_n}** posting(s)."
            )
            if s.get("period_breakdown"):
                subsets = ", ".join(f"{k}: {v}" for k, v in s["period_breakdown"].items())
                st.caption(f"Observed currency & period subsets: {subsets}")
            if s.get("sufficient_data"):
                cur = s.get("currency") or ""
                sc1, sc2, sc3, sc4, sc5, sc6 = st.columns(6)
                sc1.metric("Minimum", f"{cur} {s['minimum']:,.0f}" if s.get("minimum") is not None else "N/A")
                sc2.metric("25th Pct", f"{cur} {s['percentile_25']:,.0f}" if s.get("percentile_25") is not None else "N/A")
                sc3.metric("Median", f"{cur} {s['median']:,.0f}" if s.get("median") is not None else "N/A")
                sc4.metric("Average", f"{cur} {s['average']:,.0f}" if s.get("average") is not None else "N/A")
                sc5.metric("75th Pct", f"{cur} {s['percentile_75']:,.0f}" if s.get("percentile_75") is not None else "N/A")
                sc6.metric("Maximum", f"{cur} {s['maximum']:,.0f}" if s.get("maximum") is not None else "N/A")
                st.info(f"Middle 50% Range ({cur}, {s.get('period')}, n={sample_n}): **{s.get('middle_50_range')}**")

                comp_midpoints = [
                    ((p.get("salary_min") or p.get("salary_max")) + (p.get("salary_max") or p.get("salary_min"))) / 2.0
                    for p in unique_postings
                    if (p.get("salary_min") or p.get("salary_max"))
                    and p.get("salary_currency") == s.get("currency")
                    and p.get("salary_period") == s.get("period")
                ]
                if comp_midpoints:
                    st.markdown(f"**Salary Distribution Histogram ({cur}, {s.get('period')})**")
                    hist_df = pd.DataFrame({"Salary Midpoint": comp_midpoints})
                    hist_chart = (
                        alt.Chart(hist_df)
                        .mark_bar(color="#0284c7", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                        .encode(
                            x=alt.X("Salary Midpoint:Q", bin=alt.Bin(maxbins=12), title=f"Salary ({cur}, {s.get('period')})"),
                            y=alt.Y("count():Q", title="Number of Postings"),
                            tooltip=[alt.Tooltip("count():Q", title="Postings")],
                        )
                        .properties(height=280)
                    )
                    st.altair_chart(hist_chart, width="stretch")
            else:
                st.warning("Insufficient data: fewer than 3 comparable disclosed non-predicted postings in one currency and period.")

            for note in s.get("conversion_notes") or []:
                st.caption(note)
            for reason in s.get("exclusion_reasons") or []:
                st.caption(f"Exclusion: {reason}")
            if s.get("category_summaries"):
                st.markdown("**Separated Salary Categories (Never Mixing Pay Periods or Currencies)**")
                cat_df = pd.DataFrame(
                    [
                        {
                            "Currency": c["currency"],
                            "Pay Period": c["period"].title(),
                            "Sample Size": c["sample_size"],
                            "Median": f"{c['currency']} {c['median']:,.0f}",
                            "Average": f"{c['currency']} {c['average']:,.0f}",
                            "Range": c["range"],
                            "Sufficient (>=3)": "Yes" if c["sufficient_data"] else "No",
                        }
                        for c in s["category_summaries"]
                    ]
                )
                st.dataframe(cat_df, width="stretch", hide_index=True)

        # 4. Skills & Trends
        with tab_skills:
            st.subheader("Most In-Demand Technical Skills (From Unique Postings)")
            if top_skills:
                skills_df = pd.DataFrame(
                    [
                        {
                            "Skill": sk["skill_name"],
                            "Category": (sk.get("skill_category") or "technical").title(),
                            "Unique Postings": sk["posting_count"],
                            "Share (%)": sk["percentage_of_postings"],
                            "Required": sk.get("required_count", 0),
                            "Preferred": sk.get("preferred_count", 0),
                            "Mentioned Tech": sk.get("mentioned_count", sk.get("unspecified_count", 0)),
                            "Title Keyword": sk.get("title_keyword_count", 0),
                        }
                        for sk in top_skills
                    ]
                )
                tech_only_df = skills_df[skills_df["Category"] == "Technical"]
                chart_df = tech_only_df if not tech_only_df.empty else skills_df
                st.altair_chart(_bar_chart(chart_df, "Skill", "Unique Postings", horizontal=True, color="#2563eb"), width="stretch")
                st.dataframe(skills_df, width="stretch", hide_index=True)
            else:
                st.info("Insufficient data: no canonical technical skills extracted from retrieved descriptions.")

            col_co, col_ht = st.columns(2)
            with col_co:
                st.subheader("Skills Frequently Appearing Together")
                co_list = brief.get("skill_cooccurrence") or []
                if co_list:
                    co_df = pd.DataFrame(
                        [
                            {
                                "Skill Pair": c["pair"],
                                "Co-occurring Postings": c["cooccurrence_count"],
                                "Share (%)": c["percentage_of_postings"],
                            }
                            for c in co_list
                        ]
                    )
                    st.dataframe(co_df, width="stretch", hide_index=True)
                else:
                    st.info("Insufficient data: fewer than 2 postings shared multiple canonical skills.")

            with col_ht:
                st.subheader("Emerging Skill Trends")
                ht = brief.get("historical_trends") or {}
                if ht.get("available") and ht.get("emerging_skills"):
                    st.caption(ht.get("message", ""))
                    tr_df = pd.DataFrame(ht["emerging_skills"])
                    st.dataframe(tr_df, width="stretch", hide_index=True)
                else:
                    st.info(ht.get("message") or "Insufficient historical data.")

        # 5. Source Comparison
        with tab_sources:
            st.subheader("Job Source Contribution & Comparison")
            if source_comp:
                src_df = pd.DataFrame(
                    [
                        {
                            "Source": str(row.get("source") or "").title(),
                            "Configured": "Yes" if row.get("configured", True) else "No",
                            "Enabled": "Yes" if row.get("enabled", True) else "No",
                            "Status": row.get("status_label") or row.get("detailed_status") or row.get("status"),
                            "Raw Retrieved": row.get("retrieved_count", 0),
                            "Postings After Dedupe": row.get("unique_contributed", 0),
                            "Companies": row.get("unique_companies", 0),
                            "Salary Disclosed": row.get("salary_disclosed_count", 0),
                            "Salary Disclosed (%)": row.get("salary_disclosed_pct", 0.0),
                            "API Total Reported": row.get("api_total_reported"),
                            "Latency (ms)": row.get("latency_ms", 0),
                            "Notes / Error": row.get("message") or "; ".join(row.get("warnings") or []),
                        }
                        for row in source_comp
                    ]
                )
                total_raw_sum = int(src_df["Raw Retrieved"].sum()) if not src_df.empty else 0
                st.caption(
                    f"Reconciliation: **{total_raw_sum}** raw postings retrieved across sources → "
                    f"**{d['unique_postings_analysed']}** unique postings after removing "
                    f"**{d['duplicates_removed']}** duplicate(s) (cross-source overlaps retain attribution in every matching source)."
                )
                active_src_df = src_df[src_df["Postings After Dedupe"] > 0]
                if not active_src_df.empty:
                    st.altair_chart(_bar_chart(active_src_df, "Source", "Postings After Dedupe", color="#059669"), width="stretch")
                st.dataframe(src_df, width="stretch", hide_index=True)
            else:
                st.info("No source comparison telemetry recorded.")

        # 6. Job Recommendations
        with tab_match:
            st.subheader("Personalized Job Recommendations")
            if not unique_postings:
                st.info("No postings available to recommend.")
            else:
                st.caption("Adjust candidate preferences below to rank retrieved postings with transparent match explanations.")
                rc1, rc2, rc3, rc4 = st.columns(4)
                with rc1:
                    rec_skills_str = st.text_input(
                        "Required Skills (comma-separated)",
                        value=", ".join(state.get("required_skills") or []),
                        placeholder="e.g., SQL, Python, Power BI",
                        key="rec_skills",
                    )
                with rc2:
                    rec_pref_skills_str = st.text_input(
                        "Preferred Skills (optional)",
                        value="",
                        placeholder="e.g., Tableau, dbt, AWS",
                        key="rec_pref_skills",
                    )
                with rc3:
                    rec_exp = st.selectbox(
                        "Experience Tier",
                        options=["", "Entry / Junior", "Mid-level", "Senior", "Lead / Principal"],
                        index=0 if not state.get("seniority") else (
                            ["", "Entry / Junior", "Mid-level", "Senior", "Lead / Principal"].index(state["seniority"])
                            if state.get("seniority") in ["Entry / Junior", "Mid-level", "Senior", "Lead / Principal"]
                            else 0
                        ),
                        key="rec_exp",
                        format_func=lambda x: "Any" if x == "" else x,
                    )
                with rc4:
                    rec_loc = st.text_input("Preferred Location", value=brief.get("location") or "", key="rec_loc")

                rc5, rc6, rc7, rc8 = st.columns(4)
                with rc5:
                    rec_wm = st.selectbox("Work Mode Preference", ["", "remote", "hybrid", "onsite"], key="rec_wm", format_func=lambda x: "Any" if x == "" else x.title())
                with rc6:
                    rec_emp = st.selectbox("Employment Preference", ["", "full_time", "part_time", "contract", "internship"], key="rec_emp", format_func=lambda x: "Any" if x == "" else x.replace("_", " ").title())
                with rc7:
                    rec_sal = st.number_input(
                        "Target Minimum Annual Salary",
                        min_value=0,
                        step=5000,
                        value=int(state.get("salary_min") or 0),
                        key="rec_sal",
                    )
                with rc8:
                    rec_cur = st.text_input("Currency", value=(state.get("currency") or s.get("currency") or ""), key="rec_cur")

                prefs = CandidatePreferences(
                    target_role=brief.get("role") or "",
                    skills=[x.strip() for x in rec_skills_str.split(",") if x.strip()],
                    preferred_skills=[x.strip() for x in rec_pref_skills_str.split(",") if x.strip()],
                    experience_level=rec_exp,
                    preferred_location=rec_loc,
                    expected_salary_min=float(rec_sal) if rec_sal > 0 else None,
                    preferred_currency=rec_cur,
                    employment_type=rec_emp,
                    work_mode=rec_wm,
                )
                rec_out = recommend_jobs(unique_postings, prefs, top_n=15)
                st.warning(rec_out["disclaimer"])

                for idx, item in enumerate(rec_out["recommendations"], start=1):
                    srcs_label = ", ".join(item.get("sources") or [item.get("source") or "unknown"])
                    sal_str = _format_posting_salary(item)
                    safe_url = sanitize_job_url(item.get("job_url"))
                    url_html = (
                        f"<a href='{safe_url}' target='_blank' rel='noopener noreferrer'>Apply / View Original Posting ↗</a>"
                        if safe_url
                        else "Original URL unavailable"
                    )
                    unavail_txt = (
                        f" | Unavailable fields: {', '.join(item['unavailable_fields'])}"
                        if item.get("unavailable_fields")
                        else ""
                    )
                    st.markdown(
                        f"""
                        <div class="job-card">
                            <div class="job-card-title">{idx}. {item['title']} — {item['company']}</div>
                            <div class="job-card-meta">📍 {item['location']} &nbsp;|&nbsp; 💼 {item['employment_type'].replace('_', ' ').title()} &nbsp;|&nbsp; 🏠 {item['work_mode'].title()} &nbsp;|&nbsp; 🎓 {item['experience_level']}</div>
                            <div>
                                <span class="badge badge-score">Match Score: {item['match_score']}% (Verified: {item.get('criteria_verified', '0/0')} | Evaluated: {item.get('criteria_evaluated', 0)})</span>
                                <span class="badge badge-source">Sources: {srcs_label}</span>
                                <span class="badge badge-salary">Salary: {sal_str}</span>
                            </div>
                            <div style="margin-top:0.45rem;font-size:0.9rem;color:#334155;"><strong>Why it matches:</strong> {item['explanation']}{unavail_txt}</div>
                            <div style="margin-top:0.45rem;font-size:0.86rem;">{url_html}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        # 7. Job Postings (Rich Listings + Sorting)
        with tab_postings:
            st.subheader(f"Retrieved Unique Postings ({len(unique_postings)})")
            if not unique_postings:
                st.info("Zero job postings were retrieved in this run.")
            else:
                fc1, fc2, fc3 = st.columns([2, 1, 1])
                with fc1:
                    kw_filter = st.text_input("Filter listings by keyword, company, or skill", key="list_kw")
                with fc2:
                    sort_by = st.selectbox(
                        "Sort by",
                        options=["Relevance", "Latest posting", "Salary", "Company"],
                        key="list_sort",
                    )
                with fc3:
                    view_mode = st.radio("View", ["Cards", "Table"], horizontal=True, key="list_view")

                filtered = list(unique_postings)
                if kw_filter.strip():
                    q_l = kw_filter.strip().lower()
                    filtered = [
                        p
                        for p in filtered
                        if q_l in f"{p.get('title', '')} {p.get('company', '')} {p.get('location', '')} {p.get('description', '')} {' '.join(p.get('skills') or [])}".lower()
                    ]

                if sort_by == "Latest posting":
                    filtered.sort(key=lambda p: p.get("date_posted") or "", reverse=True)
                elif sort_by == "Salary":
                    filtered.sort(
                        key=lambda p: float(p.get("salary_max") or p.get("salary_min") or -1),
                        reverse=True,
                    )
                elif sort_by == "Company":
                    filtered.sort(key=lambda p: (p.get("company") or "zzzz").lower())

                st.caption(f"Showing **{len(filtered)}** of **{len(unique_postings)}** unique posting(s).")

                if st.button("Verify Link Availability (Top 10 Visible Postings)", key="check_links_btn"):
                    with st.spinner("Checking original posting URL availability..."):
                        link_checks = []
                        for p in filtered[:10]:
                            chk = check_url_availability(p.get("job_url"))
                            link_checks.append(
                                {
                                    "Title": p.get("title") or "Untitled",
                                    "Company": p.get("company") or "Undisclosed",
                                    "Availability": chk["status"].title(),
                                    "Detail": chk["note"],
                                    "URL": chk["url"],
                                }
                            )
                        st.dataframe(
                            pd.DataFrame(link_checks),
                            width="stretch",
                            hide_index=True,
                            column_config={"URL": st.column_config.LinkColumn("URL")},
                        )

                if view_mode == "Table":
                    postings_df = pd.DataFrame(
                        [
                            {
                                "Job Title": p.get("title") or "Untitled",
                                "Company": p.get("company") or "Undisclosed",
                                "Location": p.get("location") or "Unspecified",
                                "Salary": _format_posting_salary(p),
                                "Experience": p.get("experience_level") or "Unspecified",
                                "Employment Type": (p.get("employment_type") or "unspecified").replace("_", " ").title(),
                                "Work Mode": (p.get("work_mode") or "unknown").title(),
                                "Skills": ", ".join((p.get("skills") or [])[:6]) or "N/A",
                                "Sources": ", ".join(p.get("sources") or [p.get("source") or "unknown"]),
                                "Posted": (p.get("date_posted") or "Unknown")[:10],
                                "Apply URL": p.get("job_url"),
                            }
                            for p in filtered
                        ]
                    )
                    st.dataframe(
                        postings_df,
                        width="stretch",
                        hide_index=True,
                        column_config={"Apply URL": st.column_config.LinkColumn("Apply URL")},
                    )
                else:
                    for p in filtered[:50]:
                        srcs_txt = ", ".join(p.get("sources") or [p.get("source") or "unknown"])
                        skills_txt = ", ".join((p.get("skills") or [])[:8]) or "Not specified in snippet"
                        desc_preview = (p.get("description") or "No description returned.").strip()
                        if len(desc_preview) > 340:
                            desc_preview = desc_preview[:337] + "..."
                        sal_txt = _format_posting_salary(p)
                        safe_link = sanitize_job_url(p.get("job_url"))
                        url_link = (
                            f"<a href='{safe_link}' target='_blank' rel='noopener noreferrer'>Open Original Posting ↗</a>"
                            if safe_link
                            else "Original URL unavailable"
                        )
                        st.markdown(
                            f"""
                            <div class="job-card">
                                <div class="job-card-title">{p.get('title') or 'Untitled'} — {p.get('company') or 'Undisclosed'}</div>
                                <div class="job-card-meta">📍 {p.get('location') or 'Unspecified'} &nbsp;|&nbsp; 📅 {(p.get('date_posted') or 'Unknown')[:10]} &nbsp;|&nbsp; 💼 {(p.get('employment_type') or 'unspecified').replace('_', ' ').title()} &nbsp;|&nbsp; 🏠 {(p.get('work_mode') or 'unknown').title()} &nbsp;|&nbsp; 🎓 {p.get('experience_level') or 'Unspecified'}</div>
                                <div>
                                    <span class="badge badge-source">Source: {srcs_txt}</span>
                                    <span class="badge badge-salary">Salary: {sal_txt}</span>
                                </div>
                                <div style="margin-top:0.4rem;font-size:0.86rem;color:#334155;"><strong>Skills:</strong> {skills_txt}</div>
                                <div style="margin-top:0.35rem;font-size:0.88rem;color:#475569;">{desc_preview}</div>
                                <div style="margin-top:0.45rem;font-size:0.86rem;">{url_link}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

        # 8. Exports & Specialized Reports
        with tab_exports:
            st.subheader("Export Market Intelligence & Job Reports")
            st.caption(f"All exports reflect retrieved data for **{brief['role']} — {brief['location']}** collected at `{brief['generated_at']}`.")
            e1, e2, e3, e4 = st.columns(4)
            with e1:
                st.download_button(
                    "Download JSON (market_brief.json)",
                    data=json.dumps(brief, indent=2),
                    file_name="market_brief.json",
                    mime="application/json",
                    use_container_width=True,
                )
            with e2:
                st.download_button(
                    "Download Markdown (market_brief.md)",
                    data=markdown_text,
                    file_name="market_brief.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with e3:
                st.download_button(
                    "Download CSV (job_postings.csv)",
                    data=export_postings_csv(unique_postings, brief),
                    file_name="job_postings.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with e4:
                st.download_button(
                    "Download PDF Report (market_report.pdf)",
                    data=export_market_brief_pdf(brief, unique_postings),
                    file_name="market_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )

            st.divider()
            st.subheader("Specialized Analytical Reports")
            r1, r2, r3 = st.columns(3)
            with r1:
                st.download_button(
                    "Job-Source Comparison Report (.md)",
                    data=export_source_comparison_report(brief),
                    file_name="source_comparison_report.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with r2:
                st.download_button(
                    "Skills-Demand Report (.md)",
                    data=export_skills_demand_report(brief),
                    file_name="skills_demand_report.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with r3:
                st.download_button(
                    "Salary Analysis Report (.md)",
                    data=export_salary_analysis_report(brief),
                    file_name="salary_analysis_report.md",
                    mime="text/markdown",
                    use_container_width=True,
                )

        # 9. Audit & 4-Layer Data Provenance
        with tab_audit:
            st.subheader("4-Layer Evidence & Provenance Separation")
            layers = brief.get("data_layers") or {}
            if layers:
                l1, l2 = st.columns(2)
                with l1:
                    st.markdown("**1. Data Retrieved From APIs**")
                    st.json(layers.get("1_api_data_retrieved", {}))
                    st.markdown("**3. Insights Generated From Retrieved Data**")
                    st.json(layers.get("3_evidence_backed_insights", []))
                with l2:
                    st.markdown("**2. Data Processed by System**")
                    st.json(layers.get("2_system_processed_metrics", {}))
                    st.markdown("**4. Recommendations Generated by LLM**")
                    st.json(layers.get("4_ai_recommendations", {}))

            st.divider()
            st.subheader("Data Pipeline Audit Counts & Definitions")
            audit_rows = [
                {
                    "Metric": "API-Reported Index Totals",
                    "Count": d["api_total_reported"] if d.get("api_total_reported") is not None else "N/A",
                    "Definition": "Un-deduplicated sum of index counts reported by APIs that expose totals (excludes TheirStack).",
                },
                {
                    "Metric": "Actual Raw Postings Retrieved",
                    "Count": d["postings_retrieved"],
                    "Definition": "Total postings returned across all enabled API calls before validation/deduplication.",
                },
                {
                    "Metric": "Valid Normalized Postings",
                    "Count": d.get("valid_postings_count") or d["postings_retrieved"],
                    "Definition": f"Postings passing schema/title validation (rejected: {d.get('rejected_postings_count', 0)}).",
                },
                {
                    "Metric": "Duplicates Removed",
                    "Count": d["duplicates_removed"],
                    "Definition": "Exact ID/URL matches plus cross-source company+title+location similarity merges.",
                },
                {
                    "Metric": "Unique Postings Retained",
                    "Count": d["unique_postings_analysed"],
                    "Definition": "Distinct postings retained after deduplication.",
                },
                {
                    "Metric": "Postings Used for Analysis",
                    "Count": d["unique_postings_analysed"],
                    "Definition": "Exact unique dataset driving demand, salary, skills, charts, and exports.",
                },
            ]
            st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)

            st.subheader("Run Notes & Audit Trail")
            st.write(f"- **Original Request:** {rn['original_request']}")
            if rn.get("clarification_questions"):
                st.markdown("**Clarification Q&A (HITL):**")
                for q in rn["clarification_questions"]:
                    st.write(f"  - Q: {q} → A: {rn['clarification_answers'].get(q, '')}")
            else:
                st.write("- **Clarification:** Skipped (request was sufficiently clear).")
            if rn.get("search_queries"):
                st.write("- **Search Queries Executed:** " + "; ".join(rn["search_queries"]))
            st.write(f"- **Search Attempts:** {rn['search_attempts']}")
            st.write(f"- **Postings Retrieved / Analysed:** {rn['postings_retrieved']} / {rn['unique_postings_analysed']}")
            st.write(f"- **Confidence Thresholds:** {rn['confidence_thresholds_used']}")
            if rn.get("assumptions"):
                st.write("- **Assumptions:** " + "; ".join(rn["assumptions"]))
            if rn.get("missing_data"):
                st.write("- **Missing Data:** " + "; ".join(rn["missing_data"]))
            if rn.get("api_limitations"):
                st.write("- **API Limitations:** " + "; ".join(rn["api_limitations"]))
            if rn.get("audit_log"):
                with st.expander("Expandable Execution Audit Log", expanded=True):
                    for line in rn["audit_log"]:
                        st.text(line)
