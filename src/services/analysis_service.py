"""Market analysis service: demand, batch LLM extraction, and Pydantic brief synthesis."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import get_llm_with_fallback, get_settings
from src.schemas import (
    BatchInsightExtraction,
    BriefNarrativeDraft,
    DemandSummary,
    EmployerCount,
    HiringOutlook,
    Insight,
    MarketBrief,
    Recommendation,
    RunNotes,
    SalarySummary,
    SkillSummary,
)
from src.tools.sources.base import infer_experience_level, infer_work_mode, normalize_employment_type
from src.utils.location import summarize_location_intelligence
from src.utils.salary import analyze_compensation
from src.utils.skills import analyze_skills, compute_skill_cooccurrence

logger = logging.getLogger(__name__)


def _parse_iso_datetime(date_str: str | None) -> datetime | None:
    if not date_str:
        return None
    cleaned = date_str.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _format_emp_label(emp_raw: str | None) -> str:
    if not emp_raw:
        return "Unspecified"
    mapping = {
        "full_time": "Full-time",
        "part_time": "Part-time",
        "contract": "Contract",
        "internship": "Internship",
    }
    return mapping.get(emp_raw.lower(), emp_raw.replace("_", " ").title())


def _format_work_mode_label(wm_raw: str | None) -> str:
    if not wm_raw or wm_raw == "unknown":
        return "Unspecified"
    mapping = {
        "remote": "Remote",
        "hybrid": "Hybrid",
        "onsite": "On-site",
    }
    return mapping.get(wm_raw.lower(), wm_raw.title())


_STATUS_LABELS: dict[str, str] = {
    "jobs_retrieved": "Jobs retrieved",
    "no_matching_jobs": "No matching jobs found",
    "rate_limited": "Rate limited",
    "authentication_failed": "Authentication failed",
    "request_failed": "Request failed",
    "skipped": "Skipped",
}


def _derive_detailed_status(
    raw_status: str,
    retrieved_count: int,
    error_type: str | None,
) -> str:
    if raw_status == "skipped":
        return "authentication_failed" if error_type == "missing_credentials" else "skipped"
    if raw_status == "error":
        if error_type in {"invalid_credentials", "missing_credentials"}:
            return "authentication_failed"
        if error_type == "rate_limit":
            return "rate_limited"
        return "request_failed"
    if retrieved_count > 0:
        return "jobs_retrieved"
    return "no_matching_jobs"


def _build_source_comparison(
    unique_postings: list[dict[str, Any]],
    source_statuses: list[dict[str, Any]] | None = None,
    preferred_currency: str | None = None,
) -> list[dict[str, Any]]:
    """Build per-source comparison metrics separating configured, enabled, empty, and error states."""
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in unique_postings:
        srcs = p.get("sources") or [p.get("source") or "unknown"]
        for s in dict.fromkeys(str(x).lower() for x in srcs if x):
            by_source[s].append(p)

    status_map: dict[str, dict[str, Any]] = {}
    for st in source_statuses or []:
        name = str(st.get("source") or "").lower()
        if not name:
            continue
        prev = status_map.get(name)
        if prev is None:
            status_map[name] = dict(st)
        else:
            prev["retrieved_count"] = int(prev.get("retrieved_count", 0)) + int(st.get("retrieved_count", 0))
            if st.get("status") == "ok":
                prev["status"] = "ok"
                prev["error_type"] = None
                prev["message"] = st.get("message") or prev.get("message", "")
            elif prev.get("status") != "ok":
                prev["error_type"] = st.get("error_type") or prev.get("error_type")
                prev["message"] = st.get("message") or prev.get("message", "")

    all_names = list(dict.fromkeys([*status_map.keys(), *by_source.keys()]))
    comparison: list[dict[str, Any]] = []
    for name in all_names:
        postings_for_src = by_source.get(name, [])
        st = status_map.get(name, {})
        raw_status = st.get("status", "ok" if postings_for_src else "unknown")
        retrieved_count = int(st.get("retrieved_count", len(postings_for_src)))
        error_type = st.get("error_type")
        detailed = _derive_detailed_status(raw_status, retrieved_count, error_type)
        sal = analyze_compensation(postings_for_src, preferred_currency=preferred_currency) if postings_for_src else None
        companies = {
            (p.get("company") or "").strip()
            for p in postings_for_src
            if (p.get("company") or "").strip()
        }
        comparison.append(
            {
                "source": name,
                "configured": bool(st.get("configured", True)),
                "enabled": bool(st.get("enabled", raw_status != "skipped")),
                "status": raw_status,
                "detailed_status": detailed,
                "status_label": _STATUS_LABELS.get(detailed, detailed.replace("_", " ").title()),
                "retrieved_count": retrieved_count,
                "unique_contributed": len(postings_for_src),
                "unique_companies": len(companies),
                "salary_disclosed_count": sal.disclosed_count if sal else 0,
                "salary_disclosed_pct": sal.disclosed_percentage if sal else 0.0,
                "median_salary": sal.median if (sal and sal.sufficient_data) else None,
                "average_salary": sal.average if (sal and sal.sufficient_data) else None,
                "salary_currency": sal.currency if (sal and sal.sufficient_data) else None,
                "api_total_reported": st.get("api_total_reported"),
                "latency_ms": st.get("latency_ms", 0),
                "error_type": error_type,
                "message": st.get("message", ""),
                "warnings": st.get("warnings") or [],
            }
        )
    return comparison


def compute_demand_summary(
    unique_postings: list[dict[str, Any]],
    api_total_reported: int | None,
    postings_retrieved: int,
    duplicates_removed: int,
    source_statuses: list[dict[str, Any]] | None = None,
    preferred_currency: str | None = None,
    searched_location: str = "",
    searched_country_code: str = "",
    valid_postings_count: int | None = None,
    rejected_postings_count: int = 0,
    now: datetime | None = None,
) -> DemandSummary:
    """Compute factual demand, recency, work mode, experience, source, and employer metrics."""
    ref_now = now or datetime.now(timezone.utc)
    cutoff_7d = ref_now - timedelta(days=7)
    cutoff_30d = ref_now - timedelta(days=30)

    recent_7d = 0
    recent_30d = 0
    unknown_dates = 0
    undisclosed_companies = 0

    employer_counts: Counter[str] = Counter()
    employer_urls: dict[str, list[str]] = defaultdict(list)
    employer_locations: dict[str, list[str]] = defaultdict(list)
    employer_titles: dict[str, list[str]] = defaultdict(list)
    location_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    work_mode_counts: Counter[str] = Counter()
    experience_counts: Counter[str] = Counter()
    employment_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()

    for p in unique_postings:
        dt = _parse_iso_datetime(p.get("date_posted"))
        if dt is None:
            unknown_dates += 1
        else:
            if dt >= cutoff_7d:
                recent_7d += 1
            if dt >= cutoff_30d:
                recent_30d += 1

        loc_name = (p.get("location") or "").strip() or "Unspecified"
        location_counts[loc_name] += 1

        cat_name = (p.get("category") or "").strip()
        if cat_name:
            category_counts[cat_name] += 1

        wm = p.get("work_mode") or infer_work_mode(
            p.get("title"), p.get("location"), p.get("description")
        )
        work_mode_counts[_format_work_mode_label(wm)] += 1

        exp = p.get("experience_level") or infer_experience_level(
            p.get("title"), p.get("description")
        )
        experience_counts[exp or "Unspecified"] += 1

        emp = normalize_employment_type(p.get("employment_type"), p.get("description") or "") or p.get("employment_type")
        employment_counts[_format_emp_label(emp)] += 1

        srcs = p.get("sources") or [p.get("source") or "unknown"]
        for s in dict.fromkeys(str(x).lower() for x in srcs if x):
            source_counts[s] += 1

        comp = (p.get("company") or "").strip()
        if not comp:
            undisclosed_companies += 1
        else:
            employer_counts[comp] += 1
            url = p.get("job_url")
            if url and len(employer_urls[comp]) < 3 and url not in employer_urls[comp]:
                employer_urls[comp].append(url)
            if loc_name != "Unspecified" and loc_name not in employer_locations[comp] and len(employer_locations[comp]) < 5:
                employer_locations[comp].append(loc_name)
            p_title = (p.get("title") or "").strip()
            if p_title and p_title not in employer_titles[comp] and len(employer_titles[comp]) < 5:
                employer_titles[comp].append(p_title)

    top_employers = [
        EmployerCount(
            company=comp,
            posting_count=cnt,
            locations=employer_locations[comp],
            job_titles=employer_titles[comp],
            sample_urls=employer_urls[comp],
        )
        for comp, cnt in employer_counts.most_common(10)
    ]

    source_comparison = _build_source_comparison(
        unique_postings,
        source_statuses=source_statuses,
        preferred_currency=preferred_currency,
    )
    location_classification = summarize_location_intelligence(
        unique_postings,
        searched_location=searched_location,
        searched_country_code=searched_country_code,
    )
    api_totals_by_source = {
        str(row["source"]): int(row["api_total_reported"])
        for row in source_comparison
        if isinstance(row.get("api_total_reported"), int)
    }
    valid_count = valid_postings_count if valid_postings_count is not None else postings_retrieved

    evidence_notes: list[str] = [
        f"Retrieved {postings_retrieved} raw posting(s) ({valid_count} valid, {rejected_postings_count} rejected), "
        f"retaining {len(unique_postings)} unique posting(s) after removing {duplicates_removed} duplicate(s) "
        f"across {len(employer_counts)} unique employer(s)."
    ]
    if api_total_reported is not None:
        src_detail = ", ".join(f"{k}: {v:,}" for k, v in api_totals_by_source.items())
        evidence_notes.append(
            f"API-reported index totals (un-deduplicated sum across sources exposing counts"
            + (f" [{src_detail}]" if src_detail else "")
            + f"): {api_total_reported:,}."
        )
    if undisclosed_companies:
        evidence_notes.append(
            f"{undisclosed_companies} posting(s) did not list an employer name."
        )

    return DemandSummary(
        api_total_reported=api_total_reported,
        api_totals_by_source=api_totals_by_source,
        postings_retrieved=postings_retrieved,
        valid_postings_count=valid_count,
        rejected_postings_count=rejected_postings_count,
        unique_postings_analysed=len(unique_postings),
        duplicates_removed=duplicates_removed,
        recent_postings_7d=recent_7d,
        recent_postings_30d=recent_30d,
        unknown_date_count=unknown_dates,
        location_distribution=dict(location_counts.most_common(12)),
        location_classification=location_classification,
        category_distribution=dict(category_counts.most_common(12)),
        work_mode_distribution=dict(work_mode_counts),
        experience_distribution=dict(experience_counts),
        employment_type_distribution=dict(employment_counts),
        source_distribution=dict(source_counts),
        source_comparison=source_comparison,
        unique_companies_count=len(employer_counts),
        top_employers=top_employers,
        undisclosed_company_count=undisclosed_companies,
        evidence_notes=evidence_notes,
    )


def split_postings_into_batches(
    postings: list[dict[str, Any]],
    batch_size: int = 50,
) -> list[list[dict[str, Any]]]:
    """Split postings into bounded batches so LLM prompts stay well within context limits."""
    if not postings:
        return []
    size = max(1, batch_size)
    return [postings[i : i + size] for i in range(0, len(postings), size)]


def analyse_posting_batch(
    batch_index: int,
    total_batches: int,
    job_role: str,
    location: str,
    postings_batch: list[dict[str, Any]],
    llm: Any | None = None,
) -> dict[str, Any]:
    """Run LLM extraction on a single bounded batch of postings."""
    compact_items = []
    for idx, p in enumerate(postings_batch, start=1):
        desc = (p.get("description") or "").strip()
        if len(desc) > 350:
            desc = desc[:347] + "..."
        compact_items.append(
            {
                "id": p.get("posting_id") or f"item_{batch_index}_{idx}",
                "title": p.get("title"),
                "company": p.get("company") or "Undisclosed",
                "location": p.get("location") or "Unknown",
                "snippet": desc,
            }
        )

    system_prompt = (
        "You are analysing a batch of real job postings for a Talent Market Scout brief.\n"
        "Extract ONLY facts directly observed in the supplied postings. Never invent employers, "
        "salaries, or skills not present in the snippets."
    )
    human_prompt = (
        f"Target Role: {job_role}\n"
        f"Target Location: {location}\n"
        f"Batch {batch_index + 1} of {total_batches} ({len(postings_batch)} postings)\n\n"
        f"Postings:\n{compact_items}"
    )

    try:
        model = llm or get_llm_with_fallback(temperature=0.0)
        structured = model.with_structured_output(BatchInsightExtraction)
        result: BatchInsightExtraction = structured.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]
        )
        return result.model_dump()
    except Exception as exc:
        logger.warning("Batch %d LLM extraction failed (%s); using deterministic fallback.", batch_index, exc)
        observed_titles = list(
            dict.fromkeys((p.get("title") or "").strip() for p in postings_batch if p.get("title"))
        )[:8]
        return BatchInsightExtraction(
            batch_index=batch_index,
            posting_count=len(postings_batch),
            key_themes=[
                f"Batch {batch_index + 1} fallback summary covering {len(postings_batch)} postings "
                f"(LLM batch extraction unavailable: {exc})."
            ],
            role_title_variants_observed=observed_titles,
            seniority_signals=[],
            additional_skills_observed=[],
            evidence_posting_ids=[
                str(p.get("posting_id")) for p in postings_batch[:5] if p.get("posting_id")
            ],
        ).model_dump()


def merge_batch_analyses(batch_analyses: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge partial batch extraction outputs into one consolidated qualitative summary."""
    themes: list[str] = []
    title_variants: list[str] = []
    seniority_signals: list[str] = []
    extra_skills: list[str] = []
    evidence_ids: list[str] = []

    for b in sorted(batch_analyses, key=lambda x: x.get("batch_index", 0)):
        themes.extend(b.get("key_themes") or [])
        title_variants.extend(b.get("role_title_variants_observed") or [])
        seniority_signals.extend(b.get("seniority_signals") or [])
        extra_skills.extend(b.get("additional_skills_observed") or [])
        evidence_ids.extend(b.get("evidence_posting_ids") or [])

    return {
        "batches_merged": len(batch_analyses),
        "key_themes": list(dict.fromkeys(t for t in themes if t))[:12],
        "role_title_variants_observed": list(dict.fromkeys(t for t in title_variants if t))[:12],
        "seniority_signals": list(dict.fromkeys(s for s in seniority_signals if s))[:10],
        "additional_skills_observed": list(dict.fromkeys(s for s in extra_skills if s))[:15],
        "evidence_posting_ids": list(dict.fromkeys(e for e in evidence_ids if e))[:20],
    }


def _build_deterministic_narrative_fallback(
    role: str,
    location: str,
    demand: DemandSummary,
    salary: SalarySummary,
    skills: list[SkillSummary],
    evidence_urls: list[str],
) -> BriefNarrativeDraft:
    """Safe, truthful fallback brief when LLM synthesis fails or returns invalid output."""
    n = demand.unique_postings_analysed
    conf = "High" if n >= 20 else ("Medium" if n >= 8 else "Low")

    if n == 0:
        summary = (
            f"No matching job postings were retrieved for {role} in {location} during this search. "
            "Market conditions cannot be quantified from current API results."
        )
        outlook = HiringOutlook(
            outlook="Insufficient evidence",
            reason="Insufficient evidence: 0 matching postings were retrieved, so hiring competitiveness cannot be determined.",
        )
        insights = [
            Insight(
                finding="No active matching postings were retrieved from the Jobs API.",
                confidence="Low",
                supporting_postings_count=0,
                evidence="0 unique postings remained after querying and deduplication.",
                source_urls=[],
            )
        ]
    else:
        summary = (
            f"Analysis of {n} unique posting(s) for {role} in {location} shows active hiring "
            f"across {len(demand.top_employers)} named employer(s). "
            + (
                f"Disclosed {salary.currency} {salary.period} compensation has a median of "
                f"{salary.median:,.0f} (middle 50%: {salary.middle_50_range})."
                if salary.sufficient_data and salary.median is not None
                else f"Salary disclosure is limited ({salary.disclosed_percentage}% disclosed), "
                "preventing a reliable compensation benchmark."
            )
        )
        if n < 3:
            outlook = HiringOutlook(
                outlook="Insufficient evidence",
                reason=f"Insufficient evidence: only {n} unique posting(s) retrieved, which is too small to determine market outlook.",
            )
        else:
            outlook_label = "Competitive" if n >= 10 else "Hard to fill"
            outlook = HiringOutlook(
                outlook=outlook_label,  # type: ignore[arg-type]
                reason=f"Observed {n} unique posting(s) with {len(demand.top_employers)} active hiring employers.",
            )
        insights = [
            Insight(
                finding=f"Observed {n} unique active postings for {role} in {location}.",
                confidence=conf,  # type: ignore[arg-type]
                supporting_postings_count=n,
                evidence=f"Retrieved {demand.postings_retrieved} postings and removed {demand.duplicates_removed} duplicates.",
                source_urls=evidence_urls[:3],
            )
        ]
        if skills:
            top_sk = skills[0]
            insights.append(
                Insight(
                    finding=f"Most frequently requested skill is {top_sk.skill_name} ({top_sk.percentage_of_postings}%).",
                    confidence=conf,  # type: ignore[arg-type]
                    supporting_postings_count=top_sk.posting_count,
                    evidence=f"{top_sk.skill_name} appeared in {top_sk.posting_count} of {n} postings.",
                    source_urls=evidence_urls[:3],
                )
            )

    rec = Recommendation(
        suggested_job_title=role,
        suggested_salary_band=salary.middle_50_range if salary.sufficient_data else None,
        salary_band_supported=salary.sufficient_data,
        top_skills_to_highlight=[s.skill_name for s in skills[:5]],
        rationale=(
            "Based strictly on observed posting counts, disclosed pay ranges, and extracted skills."
        ),
    )
    return BriefNarrativeDraft(
        summary=summary,
        insights=insights,
        recommendations=rec,
        hiring_outlook=outlook,
    )


def record_and_compare_history(
    *,
    role: str,
    location: str,
    skills: list[SkillSummary],
    unique_count: int,
    history_dir: str | None = None,
) -> dict[str, Any]:
    """Compare current skill share against stored snapshots for the same role/location."""
    if unique_count == 0:
        return {
            "available": False,
            "message": "Insufficient data: 0 postings analysed.",
            "prior_snapshots": 0,
            "emerging_skills": [],
        }

    settings = get_settings()
    base_dir = Path(history_dir or settings.scout_history_dir)
    slug = re.sub(r"[^a-z0-9]+", "_", f"{role}_{location}".lower()).strip("_") or "market"
    history_file = base_dir / f"{slug}.jsonl"

    prior_records: list[dict[str, Any]] = []
    try:
        if history_file.exists():
            for line in history_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    prior_records.append(json.loads(line))
    except Exception as exc:
        logger.debug("Could not read historical snapshots: %s", exc)

    current_skill_shares = {s.skill_name: s.percentage_of_postings for s in skills}
    snapshot = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "role": role,
        "location": location,
        "unique_postings": unique_count,
        "skill_shares": current_skill_shares,
    }
    try:
        base_dir.mkdir(parents=True, exist_ok=True)
        with history_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(snapshot) + "\n")
    except Exception as exc:
        logger.debug("Could not persist historical snapshot: %s", exc)

    if not prior_records:
        return {
            "available": False,
            "message": "Insufficient historical data (first recorded snapshot for this role and location).",
            "prior_snapshots": 0,
            "emerging_skills": [],
        }

    prev = prior_records[-1]
    prev_shares: dict[str, float] = prev.get("skill_shares") or {}
    emerging: list[dict[str, Any]] = []
    for sk, curr_pct in current_skill_shares.items():
        prev_pct = float(prev_shares.get(sk, 0.0))
        delta = round(curr_pct - prev_pct, 1)
        if delta != 0.0:
            emerging.append(
                {
                    "skill": sk,
                    "current_pct": curr_pct,
                    "previous_pct": prev_pct,
                    "delta_pct": delta,
                    "direction": "rising" if delta > 0 else "cooling",
                }
            )
    emerging.sort(key=lambda x: x["delta_pct"], reverse=True)
    return {
        "available": True,
        "message": f"Compared against prior snapshot from {prev.get('timestamp', 'earlier run')[:10]} ({prev.get('unique_postings', 0)} postings).",
        "prior_snapshots": len(prior_records),
        "emerging_skills": emerging[:10],
    }


def synthesize_market_brief(
    *,
    role: str,
    location: str,
    original_request: str,
    clarification_questions: list[str],
    clarification_answers: dict[str, str],
    search_queries: list[str] | None = None,
    search_attempts: int,
    demand: DemandSummary,
    salary: SalarySummary,
    skills: list[SkillSummary],
    skill_cooccurrence: list[dict[str, Any]] | None = None,
    historical_trends: dict[str, Any] | None = None,
    search_criteria: dict[str, Any] | None = None,
    merged_batches: dict[str, Any],
    unique_postings: list[dict[str, Any]],
    assumptions: list[str],
    missing_data: list[str],
    api_limitations: list[str],
    errors: list[str],
    audit_log: list[str],
    llm: Any | None = None,
) -> MarketBrief:
    """Combine deterministic metrics and LLM narrative into a validated MarketBrief."""
    evidence_urls = list(
        dict.fromkeys(p.get("job_url") for p in unique_postings if p.get("job_url"))
    )[:25]

    if demand.unique_postings_analysed == 0:
        draft = _build_deterministic_narrative_fallback(
            role, location, demand, salary, skills, evidence_urls
        )
    else:
        system_prompt = (
            "You are a Senior Talent Market Analyst creating an evidence-backed Market Brief for a client.\n"
            "STRICT GROUNDING RULES:\n"
            "1. Every number MUST come directly from the supplied metrics. Never invent counts, companies, or pay.\n"
            "2. Summary must be 2-3 clear sentences and MUST match the verified salary_summary dataset: "
            "if salary_summary.sufficient_data is True, cite the exact sample_size, currency, period, median, "
            "or middle_50_range; if False, state clearly that salary data is insufficient.\n"
            "3. Confidence thresholds: High (>=20 postings with consistent evidence), Medium (8-19 postings or "
            "partial disclosure), Low (<8 postings or thin evidence).\n"
            "4. If salary_summary.sufficient_data is False, you MUST set salary_band_supported=False and "
            "suggested_salary_band=None.\n"
            "5. Hiring outlook: when >=3 postings exist, choose 'Favourable', 'Competitive', or 'Hard to fill' with "
            "a one-line evidence-backed reason; when <3 postings exist, choose 'Insufficient evidence'.\n"
            "6. Include relevant source_urls from the provided evidence_urls on insights."
        )
        analysis_payload = {
            "role": role,
            "location": location,
            "demand_summary": demand.model_dump(),
            "salary_summary": salary.model_dump(),
            "top_skills": [s.model_dump() for s in skills],
            "qualitative_themes": merged_batches,
            "sample_evidence_urls": evidence_urls[:10],
        }
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Grounded Analysis Data:\n{analysis_payload}"),
        ]
        try:
            model = llm or get_llm_with_fallback(temperature=0.0)
            structured = model.with_structured_output(BriefNarrativeDraft)
            draft = structured.invoke(messages)
        except Exception as exc:
            logger.warning("Brief narrative LLM generation failed (%s); using deterministic fallback.", exc)
            errors = [*errors, f"LLM brief synthesis fallback used: {exc}"]
            draft = _build_deterministic_narrative_fallback(
                role, location, demand, salary, skills, evidence_urls
            )

    # Deterministic metrics-based outlook classification & indicative vs comparative labeling.
    n_unique = demand.unique_postings_analysed
    n_companies = demand.unique_companies_count
    recent_7d_ratio = round((demand.recent_postings_7d / n_unique), 3) if n_unique > 0 else 0.0
    hist_available = bool((historical_trends or {}).get("available"))
    outlook_metrics = {
        "unique_postings_analysed": n_unique,
        "unique_companies": n_companies,
        "recent_postings_7d": demand.recent_postings_7d,
        "recent_7d_share": round(recent_7d_ratio * 100.0, 1),
        "historical_baseline_available": hist_available,
    }
    if n_unique < 3:
        draft.hiring_outlook = HiringOutlook(
            outlook="Insufficient evidence",
            reason=(
                f"Insufficient evidence: only {n_unique} unique posting(s) "
                "analysed, which is too small to determine hiring outlook."
            ),
            assessment_basis="indicative",
            metrics_used=outlook_metrics,
        )
    else:
        if n_unique >= 40 and n_companies >= 25 and recent_7d_ratio >= 0.25:
            computed_outlook = "Competitive"
            basis_detail = (
                f"{n_unique} unique postings across {n_companies} employers with "
                f"{round(recent_7d_ratio * 100.0, 1)}% posted in the last 7 days indicate high multi-employer competition."
            )
        elif n_unique >= 15 and n_companies >= 10:
            computed_outlook = "Balanced"
            basis_detail = (
                f"{n_unique} unique postings across {n_companies} employers "
                f"({round(recent_7d_ratio * 100.0, 1)}% recent 7d) reflect steady, balanced market demand."
            )
        else:
            computed_outlook = "Favourable"
            basis_detail = (
                f"{n_unique} unique postings across {n_companies} employers show focused demand "
                "with moderate multi-employer competition."
            )

        basis_tag: Literal["indicative", "comparative"] = "comparative" if hist_available else "indicative"
        prefix = (
            "Comparative assessment (backed by prior snapshot): "
            if hist_available
            else "Indicative assessment (no historical/comparative baseline available): "
        )
        draft.hiring_outlook = HiringOutlook(
            outlook=computed_outlook,  # type: ignore[arg-type]
            reason=f"{prefix}{basis_detail}",
            assessment_basis=basis_tag,
            metrics_used=outlook_metrics,
        )
    if not salary.sufficient_data:
        draft.recommendations.salary_band_supported = False
        draft.recommendations.suggested_salary_band = None
        # Ensure executive summary never presents unverified salary figures when data is insufficient.
        if re.search(r"(?:₹|\$|£|€|\bINR\b|\bUSD\b|\bGBP\b|\bEUR\b)\s*\d", draft.summary):
            draft.summary = (
                f"Analysis of {demand.unique_postings_analysed} unique posting(s) for {role} in {location} "
                f"across {demand.unique_companies_count} employer(s) shows active hiring, though comparable "
                f"disclosed salary data is insufficient ({salary.sample_size} comparable posting(s); "
                f"{salary.disclosed_count} total disclosed) to establish a reliable compensation benchmark."
            )
    elif not draft.recommendations.suggested_salary_band:
        draft.recommendations.suggested_salary_band = salary.middle_50_range
        draft.recommendations.salary_band_supported = True

    max_n = demand.unique_postings_analysed
    for ins in draft.insights:
        if ins.supporting_postings_count > max_n:
            ins.supporting_postings_count = max_n
        if not ins.source_urls and evidence_urls:
            ins.source_urls = evidence_urls[:2]

    run_notes = RunNotes(
        original_request=original_request,
        clarification_questions=clarification_questions,
        clarification_answers=clarification_answers,
        search_queries=search_queries or [],
        search_attempts=search_attempts,
        postings_retrieved=demand.postings_retrieved,
        unique_postings_analysed=demand.unique_postings_analysed,
        duplicates_removed=demand.duplicates_removed,
        assumptions=assumptions,
        missing_data=missing_data,
        api_limitations=api_limitations,
        errors=errors,
        audit_log=audit_log,
    )

    data_layers = {
        "1_api_data_retrieved": {
            "definition": "Direct outputs returned by configured job APIs prior to deduplication.",
            "api_reported_index_sum": demand.api_total_reported,
            "api_reported_index_note": (
                "Un-deduplicated sum of matching index counts reported by APIs exposing totals; "
                "excludes APIs without totals (e.g. TheirStack) and may pre-date client-side filtering."
            ),
            "api_totals_by_source": demand.api_totals_by_source,
            "actual_raw_postings_retrieved": demand.postings_retrieved,
            "source_comparison": demand.source_comparison,
        },
        "2_system_processed_metrics": {
            "definition": "Deterministic metrics computed strictly after validation and cross-source deduplication.",
            "actual_raw_postings_retrieved": demand.postings_retrieved,
            "valid_normalized_postings": demand.valid_postings_count,
            "rejected_malformed_postings": demand.rejected_postings_count,
            "unique_postings_retained": demand.unique_postings_analysed,
            "duplicates_removed": demand.duplicates_removed,
            "postings_used_for_analysis": demand.unique_postings_analysed,
            "unique_companies_count": demand.unique_companies_count,
            "location_classification": demand.location_classification,
            "work_mode_distribution": demand.work_mode_distribution,
            "experience_distribution": demand.experience_distribution,
            "employment_type_distribution": demand.employment_type_distribution,
            "salary_summary_sufficient": salary.sufficient_data,
            "salary_sample_size": salary.sample_size,
            "skills_extracted_count": len(skills),
            "skill_cooccurrence_pairs": len(skill_cooccurrence or []),
        },
        "3_evidence_backed_insights": [ins.model_dump() for ins in draft.insights],
        "4_ai_recommendations": {
            "disclaimer": "AI-generated recommendations grounded in retrieved metrics; not independent market facts.",
            "recommendations": draft.recommendations.model_dump(),
        },
    }

    return MarketBrief(
        role=role,
        location=location,
        summary=draft.summary,
        demand_summary=demand,
        salary_summary=salary,
        top_skills=skills,
        skill_cooccurrence=skill_cooccurrence or [],
        historical_trends=historical_trends or {
            "available": False,
            "message": "Insufficient historical data.",
            "prior_snapshots": 0,
            "emerging_skills": [],
        },
        insights=draft.insights,
        recommendations=draft.recommendations,
        hiring_outlook=draft.hiring_outlook,
        run_notes=run_notes,
        search_criteria=search_criteria or {"role": role, "location": location},
        data_layers=data_layers,
        evidence_urls=evidence_urls,
    )


def run_quantitative_analysis(
    unique_postings: list[dict[str, Any]],
    api_total_reported: int | None,
    postings_retrieved: int,
    duplicates_removed: int,
    preferred_currency: str | None = None,
    source_statuses: list[dict[str, Any]] | None = None,
    searched_location: str = "",
    searched_country_code: str = "",
    valid_postings_count: int | None = None,
    rejected_postings_count: int = 0,
) -> tuple[DemandSummary, SalarySummary, list[SkillSummary], list[dict[str, Any]]]:
    """Run deterministic demand, compensation, skills, and co-occurrence calculations."""
    demand = compute_demand_summary(
        unique_postings=unique_postings,
        api_total_reported=api_total_reported,
        postings_retrieved=postings_retrieved,
        duplicates_removed=duplicates_removed,
        source_statuses=source_statuses,
        preferred_currency=preferred_currency,
        searched_location=searched_location,
        searched_country_code=searched_country_code,
        valid_postings_count=valid_postings_count,
        rejected_postings_count=rejected_postings_count,
    )
    salary = analyze_compensation(
        postings=unique_postings,
        preferred_currency=preferred_currency,
    )
    skills = analyze_skills(postings=unique_postings, top_n=15)
    cooccurrence = compute_skill_cooccurrence(postings=unique_postings, top_n=12)
    return demand, salary, skills, cooccurrence
