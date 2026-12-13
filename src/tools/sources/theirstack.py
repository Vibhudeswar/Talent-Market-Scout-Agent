"""TheirStack Jobs Search API adapter."""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from src.config import get_settings
from src.schemas import JobPosting
from src.tools.sources.base import (
    JobSearchQuery,
    JobSource,
    SourceFetchResult,
    clean_html_text,
    http_request_with_retry,
    infer_experience_level,
    infer_work_mode,
    normalize_employment_type,
)
from src.utils.skills import extract_skills_from_text

logger = logging.getLogger(__name__)

THEIRSTACK_SEARCH_URL = "https://api.theirstack.com/v1/jobs/search"


def _normalize_theirstack_period(raw_period: str | None) -> str:
    if not raw_period:
        return "unknown"
    p = raw_period.strip().lower()
    if p in {"yearly", "annual", "year", "yr", "per_year"}:
        return "annual"
    if p in {"monthly", "month", "mo", "per_month"}:
        return "monthly"
    if p in {"hourly", "hour", "hr", "per_hour"}:
        return "hourly"
    return "unknown"


def parse_theirstack_posting(raw: Any) -> dict[str, Any] | None:
    """Normalize a TheirStack job item into the standard JobPosting dict."""
    if not isinstance(raw, dict):
        return None

    title = clean_html_text(raw.get("job_title") or raw.get("title"))
    if not title:
        return None

    description = clean_html_text(raw.get("description") or raw.get("job_description"))
    comp_obj = raw.get("company_object")
    company_name: str | None = None
    company_domain: str | None = None
    tech_skills: list[str] = []
    if isinstance(comp_obj, dict):
        company_name = (comp_obj.get("name") or "").strip() or None
        company_domain = (comp_obj.get("domain") or "").strip() or None
        for tech in comp_obj.get("technologies") or []:
            if isinstance(tech, dict) and tech.get("name"):
                tech_skills.append(str(tech["name"]).strip())
    if not company_name and raw.get("company"):
        company_name = str(raw.get("company")).strip() or None

    location = (raw.get("location") or raw.get("short_location") or raw.get("country") or "").strip() or None

    s_min: float | None = None
    s_max: float | None = None
    s_cur: str | None = None
    s_per: str | None = None
    sal_obj = raw.get("salary")
    if isinstance(sal_obj, dict):
        try:
            if sal_obj.get("min") is not None and float(sal_obj["min"]) > 0:
                s_min = float(sal_obj["min"])
        except (TypeError, ValueError):
            s_min = None
        try:
            if sal_obj.get("max") is not None and float(sal_obj["max"]) > 0:
                s_max = float(sal_obj["max"])
        except (TypeError, ValueError):
            s_max = None
        if s_min is not None or s_max is not None:
            raw_cur = (sal_obj.get("currency") or "").strip().upper()
            s_cur = raw_cur or None
            s_per = _normalize_theirstack_period(sal_obj.get("period"))
    elif (raw.get("min_annual_salary") or raw.get("max_annual_salary")) and raw.get("salary_currency"):
        try:
            s_min = float(raw["min_annual_salary"]) if raw.get("min_annual_salary") else None
            s_max = float(raw["max_annual_salary"]) if raw.get("max_annual_salary") else None
            if (s_min and s_min > 0) or (s_max and s_max > 0):
                s_cur = str(raw["salary_currency"]).strip().upper()
                s_per = "annual"
        except (TypeError, ValueError):
            s_min = s_max = None
    elif raw.get("min_annual_salary_usd") or raw.get("max_annual_salary_usd"):
        try:
            s_min = float(raw["min_annual_salary_usd"]) if raw.get("min_annual_salary_usd") else None
            s_max = float(raw["max_annual_salary_usd"]) if raw.get("max_annual_salary_usd") else None
            if (s_min and s_min > 0) or (s_max and s_max > 0):
                s_cur = "USD"
                s_per = "annual"
        except (TypeError, ValueError):
            s_min = s_max = None
    elif raw.get("salary_string"):
        from src.tools.sources.base import parse_salary_text

        s_min, s_max, s_cur, s_per = parse_salary_text(str(raw["salary_string"]))

    remote_flag = raw.get("remote") if isinstance(raw.get("remote"), bool) else None
    work_mode = infer_work_mode(title, location, description, remote_flag=remote_flag)
    exp_level = infer_experience_level(title, description, raw_seniority=raw.get("seniority"))
    emp_type = normalize_employment_type(raw.get("employment_type"), description)

    extracted = extract_skills_from_text(f"{title} {description}")
    merged_skills = sorted(extracted.union(set(tech_skills[:10])))

    job_url = (raw.get("url") or raw.get("final_url") or raw.get("source_url") or "").strip() or None
    posting_id = str(raw["id"]).strip() if raw.get("id") is not None else None
    date_posted = (raw.get("date_posted") or "").strip() or None

    posting = JobPosting(
        posting_id=posting_id,
        title=title,
        company=company_name,
        company_domain=company_domain,
        location=location,
        description=description,
        salary_min=s_min,
        salary_max=s_max,
        salary_currency=s_cur,
        salary_period=s_per,  # type: ignore[arg-type]
        date_posted=date_posted,
        employment_type=emp_type,
        work_mode=work_mode,
        experience_level=exp_level,
        skills=merged_skills,
        job_url=job_url,
        source="theirstack",
        sources=["theirstack"],
        source_urls={"theirstack": job_url} if job_url else {},
    )
    return posting.model_dump()


class TheirStackSource(JobSource):
    """TheirStack Jobs API implementation of JobSource."""

    name = "theirstack"
    requires_auth = True

    def is_configured(self) -> bool:
        return bool(get_settings().theirstack_api_key)

    def is_enabled(self) -> bool:
        s = get_settings()
        return bool(s.theirstack_api_key and s.enable_theirstack)

    def fetch(
        self,
        query: JobSearchQuery,
        client: httpx.Client | None = None,
    ) -> SourceFetchResult:
        started = time.perf_counter()
        settings = get_settings()
        api_key = settings.theirstack_api_key
        if not api_key:
            return SourceFetchResult(
                source=self.name,
                status="error",
                error_type="missing_credentials",
                message="THEIRSTACK_API_KEY is not configured.",
            )

        clean_title = (query.job_title or "").strip()
        if not clean_title:
            return SourceFetchResult(
                source=self.name,
                status="error",
                error_type="invalid_input",
                message="job_title must not be empty.",
            )

        # Protect TheirStack credit quota using THEIRSTACK_MAX_RESULTS cap
        credit_safe_limit = min(max(1, int(query.results_limit or 15)), settings.theirstack_max_results)
        cc = (query.country_code or settings.adzuna_default_country or "us").upper()
        max_days = min(max(1, int(query.max_days_old or 30)), 90)

        body: dict[str, Any] = {
            "page": 0,
            "limit": credit_safe_limit,
            "posted_at_max_age_days": max_days,
            "job_title_or": [clean_title],
            "job_country_code_or": [cc],
        }
        if query.location and query.location.strip():
            # Add city/region pattern filter cautiously via location string if not just country
            loc_clean = query.location.strip()
            if loc_clean.lower() not in {"us", "usa", "india", "uk", "remote"}:
                city_part = loc_clean.split(",")[0].strip()
                if city_part:
                    if city_part.lower() in {"bangalore", "bengaluru"}:
                        body["job_location_pattern_or"] = ["Bangalore", "Bengaluru"]
                    else:
                        body["job_location_pattern_or"] = [city_part]
        if query.work_mode == "remote":
            body["remote"] = True
        if query.company_name and query.company_name.strip():
            body["company_name_or"] = [query.company_name.strip()]

        owns_client = client is None
        http_client = client or httpx.Client(timeout=settings.jobs_api_timeout_seconds)

        try:
            resp = http_request_with_retry(
                http_client,
                "POST",
                THEIRSTACK_SEARCH_URL,
                source_name=self.name,
                json_body=body,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
            )
            if isinstance(resp, SourceFetchResult):
                resp.latency_ms = int((time.perf_counter() - started) * 1000)
                return resp

            try:
                payload = resp.json()
            except ValueError as exc:
                return SourceFetchResult(
                    source=self.name,
                    status="error",
                    error_type="malformed_response",
                    message=f"Malformed JSON from TheirStack API: {exc}",
                    latency_ms=int((time.perf_counter() - started) * 1000),
                )

            raw_items = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(raw_items, list):
                return SourceFetchResult(
                    source=self.name,
                    status="error",
                    error_type="malformed_response",
                    message="Unexpected TheirStack response structure (missing 'data' list).",
                    latency_ms=int((time.perf_counter() - started) * 1000),
                )

            metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
            api_total = metadata.get("total_results") if isinstance(metadata.get("total_results"), int) else None

            postings: list[dict[str, Any]] = []
            for item in raw_items:
                parsed = parse_theirstack_posting(item)
                if parsed is not None:
                    postings.append(parsed)

            return SourceFetchResult(
                source=self.name,
                status="ok",
                postings=postings,
                api_total_reported=api_total,
                warnings=[
                    f"TheirStack capped at {credit_safe_limit} posting(s) per query to conserve API credits."
                ],
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
        finally:
            if owns_client:
                http_client.close()
