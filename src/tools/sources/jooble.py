"""Jooble Jobs REST API adapter."""

from __future__ import annotations

import logging
import math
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
    parse_salary_text,
)
from src.utils.skills import extract_skills_from_text

logger = logging.getLogger(__name__)

_JOOBLE_GLOBAL_URL = "https://jooble.org/api"

_COUNTRY_NAME_MAP: dict[str, str] = {
    "us": "United States",
    "in": "India",
    "gb": "United Kingdom",
    "ca": "Canada",
    "au": "Australia",
    "de": "Germany",
    "fr": "France",
    "nl": "Netherlands",
    "sg": "Singapore",
}

_COUNTRY_DEFAULT_CURRENCY: dict[str, str] = {
    "us": "USD",
    "in": "INR",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "sg": "SGD",
}


def parse_jooble_posting(raw: Any, country_code: str = "us") -> dict[str, Any] | None:
    """Normalize a raw Jooble job object into the standard JobPosting dict."""
    if not isinstance(raw, dict):
        return None

    title = clean_html_text(raw.get("title"))
    if not title:
        return None

    description = clean_html_text(raw.get("snippet") or raw.get("description"))
    company = (raw.get("company") or "").strip() or None
    location = (raw.get("location") or "").strip() or None
    job_url = (raw.get("link") or "").strip() or None
    raw_id = raw.get("id")
    posting_id = str(raw_id).strip() if raw_id is not None else None
    date_posted = (raw.get("updated") or "").strip() or None

    raw_salary = raw.get("salary")
    salary_raw_str = str(raw_salary).strip() if raw_salary else None
    default_cur = _COUNTRY_DEFAULT_CURRENCY.get(country_code.lower(), "USD")
    s_min, s_max, s_cur, s_per = parse_salary_text(salary_raw_str, default_currency=default_cur)

    emp_type = normalize_employment_type(raw.get("type"), description)
    work_mode = infer_work_mode(title, location, description)
    exp_level = infer_experience_level(title, description)
    skills = sorted(extract_skills_from_text(f"{title} {description}"))
    partner_source = (raw.get("source") or "").strip()

    posting = JobPosting(
        posting_id=posting_id,
        title=title,
        company=company,
        location=location,
        description=description,
        salary_min=s_min,
        salary_max=s_max,
        salary_currency=s_cur,
        salary_period=s_per,  # type: ignore[arg-type]
        salary_raw=salary_raw_str,
        date_posted=date_posted,
        employment_type=emp_type,
        work_mode=work_mode,
        experience_level=exp_level,
        category=f"Partner: {partner_source}" if partner_source else None,
        skills=skills,
        job_url=job_url,
        source="jooble",
        sources=["jooble"],
        source_urls={"jooble": job_url} if job_url else {},
    )
    return posting.model_dump()


class JoobleSource(JobSource):
    """Jooble Jobs API implementation of JobSource."""

    name = "jooble"
    requires_auth = True

    def is_configured(self) -> bool:
        return bool(get_settings().jooble_api_key)

    def is_enabled(self) -> bool:
        s = get_settings()
        return bool(s.jooble_api_key and s.enable_jooble)

    def fetch(
        self,
        query: JobSearchQuery,
        client: httpx.Client | None = None,
    ) -> SourceFetchResult:
        started = time.perf_counter()
        settings = get_settings()
        api_key = settings.jooble_api_key
        if not api_key:
            return SourceFetchResult(
                source=self.name,
                status="error",
                error_type="missing_credentials",
                message="JOOBLE_API_KEY is not configured.",
            )

        clean_title = (query.job_title or "").strip()
        if not clean_title:
            return SourceFetchResult(
                source=self.name,
                status="error",
                error_type="invalid_input",
                message="job_title must not be empty.",
            )

        cc = (query.country_code or settings.adzuna_default_country or "us").lower()
        country_name = _COUNTRY_NAME_MAP.get(cc, "")
        raw_loc = (query.location or "").strip()
        jooble_loc = raw_loc
        if raw_loc and cc != "us" and country_name and country_name.lower() not in raw_loc.lower():
            jooble_loc = f"{raw_loc}, {country_name}"

        keywords = clean_title
        if query.work_mode == "remote" and "remote" not in keywords.lower():
            keywords = f"{keywords} remote"

        limit = max(1, min(int(query.results_limit or 50), 100))
        per_page = min(50, limit)
        max_pages = min(3, math.ceil(limit / per_page))

        collected: list[dict[str, Any]] = []
        api_total: int | None = None
        warnings: list[str] = []

        owns_client = client is None
        http_client = client or httpx.Client(timeout=settings.jobs_api_timeout_seconds)

        try:
            url = f"{_JOOBLE_GLOBAL_URL}/{api_key}"
            for page in range(1, max_pages + 1):
                body: dict[str, Any] = {
                    "keywords": query.company_name.strip() if (query.company_name and not clean_title) else keywords,
                    "location": jooble_loc,
                    "page": page,
                    "ResultOnPage": per_page,
                }
                if query.salary_min and query.salary_min > 0:
                    body["salary"] = int(query.salary_min)
                if query.company_name and query.company_name.strip() and query.company_name.lower() not in keywords.lower():
                    body["keywords"] = f"{keywords} {query.company_name.strip()}".strip()

                resp = http_request_with_retry(
                    http_client,
                    "POST",
                    url,
                    source_name=self.name,
                    json_body=body,
                    headers={"Content-Type": "application/json"},
                )

                if isinstance(resp, SourceFetchResult):
                    if collected:
                        warnings.append(resp.message)
                        break
                    resp.latency_ms = int((time.perf_counter() - started) * 1000)
                    return resp

                try:
                    payload = resp.json()
                except ValueError as exc:
                    msg = f"Malformed JSON response from Jooble API on page {page}: {exc}"
                    if collected:
                        warnings.append(msg)
                        break
                    return SourceFetchResult(
                        source=self.name,
                        status="error",
                        error_type="malformed_response",
                        message=msg,
                        latency_ms=int((time.perf_counter() - started) * 1000),
                    )

                if not isinstance(payload, dict) or not isinstance(payload.get("jobs"), list):
                    msg = f"Unexpected Jooble response structure on page {page}."
                    if collected:
                        warnings.append(msg)
                        break
                    return SourceFetchResult(
                        source=self.name,
                        status="error",
                        error_type="malformed_response",
                        message=msg,
                        latency_ms=int((time.perf_counter() - started) * 1000),
                    )

                # If city+country returned 0 on page 1, fallback once to country-level Jooble query
                if page == 1 and not payload["jobs"] and country_name and jooble_loc.lower() != country_name.lower():
                    jooble_loc = country_name
                    body["location"] = jooble_loc
                    retry_resp = http_request_with_retry(
                        http_client,
                        "POST",
                        url,
                        source_name=self.name,
                        json_body=body,
                        headers={"Content-Type": "application/json"},
                    )
                    if not isinstance(retry_resp, SourceFetchResult):
                        try:
                            retry_payload = retry_resp.json()
                            if isinstance(retry_payload, dict) and isinstance(retry_payload.get("jobs"), list):
                                payload = retry_payload
                                warnings.append(
                                    f"Jooble broadened location to '{country_name}' due to 0 city-exact matches."
                                )
                        except ValueError:
                            pass

                if api_total is None and isinstance(payload.get("totalCount"), int):
                    api_total = payload["totalCount"]

                raw_jobs = payload["jobs"]
                if not raw_jobs:
                    break

                for item in raw_jobs:
                    parsed = parse_jooble_posting(item, country_code=cc)
                    if parsed is None:
                        continue
                    if query.company_name and query.company_name.strip():
                        comp = (parsed.get("company") or "").lower()
                        if query.company_name.strip().lower() not in comp:
                            continue
                    if query.employment_type and parsed.get("employment_type"):
                        if parsed["employment_type"] != query.employment_type:
                            continue
                    if query.work_mode and parsed.get("work_mode") not in (None, "unknown"):
                        if parsed["work_mode"] != query.work_mode:
                            continue
                    collected.append(parsed)
                    if len(collected) >= limit:
                        break

                if len(collected) >= limit or len(raw_jobs) < per_page:
                    break

            return SourceFetchResult(
                source=self.name,
                status="ok",
                postings=collected,
                api_total_reported=api_total,
                warnings=warnings,
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
        finally:
            if owns_client:
                http_client.close()
