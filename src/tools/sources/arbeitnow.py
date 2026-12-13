"""Arbeitnow free public Job Board API adapter (no API key required)."""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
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

ARBEITNOW_API_URL = "https://www.arbeitnow.com/api/job-board-api"


def _format_created_at(raw_ts: Any) -> str | None:
    if raw_ts is None:
        return None
    if isinstance(raw_ts, (int, float)):
        try:
            return datetime.fromtimestamp(float(raw_ts), tz=timezone.utc).isoformat()
        except (OSError, ValueError):
            return None
    if isinstance(raw_ts, str) and raw_ts.strip():
        return raw_ts.strip()
    return None


def _matches_arbeitnow_filters(
    title: str,
    description: str,
    location: str,
    company: str,
    remote: bool,
    query: JobSearchQuery,
) -> bool:
    """Filter Arbeitnow feed entries against target job title and optional location/company."""
    title_tokens = [t for t in re.split(r"[\s,/]+", query.job_title.lower()) if len(t) >= 2]
    haystack = f"{title} {description}".lower()
    title_l = title.lower()
    # Require either full phrase in title/desc or majority of query tokens in title
    if query.job_title.lower() not in haystack:
        matched_in_title = sum(1 for tok in title_tokens if tok in title_l)
        if not title_tokens or matched_in_title < max(1, (len(title_tokens) + 1) // 2):
            return False

    if query.company_name and query.company_name.strip():
        if query.company_name.strip().lower() not in (company or "").lower():
            return False

    req_loc = (query.location or "").strip().lower()
    if req_loc:
        if req_loc in {"remote", "anywhere", "global", "worldwide"}:
            if not remote:
                return False
        else:
            loc_l = (location or "").lower()
            city_tok = req_loc.split(",")[0].strip()
            # Match explicit city/country or worldwide remote when user allows remote
            if city_tok not in loc_l and req_loc not in loc_l:
                if not (query.work_mode == "remote" and remote):
                    return False

    return True


def parse_arbeitnow_posting(raw: Any) -> dict[str, Any] | None:
    """Normalize an Arbeitnow job entry into the standard JobPosting dict."""
    if not isinstance(raw, dict):
        return None

    title = clean_html_text(raw.get("title"))
    if not title:
        return None

    description = clean_html_text(raw.get("description"))
    company = (raw.get("company_name") or "").strip() or None
    location = (raw.get("location") or "").strip() or ("Remote" if raw.get("remote") else None)
    remote_flag = raw.get("remote") if isinstance(raw.get("remote"), bool) else None

    job_types = raw.get("job_types")
    raw_emp = ", ".join(str(x) for x in job_types) if isinstance(job_types, list) else str(job_types or "")
    emp_type = normalize_employment_type(raw_emp, description)
    work_mode = infer_work_mode(title, location, description, remote_flag=remote_flag)
    exp_level = infer_experience_level(title, description)

    tags = [str(t).strip() for t in (raw.get("tags") or []) if str(t).strip()]
    extracted = extract_skills_from_text(f"{title} {description} {' '.join(tags)}")
    skills = sorted(extracted.union(set(tags[:6])))

    job_url = (raw.get("url") or "").strip() or None
    posting_id = (raw.get("slug") or "").strip() or None
    date_posted = _format_created_at(raw.get("created_at"))

    posting = JobPosting(
        posting_id=posting_id,
        title=title,
        company=company,
        location=location,
        description=description,
        date_posted=date_posted,
        employment_type=emp_type,
        work_mode=work_mode,
        experience_level=exp_level,
        category=", ".join(tags[:2]) if tags else None,
        skills=skills,
        job_url=job_url,
        source="arbeitnow",
        sources=["arbeitnow"],
        source_urls={"arbeitnow": job_url} if job_url else {},
    )
    return posting.model_dump()


class ArbeitnowSource(JobSource):
    """Arbeitnow public job-board API implementation of JobSource."""

    name = "arbeitnow"
    requires_auth = False

    def is_configured(self) -> bool:
        return True

    def is_enabled(self) -> bool:
        return get_settings().enable_arbeitnow

    def fetch(
        self,
        query: JobSearchQuery,
        client: httpx.Client | None = None,
    ) -> SourceFetchResult:
        started = time.perf_counter()
        settings = get_settings()
        clean_title = (query.job_title or "").strip()
        if not clean_title:
            return SourceFetchResult(
                source=self.name,
                status="error",
                error_type="invalid_input",
                message="job_title must not be empty.",
            )

        limit = max(1, min(int(query.results_limit or 50), 100))
        owns_client = client is None
        http_client = client or httpx.Client(timeout=settings.jobs_api_timeout_seconds)

        collected: list[dict[str, Any]] = []
        warnings: list[str] = []

        try:
            # Fetch up to 2 pages to avoid unnecessary API load
            for page in (1, 2):
                resp = http_request_with_retry(
                    http_client,
                    "GET",
                    ARBEITNOW_API_URL,
                    source_name=self.name,
                    params={"page": page},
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
                    msg = f"Malformed JSON from Arbeitnow API: {exc}"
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

                raw_items = payload.get("data") if isinstance(payload, dict) else None
                if not isinstance(raw_items, list):
                    msg = "Unexpected Arbeitnow response structure (missing 'data' list)."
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

                if not raw_items:
                    break

                for item in raw_items:
                    parsed = parse_arbeitnow_posting(item)
                    if parsed is None:
                        continue
                    if not _matches_arbeitnow_filters(
                        parsed["title"],
                        parsed["description"],
                        parsed.get("location") or "",
                        parsed.get("company") or "",
                        bool(item.get("remote")),
                        query,
                    ):
                        continue
                    if query.work_mode and parsed.get("work_mode") not in (None, "unknown"):
                        if parsed["work_mode"] != query.work_mode:
                            continue
                    if query.employment_type and parsed.get("employment_type"):
                        if parsed["employment_type"] != query.employment_type:
                            continue
                    collected.append(parsed)
                    if len(collected) >= limit:
                        break

                if len(collected) >= limit:
                    break

            return SourceFetchResult(
                source=self.name,
                status="ok",
                postings=collected,
                api_total_reported=None,
                warnings=[
                    "Arbeitnow covers predominantly European/remote ATS postings without salary fields.",
                    *warnings,
                ],
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
        finally:
            if owns_client:
                http_client.close()
