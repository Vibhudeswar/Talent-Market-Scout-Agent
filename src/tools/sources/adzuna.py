"""Adzuna Jobs API adapter wrapping existing fetch_adzuna_jobs logic."""

from __future__ import annotations

import time
from typing import Any

import httpx

from src.config import get_settings
from src.tools.sources.base import (
    JobSearchQuery,
    JobSource,
    SourceFetchResult,
    infer_experience_level,
    infer_work_mode,
    normalize_employment_type,
)
from src.utils.skills import extract_skills_from_text


class AdzunaSource(JobSource):
    """Adzuna Jobs API implementation of JobSource."""

    name = "adzuna"
    requires_auth = True

    def is_configured(self) -> bool:
        s = get_settings()
        return bool(s.adzuna_app_id and s.adzuna_app_key)

    def is_enabled(self) -> bool:
        return self.is_configured()

    def fetch(
        self,
        query: JobSearchQuery,
        client: httpx.Client | None = None,
    ) -> SourceFetchResult:
        started = time.perf_counter()
        from src.tools.jobs_api import fetch_adzuna_jobs

        title_query = query.job_title
        if query.company_name and query.company_name.strip() and query.company_name.lower() not in title_query.lower():
            title_query = f"{title_query} {query.company_name.strip()}".strip()

        res = fetch_adzuna_jobs(
            job_title=title_query,
            location=query.location,
            country_code=query.country_code,
            max_days_old=query.max_days_old,
            results_limit=query.results_limit,
            employment_type=query.employment_type,
            client=client,
        )
        latency_ms = int((time.perf_counter() - started) * 1000)

        if res.get("status") != "ok":
            return SourceFetchResult(
                source=self.name,
                status="error",
                error_type=res.get("error_type"),
                message=res.get("message") or "Adzuna API request failed.",
                latency_ms=latency_ms,
            )

        enriched: list[dict[str, Any]] = []
        for p in res.get("postings") or []:
            if query.company_name and query.company_name.strip():
                comp = (p.get("company") or "").lower()
                if query.company_name.strip().lower() not in comp:
                    continue
            p_copy = dict(p)
            work_mode = infer_work_mode(
                p_copy.get("title"), p_copy.get("location"), p_copy.get("description")
            )
            if query.work_mode and work_mode != "unknown" and work_mode != query.work_mode:
                continue
            p_copy["work_mode"] = work_mode
            p_copy["experience_level"] = infer_experience_level(
                p_copy.get("title"), p_copy.get("description")
            )
            p_copy["employment_type"] = normalize_employment_type(
                p_copy.get("employment_type"), p_copy.get("description") or ""
            ) or p_copy.get("employment_type")
            p_copy["skills"] = sorted(
                extract_skills_from_text(f"{p_copy.get('title') or ''} {p_copy.get('description') or ''}")
            )
            p_copy["sources"] = ["adzuna"]
            if p_copy.get("job_url"):
                p_copy["source_urls"] = {"adzuna": p_copy["job_url"]}
            enriched.append(p_copy)

        return SourceFetchResult(
            source=self.name,
            status="ok",
            postings=enriched,
            api_total_reported=res.get("api_total_reported"),
            warnings=list(res.get("warnings") or []),
            latency_ms=latency_ms,
        )
