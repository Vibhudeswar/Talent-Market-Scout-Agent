"""Remotive free public remote-jobs API adapter."""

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
    normalize_employment_type,
)
from src.utils.skills import extract_skills_from_text


class RemotiveSource(JobSource):
    """Remotive public API implementation of JobSource (remote roles only)."""

    name = "remotive"
    requires_auth = False

    def is_configured(self) -> bool:
        return True

    def is_enabled(self) -> bool:
        return get_settings().enable_remotive

    def fetch(
        self,
        query: JobSearchQuery,
        client: httpx.Client | None = None,
    ) -> SourceFetchResult:
        started = time.perf_counter()
        if query.work_mode == "onsite":
            return SourceFetchResult(
                source=self.name,
                status="ok",
                postings=[],
                warnings=["Remotive skipped for 'onsite' filter (Remotive lists remote positions only)."],
                latency_ms=0,
            )

        from src.tools.jobs_api import fetch_remotive_jobs

        res = fetch_remotive_jobs(
            job_title=query.job_title,
            location=query.location,
            results_limit=query.results_limit,
            client=client,
        )
        latency_ms = int((time.perf_counter() - started) * 1000)

        if res.get("status") != "ok":
            return SourceFetchResult(
                source=self.name,
                status="error",
                error_type=res.get("error_type"),
                message=res.get("message") or "Remotive API request failed.",
                latency_ms=latency_ms,
            )

        enriched: list[dict[str, Any]] = []
        for p in res.get("postings") or []:
            if query.company_name and query.company_name.strip():
                comp = (p.get("company") or "").lower()
                if query.company_name.strip().lower() not in comp:
                    continue
            norm_emp = normalize_employment_type(p.get("employment_type"), p.get("description") or "")
            if query.employment_type and norm_emp and norm_emp != query.employment_type:
                continue
            p_copy = dict(p)
            p_copy["employment_type"] = norm_emp or p_copy.get("employment_type")
            p_copy["work_mode"] = "remote"
            p_copy["experience_level"] = infer_experience_level(
                p_copy.get("title"), p_copy.get("description")
            )
            p_copy["skills"] = sorted(
                extract_skills_from_text(f"{p_copy.get('title') or ''} {p_copy.get('description') or ''}")
            )
            p_copy["sources"] = ["remotive"]
            if p_copy.get("job_url"):
                p_copy["source_urls"] = {"remotive": p_copy["job_url"]}
            enriched.append(p_copy)

        return SourceFetchResult(
            source=self.name,
            status="ok",
            postings=enriched,
            api_total_reported=res.get("api_total_reported"),
            warnings=["Remotive lists remote positions only (24h delayed)."],
            latency_ms=latency_ms,
        )
