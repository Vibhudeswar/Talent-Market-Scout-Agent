"""Real Jobs API integration (Adzuna) exposed as a LangChain @tool."""

from __future__ import annotations

import html
import logging
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import httpx
from langchain_core.tools import tool

from src.config import get_settings, redact_secrets
from src.schemas import JobPosting
from src.tools.sources.adzuna import AdzunaSource
from src.tools.sources.arbeitnow import ArbeitnowSource
from src.tools.sources.base import JobSearchQuery, JobSource, SourceFetchResult
from src.tools.sources.jooble import JoobleSource
from src.tools.sources.remotive import RemotiveSource
from src.tools.sources.theirstack import TheirStackSource

logger = logging.getLogger(__name__)

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"

REMOTIVE_API_URL = "https://remotive.com/api/remote-jobs"

_COUNTRY_CURRENCY_MAP: dict[str, str] = {
    "us": "USD",
    "gb": "GBP",
    "in": "INR",
    "ca": "CAD",
    "au": "AUD",
    "sg": "SGD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "nz": "NZD",
    "za": "ZAR",
    "br": "BRL",
}

_LOCATION_COUNTRY_HINTS: dict[str, str] = {
    # India
    "india": "in",
    "bangalore": "in",
    "bengaluru": "in",
    "mumbai": "in",
    "delhi": "in",
    "new delhi": "in",
    "hyderabad": "in",
    "pune": "in",
    "chennai": "in",
    "kolkata": "in",
    "gurgaon": "in",
    "gurugram": "in",
    "noida": "in",
    # United Kingdom
    "uk": "gb",
    "united kingdom": "gb",
    "london": "gb",
    "manchester": "gb",
    "birmingham": "gb",
    "edinburgh": "gb",
    "bristol": "gb",
    "leeds": "gb",
    # United States
    "us": "us",
    "usa": "us",
    "united states": "us",
    "texas": "us",
    "austin": "us",
    "dallas": "us",
    "houston": "us",
    "san antonio": "us",
    "new york": "us",
    "nyc": "us",
    "california": "us",
    "san francisco": "us",
    "los angeles": "us",
    "seattle": "us",
    "chicago": "us",
    "boston": "us",
    "atlanta": "us",
    "denver": "us",
    "remote, us": "us",
    # Canada
    "canada": "ca",
    "toronto": "ca",
    "vancouver": "ca",
    "montreal": "ca",
    "ottawa": "ca",
    # Australia
    "australia": "au",
    "sydney": "au",
    "melbourne": "au",
    "brisbane": "au",
    # Singapore
    "singapore": "sg",
    # Europe
    "germany": "de",
    "berlin": "de",
    "munich": "de",
    "france": "fr",
    "paris": "fr",
    "netherlands": "nl",
    "amsterdam": "nl",
}


def infer_country_code(location: str | None, fallback: str | None = None) -> str:
    """Infer a two-letter Adzuna country code from location text."""
    settings = get_settings()
    default_cc = (fallback or settings.adzuna_default_country or "us").lower()
    if not location:
        return default_cc

    loc_lower = location.strip().lower()
    # Check exact or substring matches for well-known cities/regions/countries.
    for keyword, code in _LOCATION_COUNTRY_HINTS.items():
        if re.search(rf"(?<![a-z]){re.escape(keyword)}(?![a-z])", loc_lower):
            return code
    return default_cc


def _clean_html(text: str | None) -> str:
    if not text:
        return ""
    unescaped = html.unescape(str(text))
    without_tags = re.sub(r"<[^>]+>", " ", unescaped)
    return re.sub(r"\s+", " ", without_tags).strip()


def _infer_salary_period(
    salary_min: float | None,
    salary_max: float | None,
    description: str,
    currency: str,
) -> str:
    """Conservatively determine salary period without blindly assuming."""
    desc_lower = description.lower()
    if re.search(r"(?:per\s+hour|/hr|/hour|hourly)", desc_lower):
        return "hourly"
    if re.search(r"(?:per\s+month|/month|/mo\b|monthly)", desc_lower):
        return "monthly"

    # Adzuna API normalizes disclosed salaries to annual figures, except when
    # occasional hourly values slip through as small numbers (< 300 in USD/GBP/EUR/CAD/AUD).
    sample = salary_max or salary_min
    if sample is None:
        return "unknown"
    if currency in {"USD", "GBP", "EUR", "CAD", "AUD", "SGD"} and sample < 300:
        return "hourly"
    if currency in {"USD", "GBP", "EUR", "CAD", "AUD", "SGD"} and sample < 15000:
        # Ambiguous range (could be monthly or part-time); do not silently assume annual.
        return "unknown"
    if currency == "INR" and sample < 50000:
        return "unknown"
    return "annual"


def parse_adzuna_posting(raw: Any, country_code: str) -> dict[str, Any] | None:
    """Convert a raw Adzuna result dict into a normalized JobPosting dict.

    Returns None if the record is malformed or lacks a job title.
    """
    if not isinstance(raw, dict):
        return None

    title = _clean_html(raw.get("title"))
    if not title:
        return None

    company_obj = raw.get("company")
    company_name: str | None = None
    if isinstance(company_obj, dict):
        raw_comp = company_obj.get("display_name")
        if isinstance(raw_comp, str) and raw_comp.strip():
            company_name = raw_comp.strip()

    loc_obj = raw.get("location")
    location_name: str | None = None
    if isinstance(loc_obj, dict):
        raw_loc = loc_obj.get("display_name")
        if isinstance(raw_loc, str) and raw_loc.strip():
            location_name = raw_loc.strip()

    description = _clean_html(raw.get("description"))
    currency = _COUNTRY_CURRENCY_MAP.get(country_code.lower(), "USD")

    # Treat Adzuna ML-predicted salaries as undisclosed (never present estimates as facts).
    is_predicted = str(raw.get("salary_is_predicted") or "0").strip() == "1"
    s_min: float | None = None
    s_max: float | None = None
    salary_currency: str | None = None
    salary_period: str | None = None

    if not is_predicted:
        raw_min = raw.get("salary_min")
        raw_max = raw.get("salary_max")
        try:
            if raw_min is not None and float(raw_min) > 0:
                s_min = float(raw_min)
        except (TypeError, ValueError):
            s_min = None
        try:
            if raw_max is not None and float(raw_max) > 0:
                s_max = float(raw_max)
        except (TypeError, ValueError):
            s_max = None

        if s_min is not None or s_max is not None:
            salary_currency = currency
            salary_period = _infer_salary_period(s_min, s_max, description, currency)

    emp_type = raw.get("contract_time") or raw.get("contract_type")
    if isinstance(emp_type, str):
        emp_type = emp_type.strip().lower() or None
    else:
        emp_type = None

    cat_obj = raw.get("category")
    category_label: str | None = None
    if isinstance(cat_obj, dict):
        raw_cat = cat_obj.get("label")
        if isinstance(raw_cat, str) and raw_cat.strip():
            category_label = raw_cat.strip()

    job_url = raw.get("redirect_url")
    if not isinstance(job_url, str) or not job_url.strip():
        job_url = None
    else:
        job_url = job_url.strip()

    posting_id = raw.get("id")
    posting_id_str = str(posting_id).strip() if posting_id is not None else None

    date_posted = raw.get("created")
    date_posted_str = str(date_posted).strip() if date_posted else None

    posting = JobPosting(
        posting_id=posting_id_str,
        title=title,
        company=company_name,
        location=location_name,
        description=description,
        salary_min=s_min,
        salary_max=s_max,
        salary_currency=salary_currency,
        salary_period=salary_period,  # type: ignore[arg-type]
        date_posted=date_posted_str,
        employment_type=emp_type,
        category=category_label,
        job_url=job_url,
        source="adzuna",
    )
    return posting.model_dump()


def fetch_adzuna_jobs(
    job_title: str,
    location: str = "",
    country_code: str = "",
    max_days_old: int = 30,
    results_limit: int = 50,
    employment_type: str = "",
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Call the Adzuna Jobs Search API with pagination and resilient error handling."""
    settings = get_settings()
    if not settings.adzuna_app_id or not settings.adzuna_app_key:
        return {
            "status": "error",
            "error_type": "missing_credentials",
            "message": (
                "ADZUNA_APP_ID and ADZUNA_APP_KEY are not configured. "
                "Add them to .env to fetch real job postings."
            ),
            "api_total_reported": None,
            "postings": [],
        }

    resolved_country = (country_code or infer_country_code(location)).lower()
    clean_title = (job_title or "").strip()
    if not clean_title:
        return {
            "status": "error",
            "error_type": "invalid_input",
            "message": "job_title must not be empty.",
            "api_total_reported": None,
            "postings": [],
        }

    limit = max(1, min(int(results_limit or 50), 250))
    per_page = min(50, limit)
    max_pages = min(5, math.ceil(limit / per_page))

    base_params: dict[str, Any] = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "what": clean_title,
        "results_per_page": per_page,
        "content-type": "application/json",
    }
    if location and location.strip():
        loc_clean = location.strip()
        if loc_clean.lower() in {"remote", "remote us", "remote, us", "remote india", "remote, india"}:
            if "remote" not in clean_title.lower():
                base_params["what"] = f"{clean_title} remote"
        else:
            base_params["where"] = loc_clean
    if max_days_old and int(max_days_old) > 0:
        base_params["max_days_old"] = min(int(max_days_old), 90)

    emp_lower = (employment_type or "").strip().lower()
    if emp_lower == "full_time":
        base_params["full_time"] = 1
    elif emp_lower == "part_time":
        base_params["part_time"] = 1
    elif emp_lower == "contract":
        base_params["contract"] = 1

    collected: list[dict[str, Any]] = []
    api_total_reported: int | None = None
    warnings: list[str] = []

    owns_client = client is None
    http_client = client or httpx.Client(timeout=settings.jobs_api_timeout_seconds)

    try:
        for page in range(1, max_pages + 1):
            url = f"{ADZUNA_BASE_URL}/{resolved_country}/search/{page}"
            response = _get_with_rate_limit_retry(http_client, url, base_params)

            if isinstance(response, dict) and response.get("status") == "error":
                # If we already gathered partial pages, return partial results with warning.
                if collected:
                    warnings.append(response["message"])
                    break
                return response

            try:
                payload = response.json()
            except ValueError as exc:
                msg = f"Malformed JSON response from Adzuna API on page {page}: {exc}"
                if collected:
                    warnings.append(msg)
                    break
                return {
                    "status": "error",
                    "error_type": "malformed_response",
                    "message": msg,
                    "api_total_reported": api_total_reported,
                    "postings": [],
                }

            if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
                msg = f"Unexpected Adzuna response structure on page {page}."
                if collected:
                    warnings.append(msg)
                    break
                return {
                    "status": "error",
                    "error_type": "malformed_response",
                    "message": msg,
                    "api_total_reported": api_total_reported,
                    "postings": [],
                }

            if api_total_reported is None and isinstance(payload.get("count"), int):
                api_total_reported = payload["count"]

            raw_results = payload["results"]
            if not raw_results:
                break

            for item in raw_results:
                parsed = parse_adzuna_posting(item, resolved_country)
                if parsed is not None:
                    collected.append(parsed)
                    if len(collected) >= limit:
                        break

            if len(collected) >= limit or len(raw_results) < per_page:
                break

        return {
            "status": "ok",
            "country_code": resolved_country,
            "query": clean_title,
            "location": location,
            "api_total_reported": api_total_reported,
            "retrieved_count": len(collected),
            "postings": collected,
            "warnings": warnings,
        }
    finally:
        if owns_client:
            http_client.close()


def _get_with_rate_limit_retry(
    http_client: httpx.Client,
    url: str,
    params: dict[str, Any],
    max_attempts: int = 2,
) -> Any:
    """Execute HTTP GET with controlled handling for 429 rate limits, auth errors, and timeouts."""
    for attempt in range(1, max_attempts + 1):
        try:
            resp = http_client.get(url, params=params)
        except httpx.TimeoutException:
            if attempt < max_attempts:
                continue
            return {
                "status": "error",
                "error_type": "timeout",
                "message": "Adzuna Jobs API request timed out.",
                "api_total_reported": None,
                "postings": [],
            }
        except httpx.RequestError as exc:
            return {
                "status": "error",
                "error_type": "network_error",
                "message": f"Network error calling Adzuna Jobs API: {exc}",
                "api_total_reported": None,
                "postings": [],
            }

        if resp.status_code in (401, 403):
            return {
                "status": "error",
                "error_type": "invalid_credentials",
                "message": f"Adzuna API rejected credentials (HTTP {resp.status_code}).",
                "api_total_reported": None,
                "postings": [],
            }

        if resp.status_code == 429:
            if attempt < max_attempts:
                retry_after = resp.headers.get("Retry-After", "1")
                try:
                    delay = min(float(retry_after), 3.0)
                except ValueError:
                    delay = 1.0
                time.sleep(delay)
                continue
            return {
                "status": "error",
                "error_type": "rate_limit",
                "message": "Adzuna API rate limit exceeded (HTTP 429).",
                "api_total_reported": None,
                "postings": [],
            }

        if resp.status_code >= 400:
            return {
                "status": "error",
                "error_type": "http_error",
                "message": f"Adzuna API returned HTTP {resp.status_code}.",
                "api_total_reported": None,
                "postings": [],
            }

        return resp

    return {
        "status": "error",
        "error_type": "unknown",
        "message": "Failed to fetch from Adzuna API after retries.",
        "api_total_reported": None,
        "postings": [],
    }


def _parse_remotive_salary(salary_text: str | None) -> tuple[float | None, float | None, str | None, str | None]:
    """Parse explicit Remotive salary strings only when currency and period are clear."""
    if not salary_text or not isinstance(salary_text, str):
        return None, None, None, None

    text = salary_text.strip()
    lower = text.lower()
    currency: str | None = None
    if "$" in text or "usd" in lower:
        currency = "USD"
    elif "€" in text or "eur" in lower:
        currency = "EUR"
    elif "£" in text or "gbp" in lower:
        currency = "GBP"
    elif "₹" in text or "inr" in lower:
        currency = "INR"

    period: str | None = None
    if any(tok in lower for tok in ("/hr", "/hour", "per hour", "hourly")):
        period = "hourly"
    elif any(tok in lower for tok in ("/mo", "/month", "per month", "monthly")):
        period = "monthly"
    elif any(tok in lower for tok in ("/yr", "/year", "per year", "annual", "annually", "p.a")):
        period = "annual"

    nums = re.findall(r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*(k)?", lower)
    parsed_nums: list[float] = []
    for raw_num, k_suffix in nums:
        val = float(raw_num.replace(",", ""))
        if k_suffix:
            val *= 1000.0
        if val > 0:
            parsed_nums.append(val)

    if not parsed_nums or not currency or not period:
        return None, None, None, None

    s_min = parsed_nums[0]
    s_max = parsed_nums[1] if len(parsed_nums) > 1 else parsed_nums[0]
    if s_min > s_max:
        s_min, s_max = s_max, s_min
    return s_min, s_max, currency, period


def _location_matches_remotive(candidate_loc: str, requested_loc: str) -> bool:
    """Check whether a Remotive candidate_required_location explicitly matches the target location."""
    if not requested_loc or not requested_loc.strip():
        return True
    req = requested_loc.strip().lower()
    cand = (candidate_loc or "").strip().lower()
    if not cand:
        # Never assume an empty remote location is available in the searched country.
        return False
    if any(w in cand for w in ("worldwide", "anywhere", "global")):
        return True
    if req in cand or cand in req:
        return True
    cc = infer_country_code(req, fallback="")
    country_aliases = {
        "us": ("usa", "united states", "u.s.", "us only", "north america"),
        "in": ("india",),
        "gb": ("uk", "united kingdom"),
        "ca": ("canada",),
        "de": ("germany",),
    }
    return any(
        re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", cand)
        for alias in country_aliases.get(cc, ())
    )


def fetch_remotive_jobs(
    job_title: str,
    location: str = "",
    results_limit: int = 50,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Fallback public Jobs API (Remotive) used only when Adzuna is unconfigured/unavailable."""
    settings = get_settings()
    clean_title = (job_title or "").strip()
    if not clean_title:
        return {
            "status": "error",
            "error_type": "invalid_input",
            "message": "job_title must not be empty.",
            "api_total_reported": None,
            "postings": [],
        }

    owns_client = client is None
    http_client = client or httpx.Client(timeout=settings.jobs_api_timeout_seconds)
    try:
        resp = _get_with_rate_limit_retry(
            http_client,
            REMOTIVE_API_URL,
            {"search": clean_title, "limit": min(max(int(results_limit or 50), 1), 100)},
        )
        if isinstance(resp, dict) and resp.get("status") == "error":
            return resp
        try:
            payload = resp.json()
        except ValueError as exc:
            return {
                "status": "error",
                "error_type": "malformed_response",
                "message": f"Malformed JSON from Remotive fallback API: {exc}",
                "api_total_reported": None,
                "postings": [],
            }

        raw_jobs = payload.get("jobs")
        if not isinstance(payload, dict) or not isinstance(raw_jobs, list):
            return {
                "status": "error",
                "error_type": "malformed_response",
                "message": "Unexpected Remotive response structure.",
                "api_total_reported": None,
                "postings": [],
            }

        postings: list[dict[str, Any]] = []
        for item in raw_jobs:
            if not isinstance(item, dict):
                continue
            title = _clean_html(item.get("title"))
            if not title:
                continue
            cand_loc = (item.get("candidate_required_location") or "").strip()
            if not _location_matches_remotive(cand_loc, location):
                continue
            s_min, s_max, s_cur, s_per = _parse_remotive_salary(item.get("salary"))
            posting = JobPosting(
                posting_id=str(item["id"]) if item.get("id") is not None else None,
                title=title,
                company=(item.get("company_name") or "").strip() or None,
                location=cand_loc or "Remote",
                description=_clean_html(item.get("description")),
                salary_min=s_min,
                salary_max=s_max,
                salary_currency=s_cur,
                salary_period=s_per,  # type: ignore[arg-type]
                date_posted=(item.get("publication_date") or "").strip() or None,
                employment_type=(item.get("job_type") or "").strip().lower() or None,
                category=(item.get("category") or "").strip() or None,
                job_url=(item.get("url") or "").strip() or None,
                source="remotive",
            )
            postings.append(posting.model_dump())

        return {
            "status": "ok",
            "provider_used": "remotive",
            "query": clean_title,
            "location": location,
            "api_total_reported": payload.get("total-job-count") or payload.get("job-count"),
            "retrieved_count": len(postings),
            "postings": postings,
            "warnings": [
                "Used Remotive public remote-jobs API as fallback because Adzuna credentials were unavailable. "
                "Remotive covers remote positions only (24h delayed); links attributed to Remotive."
            ],
        }
    finally:
        if owns_client:
            http_client.close()


def get_registered_sources() -> list[JobSource]:
    """Return all supported job-source adapters in priority order."""
    return [
        AdzunaSource(),
        JoobleSource(),
        TheirStackSource(),
        ArbeitnowSource(),
        RemotiveSource(),
    ]


def fetch_jobs_multi_source(
    query: JobSearchQuery,
    *,
    selected_sources: list[str] | None = None,
    source_instances: list[JobSource] | None = None,
) -> dict[str, Any]:
    """Fetch postings in parallel across all enabled JobSource adapters with fault isolation."""
    all_sources = source_instances if source_instances is not None else get_registered_sources()
    wanted = {s.strip().lower() for s in selected_sources if s and s.strip()} if selected_sources else None

    active_sources: list[JobSource] = []
    source_statuses: list[dict[str, Any]] = []

    for src in all_sources:
        if wanted is not None:
            if src.name not in wanted:
                continue
            if not src.is_configured():
                source_statuses.append(
                    SourceFetchResult(
                        source=src.name,
                        status="skipped",
                        error_type="missing_credentials",
                        message=f"{src.name.title()} skipped: API credentials not configured.",
                        configured=False,
                        enabled=False,
                    ).to_summary_dict()
                )
                continue
            active_sources.append(src)
        else:
            if src.is_enabled():
                active_sources.append(src)
            else:
                configured = src.is_configured()
                reason = "disabled in settings" if configured else "API credentials not configured"
                source_statuses.append(
                    SourceFetchResult(
                        source=src.name,
                        status="skipped",
                        error_type=None if configured else "missing_credentials",
                        message=f"{src.name.title()} skipped ({reason}).",
                        configured=configured,
                        enabled=False,
                    ).to_summary_dict()
                )

    if not active_sources:
        return {
            "status": "error",
            "error_type": "no_sources_enabled",
            "message": "No job sources are enabled or configured.",
            "api_total_reported": None,
            "retrieved_count": 0,
            "postings": [],
            "source_statuses": source_statuses,
            "warnings": [],
        }

    results_by_source: dict[str, SourceFetchResult] = {}
    with ThreadPoolExecutor(max_workers=min(len(active_sources), 5)) as pool:
        future_map = {pool.submit(src.fetch, query): src for src in active_sources}
        for future in as_completed(future_map):
            src = future_map[future]
            try:
                res = future.result()
            except Exception as exc:
                logger.warning("Job source %s raised unexpected exception: %s", src.name, redact_secrets(str(exc)))
                res = SourceFetchResult(
                    source=src.name,
                    status="error",
                    error_type="unexpected_error",
                    message=f"{src.name.title()} failed unexpectedly: {redact_secrets(str(exc))}",
                )
            results_by_source[src.name] = res

    combined_postings: list[dict[str, Any]] = []
    warnings: list[str] = []
    errors: list[str] = []
    totals: list[int] = []
    succeeded_sources: list[str] = []

    for src in active_sources:
        res = results_by_source[src.name]
        res.configured = src.is_configured()
        res.enabled = True
        source_statuses.append(res.to_summary_dict())
        if res.status == "ok":
            succeeded_sources.append(src.name)
            combined_postings.extend(res.postings)
            if isinstance(res.api_total_reported, int):
                totals.append(res.api_total_reported)
            for w in res.warnings:
                warnings.append(f"[{src.name}] {w}")
        else:
            err_msg = f"[{src.name}] {res.message}"
            errors.append(err_msg)
            warnings.append(err_msg)

    if not succeeded_sources:
        return {
            "status": "error",
            "error_type": "all_sources_failed",
            "message": "; ".join(errors) or "All enabled job sources failed.",
            "api_total_reported": None,
            "retrieved_count": 0,
            "postings": [],
            "source_statuses": source_statuses,
            "warnings": warnings,
        }

    return {
        "status": "ok",
        "provider_used": ", ".join(succeeded_sources),
        "providers_used": succeeded_sources,
        "query": query.job_title,
        "location": query.location,
        "api_total_reported": sum(totals) if totals else None,
        "retrieved_count": len(combined_postings),
        "postings": combined_postings,
        "source_statuses": source_statuses,
        "warnings": warnings,
    }


@tool
def search_jobs(
    job_title: str,
    location: str = "",
    country_code: str = "",
    max_days_old: int = 30,
    results_limit: int = 50,
    employment_type: str = "",
    work_mode: str = "",
    company_name: str = "",
    salary_min: float | None = None,
    required_skills: list[str] | None = None,
    sources: list[str] | None = None,
) -> dict[str, Any]:
    """Search real job postings in parallel across configured job APIs (Adzuna, Jooble, TheirStack, Arbeitnow, Remotive).

    Args:
        job_title: Target job title or keywords (e.g. 'Data Analyst').
        location: City, state, or region (e.g. 'Bangalore' or 'Austin, Texas').
        country_code: Optional two-letter country code ('us', 'in', 'gb', etc.).
        max_days_old: Maximum age of postings in days (default 30, up to 90).
        results_limit: Target number of postings per source (1 to 250).
        employment_type: Optional filter ('full_time', 'part_time', 'contract', 'internship').
        work_mode: Optional filter ('remote', 'hybrid', 'onsite').
        company_name: Optional employer name filter.
        salary_min: Optional minimum salary threshold.
        required_skills: Optional list of required skills to emphasize in search.
        sources: Optional explicit list of source names to query (e.g., ['adzuna', 'jooble']).

    Returns:
        Structured dictionary with status, providers_used, source_statuses, api_total_reported, retrieved_count, and postings.
    """
    resolved_country = (country_code or infer_country_code(location)).lower()
    query = JobSearchQuery(
        job_title=job_title,
        location=location,
        country_code=resolved_country,
        max_days_old=max_days_old,
        results_limit=results_limit,
        employment_type=employment_type,
        work_mode=work_mode,
        salary_min=salary_min,
        required_skills=required_skills or [],
        company_name=company_name,
    )
    return fetch_jobs_multi_source(query, selected_sources=sources)
