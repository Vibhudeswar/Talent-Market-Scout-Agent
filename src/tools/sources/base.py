"""Common job-source interface, query/result models, and shared normalization helpers."""

from __future__ import annotations

import html
import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import httpx

from src.config import redact_secrets

logger = logging.getLogger(__name__)


_PLACEHOLDER_VALUES = {
    "",
    "none",
    "null",
    "n/a",
    "na",
    "any",
    "all",
    "unspecified",
    "not specified",
    "unknown",
}


def clean_optional_filter(value: Any) -> str:
    """Return empty string for None or LLM placeholder values like 'Any'/'Not specified'."""
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in _PLACEHOLDER_VALUES:
        return ""
    return text


def normalize_work_mode_filter(value: Any) -> str:
    """Normalize work_mode filter values ('on-site' -> 'onsite', placeholders -> '')."""
    cleaned = clean_optional_filter(value).lower().replace("-", "").replace(" ", "")
    if cleaned in {"remote", "hybrid", "onsite"}:
        return cleaned
    return ""


@dataclass
class JobSearchQuery:
    """Standardized multi-source search query passed to every JobSource adapter."""

    job_title: str
    location: str = ""
    country_code: str = ""
    max_days_old: int = 30
    results_limit: int = 50
    employment_type: str = ""
    work_mode: str = ""
    seniority: str = ""
    salary_min: float | None = None
    salary_max: float | None = None
    required_skills: list[str] = field(default_factory=list)
    company_name: str = ""

    def __post_init__(self) -> None:
        self.job_title = clean_optional_filter(self.job_title)
        self.location = clean_optional_filter(self.location)
        self.country_code = clean_optional_filter(self.country_code).lower()
        self.employment_type = normalize_employment_type(clean_optional_filter(self.employment_type)) or ""
        self.work_mode = normalize_work_mode_filter(self.work_mode)
        self.seniority = clean_optional_filter(self.seniority)
        self.company_name = clean_optional_filter(self.company_name)
        self.required_skills = [
            clean_optional_filter(s) for s in (self.required_skills or []) if clean_optional_filter(s)
        ]
        if self.salary_min is not None and self.salary_min <= 0:
            self.salary_min = None
        if self.salary_max is not None and self.salary_max <= 0:
            self.salary_max = None


@dataclass
class SourceFetchResult:
    """Normalized result returned independently by each JobSource adapter."""

    source: str
    status: str  # "ok" | "error" | "skipped"
    postings: list[dict[str, Any]] = field(default_factory=list)
    api_total_reported: int | None = None
    error_type: str | None = None
    message: str = ""
    warnings: list[str] = field(default_factory=list)
    latency_ms: int = 0
    configured: bool = True
    enabled: bool = True

    @property
    def detailed_status(self) -> str:
        """Distinguish jobs retrieved vs empty response vs auth/rate-limit/request failures."""
        if self.status == "skipped":
            if self.error_type == "missing_credentials":
                return "authentication_failed"
            return "skipped"
        if self.status == "error":
            if self.error_type in {"invalid_credentials", "missing_credentials"}:
                return "authentication_failed"
            if self.error_type == "rate_limit":
                return "rate_limited"
            return "request_failed"
        if len(self.postings) > 0:
            return "jobs_retrieved"
        return "no_matching_jobs"

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "configured": self.configured,
            "enabled": self.enabled,
            "status": self.status,
            "detailed_status": self.detailed_status,
            "retrieved_count": len(self.postings),
            "api_total_reported": self.api_total_reported,
            "error_type": self.error_type,
            "message": self.message,
            "warnings": self.warnings,
            "latency_ms": self.latency_ms,
        }


class JobSource(ABC):
    """Common interface implemented by all external job board API adapters."""

    name: str
    requires_auth: bool = True

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True if required credentials (if any) are present."""

    @abstractmethod
    def is_enabled(self) -> bool:
        """Return True if this source is configured and enabled in settings."""

    @abstractmethod
    def fetch(
        self,
        query: JobSearchQuery,
        client: httpx.Client | None = None,
    ) -> SourceFetchResult:
        """Fetch and normalize job postings from this source."""


def clean_html_text(text: str | None) -> str:
    """Strip HTML tags, unescape entities, and collapse whitespace."""
    if not text:
        return ""
    unescaped = html.unescape(str(text))
    without_tags = re.sub(r"<[^>]+>", " ", unescaped)
    return re.sub(r"\s+", " ", without_tags).strip()


def sanitize_job_url(url: str | None) -> str | None:
    """Validate that a posting URL uses http/https and has a host; never fabricate URLs."""
    if not url or not isinstance(url, str):
        return None
    cleaned = url.strip()
    if not cleaned:
        return None
    try:
        parsed = urlparse(cleaned)
        if parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc):
            return cleaned
    except Exception:
        return None
    return None


def check_url_availability(url: str | None, timeout: float = 4.0) -> dict[str, Any]:
    """Perform a lightweight availability check on a real posting URL without fabricating fallbacks."""
    valid = sanitize_job_url(url)
    if not valid:
        return {"url": url, "status": "invalid", "http_status": None, "note": "Missing or invalid URL"}
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.head(valid)
            if resp.status_code in {405, 501}:
                resp = client.get(valid)
        code = resp.status_code
        if 200 <= code < 400:
            return {"url": valid, "status": "reachable", "http_status": code, "note": f"Reachable (HTTP {code})"}
        if code in {401, 403, 429}:
            return {
                "url": valid,
                "status": "blocked",
                "http_status": code,
                "note": f"Bot-protected/restricted (HTTP {code}) — open directly in browser",
            }
        if code in {404, 410}:
            return {"url": valid, "status": "unavailable", "http_status": code, "note": f"Expired or removed (HTTP {code})"}
        return {"url": valid, "status": "unavailable", "http_status": code, "note": f"Returned HTTP {code}"}
    except httpx.TimeoutException:
        return {"url": valid, "status": "blocked", "http_status": None, "note": "Timed out during probe — try opening directly"}
    except httpx.RequestError:
        return {"url": valid, "status": "unavailable", "http_status": None, "note": "Connection failed"}


def normalize_employment_type(raw: str | None, text_hint: str = "") -> str | None:
    """Normalize diverse provider employment strings into standard categories."""
    combined = f"{raw or ''} {text_hint}".strip().lower()
    if not combined:
        return None
    if any(tok in combined for tok in ("intern", "internship", "co-op", "coop")):
        return "internship"
    if any(tok in combined for tok in ("contract", "contractor", "freelance", "temporary", "temp")):
        return "contract"
    if any(tok in combined for tok in ("part_time", "part-time", "part time")):
        return "part_time"
    if any(tok in combined for tok in ("full_time", "full-time", "full time", "permanent", "regular")):
        return "full_time"
    return None


def infer_work_mode(
    title: str | None,
    location: str | None,
    description: str | None,
    remote_flag: bool | None = None,
) -> str:
    """Infer 'remote', 'hybrid', 'onsite', or 'unknown' from posting fields."""
    if remote_flag is True:
        # Check if hybrid is explicitly mentioned alongside remote flag
        text = f"{title or ''} {location or ''} {description or ''}".lower()
        if re.search(r"\bhybrid\b", text):
            return "hybrid"
        return "remote"

    text = f"{title or ''} {location or ''} {description or ''}".lower()
    if re.search(r"\bhybrid\b|\b\d\s*days?\s*(?:in\s*office|onsite|on-site)\b", text):
        return "hybrid"
    if re.search(
        r"\b(?:fully\s+remote|100%\s+remote|work\s+from\s+home|wfh|telecommute|remote\s+(?:only|role|position|job|work|friendly))\b",
        text,
    ) or (location and re.search(r"\bremote\b", location.lower())):
        return "remote"
    if re.search(r"\b(?:on-?site|in-?office|in\s+person|work\s+from\s+office|wfo)\b", text):
        return "onsite"
    if remote_flag is False and location:
        return "onsite"
    return "unknown"


def infer_experience_level(
    title: str | None,
    description: str | None,
    raw_seniority: str | None = None,
) -> str:
    """Infer standardized experience tier from seniority metadata, title, or JD text."""
    if raw_seniority and raw_seniority.strip():
        rs = raw_seniority.strip().lower()
        if any(k in rs for k in ("intern", "entry", "junior", "associate", "graduate", "fresher")):
            return "Entry / Junior"
        if any(k in rs for k in ("lead", "staff", "principal", "architect", "director", "vp", "head", "c_level")):
            return "Lead / Principal"
        if any(k in rs for k in ("senior", "sr")):
            return "Senior"
        if "mid" in rs:
            return "Mid-level"

    title_l = (title or "").lower()
    desc_l = (description or "").lower()

    if re.search(r"\b(?:intern|internship|trainee|fresher|graduate|entry[\s-]level|junior|jr\.?)\b", title_l):
        return "Entry / Junior"
    if re.search(r"\b(?:principal|staff|lead|architect|head\s+of|director|vp|chief)\b", title_l):
        return "Lead / Principal"
    if re.search(r"\b(?:senior|sr\.?|iii|iv)\b", title_l):
        return "Senior"
    if re.search(r"\b(?:mid[\s-]?level|intermediate|\bii\b)\b", title_l):
        return "Mid-level"

    # Check years of experience mentions in description
    m = re.search(r"(\d+)\s*(?:\+|to|-|–)?\s*(\d+)?\s*\+?\s*years?(?:\s+of)?\s+(?:relevant\s+)?experience", desc_l)
    if m:
        years = int(m.group(1))
        if years <= 2:
            return "Entry / Junior"
        if years <= 5:
            return "Mid-level"
        if years <= 8:
            return "Senior"
        return "Lead / Principal"

    if re.search(r"\b(?:entry[\s-]level|0-1\s*years?|0-2\s*years?|fresher)\b", desc_l):
        return "Entry / Junior"
    return "Unspecified"


def parse_salary_text(
    salary_text: str | None,
    default_currency: str | None = None,
) -> tuple[float | None, float | None, str | None, str | None]:
    """Parse free-form salary strings conservatively (never inventing currency or period)."""
    if not salary_text or not isinstance(salary_text, str):
        return None, None, None, None

    text = salary_text.strip()
    if not text:
        return None, None, None, None
    lower = text.lower()

    currency: str | None = None
    if "₹" in text or "inr" in lower or "rs." in lower or "rs " in lower or "lpa" in lower:
        currency = "INR"
    elif "$" in text or "usd" in lower:
        currency = "USD"
    elif "€" in text or "eur" in lower:
        currency = "EUR"
    elif "£" in text or "gbp" in lower:
        currency = "GBP"
    elif "cad" in lower or "ca$" in text:
        currency = "CAD"
    elif "aud" in lower or "a$" in text:
        currency = "AUD"
    else:
        currency = default_currency.upper() if default_currency else None

    period: str | None = None
    if any(tok in lower for tok in ("/hr", "/hour", "per hour", "hourly", "an hour")):
        period = "hourly"
    elif any(tok in lower for tok in ("/mo", "/month", "per month", "monthly", "a month")):
        period = "monthly"
    elif any(tok in lower for tok in ("/yr", "/year", "per year", "annual", "annually", "p.a", "a year", "lpa")):
        period = "annual"

    # Handle Indian LPA notation (e.g., "8 - 12 LPA")
    if "lpa" in lower:
        lpa_nums = re.findall(r"(\d+(?:\.\d+)?)", lower)
        vals = [float(n) * 100000.0 for n in lpa_nums if float(n) > 0]
        if not vals:
            return None, None, None, None
        s_min = vals[0]
        s_max = vals[1] if len(vals) > 1 else vals[0]
        if s_min > s_max:
            s_min, s_max = s_max, s_min
        return s_min, s_max, "INR", "annual"

    nums = re.findall(r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*(k|lakh|lakhs)?", lower)
    parsed_nums: list[float] = []
    for raw_num, suffix in nums:
        val = float(raw_num.replace(",", ""))
        if suffix == "k":
            val *= 1000.0
        elif suffix in {"lakh", "lakhs"}:
            val *= 100000.0
        if val > 0:
            parsed_nums.append(val)

    if not parsed_nums or not currency or not period:
        return None, None, None, None

    s_min = parsed_nums[0]
    s_max = parsed_nums[1] if len(parsed_nums) > 1 else parsed_nums[0]
    if s_min > s_max:
        s_min, s_max = s_max, s_min
    return s_min, s_max, currency, period


def http_request_with_retry(
    http_client: httpx.Client,
    method: str,
    url: str,
    *,
    source_name: str,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    max_attempts: int = 2,
) -> httpx.Response | SourceFetchResult:
    """Execute HTTP GET/POST with rate-limit, timeout, auth, and secret-redacting error handling."""
    for attempt in range(1, max_attempts + 1):
        try:
            resp = http_client.request(
                method=method.upper(),
                url=url,
                params=params,
                json=json_body,
                headers=headers,
            )
        except httpx.TimeoutException:
            if attempt < max_attempts:
                continue
            return SourceFetchResult(
                source=source_name,
                status="error",
                error_type="timeout",
                message=f"{source_name.title()} API request timed out.",
            )
        except httpx.RequestError as exc:
            safe_err = redact_secrets(str(exc))
            return SourceFetchResult(
                source=source_name,
                status="error",
                error_type="network_error",
                message=f"Network error calling {source_name.title()} API: {safe_err}",
            )

        if resp.status_code in (401, 403):
            return SourceFetchResult(
                source=source_name,
                status="error",
                error_type="invalid_credentials",
                message=f"{source_name.title()} API rejected credentials (HTTP {resp.status_code}).",
            )

        if resp.status_code == 402:
            return SourceFetchResult(
                source=source_name,
                status="error",
                error_type="quota_exhausted",
                message=f"{source_name.title()} API credits exhausted or payment required (HTTP 402).",
            )

        if resp.status_code == 429:
            if attempt < max_attempts:
                retry_after = resp.headers.get("Retry-After", "1")
                try:
                    delay = min(float(retry_after), 3.0)
                except ValueError:
                    delay = 1.0
                time.sleep(delay)
                continue
            return SourceFetchResult(
                source=source_name,
                status="error",
                error_type="rate_limit",
                message=f"{source_name.title()} API rate limit exceeded (HTTP 429).",
            )

        if resp.status_code >= 400:
            return SourceFetchResult(
                source=source_name,
                status="error",
                error_type="http_error",
                message=f"{source_name.title()} API returned HTTP {resp.status_code}.",
            )

        return resp

    return SourceFetchResult(
        source=source_name,
        status="error",
        error_type="unknown",
        message=f"Failed to fetch from {source_name.title()} API after retries.",
    )
