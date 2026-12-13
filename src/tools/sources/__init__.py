"""Multi-source job board integration interfaces and implementations."""

from src.tools.sources.base import (
    JobSearchQuery,
    JobSource,
    SourceFetchResult,
    check_url_availability,
    clean_optional_filter,
    http_request_with_retry,
    infer_experience_level,
    infer_work_mode,
    normalize_employment_type,
    normalize_work_mode_filter,
    parse_salary_text,
    sanitize_job_url,
)

__all__ = [
    "JobSearchQuery",
    "JobSource",
    "SourceFetchResult",
    "check_url_availability",
    "clean_optional_filter",
    "http_request_with_retry",
    "infer_experience_level",
    "infer_work_mode",
    "normalize_employment_type",
    "normalize_work_mode_filter",
    "parse_salary_text",
    "sanitize_job_url",
]
