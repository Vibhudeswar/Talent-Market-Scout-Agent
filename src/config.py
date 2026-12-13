"""Configuration management for the Talent Market Scout Agent."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv

# Load .env once at module import without overriding explicit process env vars.
load_dotenv(override=False)

logger = logging.getLogger(__name__)


def redact_secrets(text: str) -> str:
    """Redact API keys and Bearer tokens from log/error strings."""
    if not text:
        return text
    settings = get_settings()
    masked = str(text)
    for secret in (
        settings.google_api_key,
        settings.openai_api_key,
        settings.adzuna_app_id,
        settings.adzuna_app_key,
        settings.jooble_api_key,
        settings.theirstack_api_key,
    ):
        if secret and len(secret) >= 6:
            masked = masked.replace(secret, "***REDACTED***")
    # Also mask Jooble URL path keys or Bearer tokens if passed via env dynamically
    masked = re.sub(r"(https?://(?:[a-z]{2}\.)?jooble\.org/api/)[^\s/?'\"]+", r"\1***REDACTED***", masked)
    masked = re.sub(r"(Bearer\s+)[A-Za-z0-9._\-]+", r"\1***REDACTED***", masked, flags=re.IGNORECASE)
    return masked


def _parse_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw not in {"0", "false", "no", "off"}


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    llm_provider: str
    llm_model: str
    llm_fallback_model: str | None
    google_api_key: str | None
    openai_api_key: str | None
    adzuna_app_id: str | None
    adzuna_app_key: str | None
    adzuna_default_country: str
    jooble_api_key: str | None
    enable_jooble: bool
    theirstack_api_key: str | None
    enable_theirstack: bool
    theirstack_max_results: int
    enable_arbeitnow: bool
    enable_remotive: bool
    min_postings_threshold: int
    max_search_retries: int
    target_postings: int
    analysis_batch_size: int
    large_dataset_threshold: int
    jobs_api_timeout_seconds: int
    enable_public_jobs_fallback: bool
    scout_history_dir: str


def _parse_int(name: str, default: int, minimum: int = 1, maximum: int | None = None) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Invalid integer for %s=%r; using default %d", name, raw, default)
        return default
    if value < minimum:
        return minimum
    if maximum is not None and value > maximum:
        return maximum
    return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings loaded from environment variables."""
    max_retries = _parse_int("MAX_SEARCH_RETRIES", default=2, minimum=0, maximum=2)
    jooble_key = os.getenv("JOOBLE_API_KEY", "").strip() or None
    theirstack_key = os.getenv("THEIRSTACK_API_KEY", "").strip() or None
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "google").strip().lower() or "google",
        llm_model=os.getenv("LLM_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
        llm_fallback_model=os.getenv("LLM_FALLBACK_MODEL", "").strip() or None,
        google_api_key=os.getenv("GOOGLE_API_KEY", "").strip() or None,
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip() or None,
        adzuna_app_id=os.getenv("ADZUNA_APP_ID", "").strip() or None,
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY", "").strip() or None,
        adzuna_default_country=(
            os.getenv("ADZUNA_DEFAULT_COUNTRY", "us").strip().lower() or "us"
        ),
        jooble_api_key=jooble_key,
        enable_jooble=_parse_bool("ENABLE_JOOBLE", default=bool(jooble_key)),
        theirstack_api_key=theirstack_key,
        enable_theirstack=_parse_bool("ENABLE_THEIRSTACK", default=bool(theirstack_key)),
        theirstack_max_results=_parse_int("THEIRSTACK_MAX_RESULTS", default=15, minimum=1, maximum=50),
        enable_arbeitnow=_parse_bool("ENABLE_ARBEITNOW", default=True),
        enable_remotive=_parse_bool("ENABLE_REMOTIVE", default=True),
        min_postings_threshold=_parse_int("MIN_POSTINGS_THRESHOLD", default=10, minimum=1),
        max_search_retries=max_retries,
        target_postings=_parse_int("TARGET_POSTINGS", default=50, minimum=10, maximum=250),
        analysis_batch_size=_parse_int("ANALYSIS_BATCH_SIZE", default=50, minimum=10, maximum=200),
        large_dataset_threshold=_parse_int("LARGE_DATASET_THRESHOLD", default=200, minimum=50),
        jobs_api_timeout_seconds=_parse_int("JOBS_API_TIMEOUT_SECONDS", default=15, minimum=3),
        enable_public_jobs_fallback=_parse_bool("ENABLE_PUBLIC_JOBS_FALLBACK", default=True),
        scout_history_dir=os.getenv("SCOUT_HISTORY_DIR", ".scout_history").strip() or ".scout_history",
    )


def get_api_status() -> dict[str, Any]:
    """Return non-secret configuration readiness for LLM and all Jobs API providers."""
    settings = get_settings()
    if settings.llm_provider == "google":
        llm_ready = bool(settings.google_api_key)
        llm_missing = None if llm_ready else "GOOGLE_API_KEY"
    elif settings.llm_provider == "openai":
        llm_ready = bool(settings.openai_api_key)
        llm_missing = None if llm_ready else "OPENAI_API_KEY"
    else:
        llm_ready = False
        llm_missing = f"Unsupported provider {settings.llm_provider!r}"

    adzuna_ready = bool(settings.adzuna_app_id and settings.adzuna_app_key)
    jooble_ready = bool(settings.jooble_api_key)
    theirstack_ready = bool(settings.theirstack_api_key)
    return {
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "llm_ready": llm_ready,
        "llm_missing": llm_missing,
        "adzuna_ready": adzuna_ready,
        "jooble_ready": jooble_ready,
        "jooble_enabled": jooble_ready and settings.enable_jooble,
        "theirstack_ready": theirstack_ready,
        "theirstack_enabled": theirstack_ready and settings.enable_theirstack,
        "arbeitnow_ready": True,
        "arbeitnow_enabled": settings.enable_arbeitnow,
        "remotive_ready": True,
        "remotive_enabled": settings.enable_remotive,
        "public_fallback_enabled": settings.enable_public_jobs_fallback,
        "sources": {
            "adzuna": {"configured": adzuna_ready, "enabled": adzuna_ready, "requires_auth": True},
            "jooble": {
                "configured": jooble_ready,
                "enabled": jooble_ready and settings.enable_jooble,
                "requires_auth": True,
            },
            "theirstack": {
                "configured": theirstack_ready,
                "enabled": theirstack_ready and settings.enable_theirstack,
                "requires_auth": True,
            },
            "arbeitnow": {"configured": True, "enabled": settings.enable_arbeitnow, "requires_auth": False},
            "remotive": {"configured": True, "enabled": settings.enable_remotive, "requires_auth": False},
        },
    }


def clear_settings_cache() -> None:
    """Reset cached settings (useful in tests when env vars change)."""
    get_settings.cache_clear()


def build_chat_model(
    model_name: str | None = None,
    provider: str | None = None,
    temperature: float = 0.0,
) -> Any:
    """Instantiate a configured LangChain chat model.

    Supports Google Gemini (`langchain_google_genai`) and OpenAI (`langchain_openai`).
    """
    settings = get_settings()
    chosen_provider = (provider or settings.llm_provider).lower()
    chosen_model = model_name or settings.llm_model

    if chosen_provider == "google":
        if not settings.google_api_key:
            raise ValueError(
                "GOOGLE_API_KEY is missing. Set it in .env or switch LLM_PROVIDER=openai."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=chosen_model,
            google_api_key=settings.google_api_key,
            temperature=temperature,
        )

    if chosen_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing. Set it in .env or switch LLM_PROVIDER=google."
            )
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=chosen_model,
            api_key=settings.openai_api_key,
            temperature=temperature,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER={chosen_provider!r}. Supported providers: 'google', 'openai'."
    )


def get_llm_with_fallback(temperature: float = 0.0) -> Any:
    """Return the primary chat model, wrapped with a fallback model if configured."""
    settings = get_settings()
    primary = build_chat_model(temperature=temperature)

    if settings.llm_fallback_model:
        # Infer fallback provider if model name clearly indicates OpenAI or Gemini.
        fallback_name = settings.llm_fallback_model
        fallback_provider = settings.llm_provider
        if fallback_name.startswith(("gpt-", "o1", "o3", "o4")):
            fallback_provider = "openai"
        elif fallback_name.startswith("gemini"):
            fallback_provider = "google"
        try:
            fallback = build_chat_model(
                model_name=fallback_name,
                provider=fallback_provider,
                temperature=temperature,
            )
            return primary.with_fallbacks([fallback])
        except ValueError as exc:
            logger.warning("Fallback LLM unavailable (%s); using primary only.", exc)

    return primary
