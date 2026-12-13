"""Optional live external API integration tests across all 5 configured sources.

Run explicitly with:
    RUN_LIVE_TESTS=1 .venv/Scripts/python.exe -m pytest tests/test_live_api.py -v
"""

from __future__ import annotations

import os

import pytest

from src.config import clear_settings_cache, get_settings
from src.tools.jobs_api import fetch_adzuna_jobs, fetch_remotive_jobs
from src.tools.sources.arbeitnow import ArbeitnowSource
from src.tools.sources.base import JobSearchQuery
from src.tools.sources.jooble import JoobleSource
from src.tools.sources.theirstack import TheirStackSource

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason="Set RUN_LIVE_TESTS=1 to run live network integration tests.",
)


def test_live_remotive_public_fallback_api():
    res = fetch_remotive_jobs(job_title="Data Analyst", location="USA", results_limit=10)
    assert res["status"] == "ok"
    assert res["provider_used"] == "remotive"
    assert isinstance(res["postings"], list)


def test_live_arbeitnow_public_api():
    res = ArbeitnowSource().fetch(JobSearchQuery(job_title="Engineer", location="", results_limit=10))
    assert res.status == "ok"
    assert isinstance(res.postings, list)


def test_live_adzuna_api_when_configured():
    clear_settings_cache()
    settings = get_settings()
    if not settings.adzuna_app_id or not settings.adzuna_app_key:
        pytest.skip("ADZUNA_APP_ID / ADZUNA_APP_KEY not configured.")
    res = fetch_adzuna_jobs(job_title="Data Analyst", location="Bangalore", results_limit=10)
    assert res["status"] == "ok"
    assert res["retrieved_count"] > 0


def test_live_jooble_api_when_configured():
    clear_settings_cache()
    settings = get_settings()
    if not settings.jooble_api_key:
        pytest.skip("JOOBLE_API_KEY not configured.")
    res = JoobleSource().fetch(
        JobSearchQuery(job_title="Software Engineer", location="Bangalore", country_code="in", results_limit=10)
    )
    assert res.status == "ok"
    assert len(res.postings) > 0


def test_live_theirstack_api_when_configured():
    clear_settings_cache()
    settings = get_settings()
    if not settings.theirstack_api_key:
        pytest.skip("THEIRSTACK_API_KEY not configured.")
    res = TheirStackSource().fetch(
        JobSearchQuery(job_title="Data Analyst", location="Bangalore", country_code="in", results_limit=3)
    )
    assert res.status == "ok"
    assert len(res.postings) > 0
