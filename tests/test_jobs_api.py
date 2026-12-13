"""Tests for Adzuna Jobs API client, error handling, and LangChain @tool wrapper."""

import httpx

from src.config import clear_settings_cache
from src.tools.jobs_api import (
    fetch_adzuna_jobs,
    fetch_remotive_jobs,
    parse_adzuna_posting,
    search_jobs,
)


def _mock_client(handler):
    transport = httpx.MockTransport(handler)
    return httpx.Client(transport=transport)


def test_search_jobs_tool_metadata():
    assert search_jobs.name == "search_jobs"
    assert "job_title" in search_jobs.args


def test_parse_adzuna_posting_handles_missing_fields_and_predicted_salary():
    raw = {
        "id": 999,
        "title": "<b>Data</b> Analyst",
        "company": {},
        "location": {"display_name": "Bangalore"},
        "description": "SQL &amp; Python",
        "salary_min": 1200000,
        "salary_max": 1500000,
        "salary_is_predicted": "1",
        "category": {"label": "IT Jobs", "tag": "it-jobs"},
        "redirect_url": "https://adzuna.in/land/ad/999",
    }
    parsed = parse_adzuna_posting(raw, "in")
    assert parsed is not None
    assert parsed["title"] == "Data Analyst"
    assert parsed["company"] is None
    assert parsed["description"] == "SQL & Python"
    assert parsed["category"] == "IT Jobs"
    # Predicted salary must NOT be treated as disclosed compensation
    assert parsed["salary_min"] is None
    assert parsed["salary_max"] is None
    assert parsed["job_url"] == "https://adzuna.in/land/ad/999"


def test_fetch_adzuna_jobs_pagination_and_real_parsing(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "test_id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test_key")
    clear_settings_cache()

    def handler(request: httpx.Request) -> httpx.Response:
        if "/search/1" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "count": 100,
                    "results": [
                        {
                            "id": f"p{i}",
                            "title": "Data Analyst",
                            "company": {"display_name": "TestCo"},
                            "location": {"display_name": "Bangalore"},
                            "description": "SQL and Python",
                            "salary_min": 800000,
                            "salary_max": 1200000,
                            "salary_is_predicted": "0",
                            "created": "2026-12-10T10:00:00Z",
                            "redirect_url": f"https://adzuna.in/ad/p{i}",
                        }
                        for i in range(50)
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "count": 100,
                "results": [
                    {
                        "id": "p50",
                        "title": "Senior Data Analyst",
                        "company": {"display_name": "TestCo 2"},
                        "location": {"display_name": "Bangalore"},
                        "description": "Tableau",
                        "redirect_url": "https://adzuna.in/ad/p50",
                    }
                ],
            },
        )

    with _mock_client(handler) as client:
        res = fetch_adzuna_jobs(
            job_title="Data Analyst",
            location="Bangalore",
            results_limit=60,
            client=client,
        )

    assert res["status"] == "ok"
    assert res["country_code"] == "in"
    assert res["api_total_reported"] == 100
    assert res["retrieved_count"] == 51
    assert res["postings"][0]["salary_currency"] == "INR"
    assert res["postings"][0]["salary_period"] == "annual"


def test_fetch_adzuna_jobs_handles_api_errors(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "bad_id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "bad_key")
    clear_settings_cache()

    # 401 invalid credentials
    with _mock_client(lambda r: httpx.Response(401, json={"error": "auth"})) as client:
        res = fetch_adzuna_jobs("Data Analyst", "Bangalore", client=client)
    assert res["status"] == "error"
    assert res["error_type"] == "invalid_credentials"

    # 429 rate limit
    with _mock_client(lambda r: httpx.Response(429, headers={"Retry-After": "0"})) as client:
        res = fetch_adzuna_jobs("Data Analyst", "Bangalore", client=client)
    assert res["status"] == "error"
    assert res["error_type"] == "rate_limit"

    # Malformed JSON
    with _mock_client(lambda r: httpx.Response(200, text="not-json")) as client:
        res = fetch_adzuna_jobs("Data Analyst", "Bangalore", client=client)
    assert res["status"] == "error"
    assert res["error_type"] == "malformed_response"

    # Timeout
    def timeout_handler(_r):
        raise httpx.ReadTimeout("timed out")

    with _mock_client(timeout_handler) as client:
        res = fetch_adzuna_jobs("Data Analyst", "Bangalore", client=client)
    assert res["status"] == "error"
    assert res["error_type"] == "timeout"


def test_fetch_remotive_fallback_parses_location_and_salary():
    def remotive_handler(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "total-job-count": 2,
                "jobs": [
                    {
                        "id": 501,
                        "url": "https://remotive.com/remote-jobs/data/501",
                        "title": "Data Analyst",
                        "company_name": "RemoteCo",
                        "category": "Data",
                        "job_type": "full_time",
                        "publication_date": "2026-12-11T00:00:00",
                        "candidate_required_location": "USA",
                        "salary": "$90k - $110k/year",
                        "description": "<p>SQL and Python required</p>",
                    },
                    {
                        "id": 502,
                        "url": "https://remotive.com/remote-jobs/data/502",
                        "title": "Data Analyst",
                        "company_name": "EuroCo",
                        "category": "Data",
                        "job_type": "full_time",
                        "publication_date": "2026-12-11T00:00:00",
                        "candidate_required_location": "Germany only",
                        "salary": "",
                        "description": "<p>SQL</p>",
                    },
                ],
            },
        )

    with _mock_client(remotive_handler) as client:
        res = fetch_remotive_jobs("Data Analyst", "Austin, Texas", client=client)

    assert res["status"] == "ok"
    assert res["provider_used"] == "remotive"
    # Germany-only job filtered out for Austin, Texas; USA job kept
    assert res["retrieved_count"] == 1
    posting = res["postings"][0]
    assert posting["source"] == "remotive"
    assert posting["salary_min"] == 90000.0
    assert posting["salary_max"] == 110000.0
    assert posting["salary_currency"] == "USD"
    assert posting["salary_period"] == "annual"

