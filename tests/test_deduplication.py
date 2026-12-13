"""Tests for job posting deduplication logic."""

from src.utils.deduplication import deduplicate_job_postings


def test_deduplicate_by_posting_id_and_normalized_url():
    postings = [
        {
            "posting_id": "101",
            "title": "Data Analyst",
            "company": "Acme Corp",
            "location": "Bangalore",
            "job_url": "https://jobs.example.com/view/101?utm_source=feed",
            "source": "adzuna",
        },
        # Duplicate by posting_id
        {
            "posting_id": "101",
            "title": "Data Analyst",
            "company": "Acme Corp",
            "location": "Bangalore",
            "job_url": "https://jobs.example.com/view/101",
            "source": "adzuna",
        },
        # Duplicate by normalized URL (different id, same URL after stripping tracking param)
        {
            "posting_id": "102",
            "title": "Data Analyst",
            "company": "Acme Corp",
            "location": "Bangalore",
            "job_url": "https://jobs.example.com/view/101/?utm_medium=cpc",
            "source": "adzuna",
        },
    ]

    unique, dups = deduplicate_job_postings(postings)
    assert len(unique) == 1
    assert dups == 2


def test_deduplicate_fallback_preserves_distinct_and_missing_company():
    postings = [
        # Missing ID and URL, same title/company/location -> should deduplicate
        {
            "posting_id": None,
            "title": "Data Analyst",
            "company": "Beta Tech",
            "location": "Bangalore",
            "job_url": None,
            "source": "adzuna",
        },
        {
            "posting_id": None,
            "title": "  data analyst ",
            "company": "beta tech",
            "location": "Bangalore",
            "job_url": None,
            "source": "adzuna",
        },
        # Different company -> must NOT be removed
        {
            "posting_id": None,
            "title": "Data Analyst",
            "company": "Gamma Labs",
            "location": "Bangalore",
            "job_url": None,
            "source": "adzuna",
        },
        # Missing company -> must NOT be falsely merged on title+location alone
        {
            "posting_id": None,
            "title": "Data Analyst",
            "company": None,
            "location": "Bangalore",
            "job_url": None,
            "source": "adzuna",
        },
        {
            "posting_id": None,
            "title": "Data Analyst",
            "company": None,
            "location": "Bangalore",
            "job_url": None,
            "source": "adzuna",
        },
    ]

    unique, dups = deduplicate_job_postings(postings)
    assert dups == 1
    assert len(unique) == 4


def test_deduplicate_preserves_distinct_ids_and_urls_at_same_company():
    postings = [
        {
            "posting_id": "201",
            "title": "Data Analyst",
            "company": "Acme Corp",
            "location": "Bangalore",
            "job_url": "https://jobs.example.com/201",
            "source": "adzuna",
        },
        {
            "posting_id": "202",
            "title": "Data Analyst",
            "company": "Acme Corp",
            "location": "Bangalore",
            "job_url": "https://jobs.example.com/202",
            "source": "adzuna",
        },
    ]
    unique, dups = deduplicate_job_postings(postings)
    assert dups == 0
    assert len(unique) == 2

