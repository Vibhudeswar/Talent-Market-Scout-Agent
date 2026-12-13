"""Tests for compensation analysis, period hygiene, and missing salary handling."""

from src.utils.salary import analyze_compensation


def test_salary_calculations_annual_usd():
    postings = [
        {"salary_min": 80000, "salary_max": 100000, "salary_currency": "USD", "salary_period": "annual"},
        {"salary_min": 100000, "salary_max": 120000, "salary_currency": "USD", "salary_period": "annual"},
        {"salary_min": 120000, "salary_max": 140000, "salary_currency": "USD", "salary_period": "annual"},
        {"salary_min": 140000, "salary_max": 160000, "salary_currency": "USD", "salary_period": "annual"},
        {"salary_min": None, "salary_max": None, "salary_currency": None, "salary_period": None},
    ]

    summary = analyze_compensation(postings, preferred_currency="USD")
    assert summary.sufficient_data is True
    assert summary.currency == "USD"
    assert summary.period == "annual"
    assert summary.disclosed_count == 4
    assert summary.disclosed_percentage == 80.0
    assert summary.minimum == 80000.0
    assert summary.maximum == 160000.0
    assert summary.median == 120000.0
    assert summary.percentile_25 == 105000.0
    assert summary.percentile_75 == 135000.0
    assert summary.middle_50_range is not None


def test_salary_excludes_unknown_period_and_does_not_mix_hourly_with_annual():
    postings = [
        {"salary_min": 90000, "salary_max": 110000, "salary_currency": "USD", "salary_period": "annual"},
        {"salary_min": 100000, "salary_max": 120000, "salary_currency": "USD", "salary_period": "annual"},
        {"salary_min": 110000, "salary_max": 130000, "salary_currency": "USD", "salary_period": "annual"},
        # Incompatible hourly posting: must be excluded from annual stats
        {"salary_min": 45, "salary_max": 55, "salary_currency": "USD", "salary_period": "hourly"},
        # Missing/unknown period: must NOT be silently assumed annual
        {"salary_min": 95000, "salary_max": 105000, "salary_currency": "USD", "salary_period": "unknown"},
    ]

    summary = analyze_compensation(postings)
    assert summary.sufficient_data is True
    assert summary.period == "annual"
    assert summary.excluded_count == 2
    assert summary.minimum == 90000.0
    assert summary.maximum == 130000.0
    assert any("unknown" in r.lower() for r in summary.exclusion_reasons)
    assert any("incompatible" in r.lower() for r in summary.exclusion_reasons)


def test_missing_and_small_salary_samples_marked_insufficient():
    postings = [
        {"salary_min": None, "salary_max": None},
        {"salary_min": 80000, "salary_max": 90000, "salary_currency": "USD", "salary_period": "annual"},
    ]
    summary = analyze_compensation(postings)
    assert summary.sufficient_data is False
    assert summary.disclosed_count == 1
    assert summary.disclosed_percentage == 50.0
    assert summary.median is None
