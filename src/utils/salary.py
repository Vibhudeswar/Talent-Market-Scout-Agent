"""Deterministic compensation analysis with strict period and currency hygiene."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from src.schemas import SalarySummary


_CURRENCY_ALIASES: dict[str, str] = {
    "$": "USD",
    "US$": "USD",
    "USD": "USD",
    "₹": "INR",
    "RS": "INR",
    "RS.": "INR",
    "INR": "INR",
    "£": "GBP",
    "GBP": "GBP",
    "€": "EUR",
    "EUR": "EUR",
    "CA$": "CAD",
    "CAD": "CAD",
    "A$": "AUD",
    "AUD": "AUD",
    "S$": "SGD",
    "SGD": "SGD",
}


def normalize_currency_code(raw: str | None) -> str:
    """Normalize currency symbols/variants into standard 3-letter ISO codes."""
    if not raw:
        return ""
    cleaned = str(raw).strip().upper()
    return _CURRENCY_ALIASES.get(cleaned, cleaned)


def _clean_positive(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if num <= 0 or np.isnan(num) or np.isinf(num):
        return None
    return num


def _format_money(amount: float, currency: str) -> str:
    symbol_map = {
        "USD": "$",
        "GBP": "£",
        "EUR": "€",
        "INR": "₹",
        "CAD": "CA$",
        "AUD": "A$",
        "SGD": "S$",
    }
    prefix = symbol_map.get(currency.upper(), f"{currency.upper()} ")
    if amount >= 1000:
        return f"{prefix}{amount:,.0f}"
    return f"{prefix}{amount:,.2f}"


def analyze_compensation(
    postings: list[dict[str, Any]],
    preferred_currency: str | None = None,
) -> SalarySummary:
    """Compute salary statistics across comparable postings in one currency and period.

    Rules enforced:
    - Never silently assume missing salary_period.
    - Never mix hourly, monthly, and annual salaries without explicit separation.
    - Never invent currency conversion rates.
    - Require at least 3 comparable disclosed postings for statistical summary.
    """
    total_count = len(postings)
    if total_count == 0:
        return SalarySummary(
            sufficient_data=False,
            conversion_notes=["No postings available for compensation analysis."],
        )

    valid_records: list[dict[str, Any]] = []
    exclusion_reasons: list[str] = []
    excluded_count = 0
    no_salary_count = 0
    unknown_period_count = 0
    missing_currency_count = 0

    for p in postings:
        s_min = _clean_positive(p.get("salary_min"))
        s_max = _clean_positive(p.get("salary_max"))

        if s_min is None and s_max is None:
            no_salary_count += 1
            continue

        if s_min is not None and s_max is not None and s_min > s_max:
            s_min, s_max = s_max, s_min

        currency = normalize_currency_code(p.get("salary_currency"))
        period = (p.get("salary_period") or "").strip().lower()

        if not currency:
            missing_currency_count += 1
            excluded_count += 1
            continue

        if period not in {"annual", "monthly", "hourly"}:
            unknown_period_count += 1
            excluded_count += 1
            continue

        midpoint = (
            (s_min + s_max) / 2.0
            if (s_min is not None and s_max is not None)
            else (s_min if s_min is not None else s_max)
        )
        low = s_min if s_min is not None else midpoint
        high = s_max if s_max is not None else midpoint

        valid_records.append(
            {
                "currency": currency,
                "period": period,
                "low": low,
                "high": high,
                "midpoint": midpoint,
            }
        )

    if unknown_period_count:
        exclusion_reasons.append(
            f"Excluded {unknown_period_count} posting(s) with missing or unknown salary period "
            "(never silently assumed)."
        )
    if missing_currency_count:
        exclusion_reasons.append(
            f"Excluded {missing_currency_count} posting(s) with missing currency code."
        )

    disclosed_any_count = total_count - no_salary_count
    disclosed_pct = round((disclosed_any_count / total_count) * 100.0, 1)

    if not valid_records:
        notes = [
            f"{disclosed_any_count} of {total_count} postings ({disclosed_pct}%) mentioned compensation, "
            "but none had both a valid currency and explicit period."
        ]
        if no_salary_count == total_count:
            notes = ["None of the analysed postings disclosed salary figures."]
        return SalarySummary(
            currency=preferred_currency.upper() if preferred_currency else None,
            period=None,
            disclosed_count=disclosed_any_count,
            disclosed_percentage=disclosed_pct,
            sufficient_data=False,
            conversion_notes=notes,
            excluded_count=excluded_count,
            exclusion_reasons=exclusion_reasons,
        )

    # Group by (currency, period) to avoid mixing incompatible values.
    bucket_counts = Counter((r["currency"], r["period"]) for r in valid_records)
    period_breakdown = {
        f"{cur}/{per}": cnt for (cur, per), cnt in sorted(bucket_counts.items())
    }
    category_summaries: list[dict[str, Any]] = []
    for (b_cur, b_per), b_cnt in sorted(
        bucket_counts.items(),
        key=lambda item: (item[1], item[0][1] == "annual"),
        reverse=True,
    ):
        b_rows = [r for r in valid_records if r["currency"] == b_cur and r["period"] == b_per]
        b_mids = np.array([r["midpoint"] for r in b_rows], dtype=float)
        b_min = float(min(r["low"] for r in b_rows))
        b_max = float(max(r["high"] for r in b_rows))
        b_med = float(np.percentile(b_mids, 50))
        b_avg = float(np.mean(b_mids))
        category_summaries.append(
            {
                "currency": b_cur,
                "period": b_per,
                "sample_size": b_cnt,
                "minimum": round(b_min, 2),
                "median": round(b_med, 2),
                "average": round(b_avg, 2),
                "maximum": round(b_max, 2),
                "range": f"{_format_money(b_min, b_cur)} – {_format_money(b_max, b_cur)} ({b_per})",
                "sufficient_data": b_cnt >= 3,
            }
        )

    target_bucket: tuple[str, str] | None = None
    conversion_notes: list[str] = []

    if preferred_currency:
        pref = preferred_currency.strip().upper()
        pref_buckets = [
            (bucket, count) for bucket, count in bucket_counts.items() if bucket[0] == pref
        ]
        if pref_buckets:
            # Prefer annual if tied or dominant within preferred currency.
            pref_buckets.sort(key=lambda item: (item[1], item[0][1] == "annual"), reverse=True)
            target_bucket = pref_buckets[0][0]
        else:
            dominant_currency = bucket_counts.most_common(1)[0][0][0]
            conversion_notes.append(
                f"Requested currency '{pref}' was not present in disclosed postings; "
                f"reporting observed '{dominant_currency}' figures without inventing FX conversion rates."
            )

    if target_bucket is None:
        # Pick the largest (currency, period) subset, breaking ties in favor of annual.
        sorted_buckets = sorted(
            bucket_counts.items(),
            key=lambda item: (item[1], item[0][1] == "annual"),
            reverse=True,
        )
        target_bucket = sorted_buckets[0][0]

    chosen_currency, chosen_period = target_bucket
    comparable = [
        r
        for r in valid_records
        if r["currency"] == chosen_currency and r["period"] == chosen_period
    ]

    other_buckets = {k: v for k, v in bucket_counts.items() if k != target_bucket}
    if other_buckets:
        other_desc = ", ".join(
            f"{cnt} ({cur}/{per})" for (cur, per), cnt in sorted(other_buckets.items())
        )
        excluded_count += sum(other_buckets.values())
        exclusion_reasons.append(
            f"Excluded incompatible currency/period subsets from main summary to avoid mixing: {other_desc}."
        )

    conversion_notes.append(
        f"Calculated statistics from {len(comparable)} comparable {chosen_currency} {chosen_period} "
        "posting(s) using posting midpoints for percentiles and observed min/max bounds."
    )

    if len(comparable) < 3:
        conversion_notes.append(
            f"Insufficient comparable salary sample (found {len(comparable)}, need at least 3) "
            "for reliable median and middle 50% percentile estimates."
        )
        return SalarySummary(
            currency=chosen_currency,
            period=chosen_period,  # type: ignore[arg-type]
            sample_size=len(comparable),
            disclosed_count=disclosed_any_count,
            disclosed_percentage=disclosed_pct,
            minimum=round(min(r["low"] for r in comparable), 2),
            maximum=round(max(r["high"] for r in comparable), 2),
            sufficient_data=False,
            period_breakdown=period_breakdown,
            category_summaries=category_summaries,
            conversion_notes=conversion_notes,
            excluded_count=excluded_count,
            exclusion_reasons=exclusion_reasons,
        )

    midpoints = np.array([r["midpoint"] for r in comparable], dtype=float)
    p25 = float(np.percentile(midpoints, 25))
    median = float(np.percentile(midpoints, 50))
    average = float(np.mean(midpoints))
    p75 = float(np.percentile(midpoints, 75))
    min_val = float(min(r["low"] for r in comparable))
    max_val = float(max(r["high"] for r in comparable))

    middle_50 = (
        f"{_format_money(p25, chosen_currency)} – "
        f"{_format_money(p75, chosen_currency)} ({chosen_period})"
    )

    return SalarySummary(
        currency=chosen_currency,
        period=chosen_period,  # type: ignore[arg-type]
        sample_size=len(comparable),
        disclosed_count=disclosed_any_count,
        disclosed_percentage=disclosed_pct,
        minimum=round(min_val, 2),
        percentile_25=round(p25, 2),
        median=round(median, 2),
        average=round(average, 2),
        percentile_75=round(p75, 2),
        maximum=round(max_val, 2),
        middle_50_range=middle_50,
        sufficient_data=True,
        period_breakdown=period_breakdown,
        category_summaries=category_summaries,
        conversion_notes=conversion_notes,
        excluded_count=excluded_count,
        exclusion_reasons=exclusion_reasons,
    )
