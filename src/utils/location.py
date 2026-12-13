"""Location classification distinguishing local, national, country-restricted remote, worldwide remote, and foreign roles."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from src.tools.jobs_api import infer_country_code

_CITY_SYNONYMS: dict[str, set[str]] = {
    "bangalore": {"bangalore", "bengaluru"},
    "bengaluru": {"bangalore", "bengaluru"},
    "mumbai": {"mumbai", "bombay"},
    "gurgaon": {"gurgaon", "gurugram"},
    "gurugram": {"gurgaon", "gurugram"},
    "new york": {"new york", "nyc", "manhattan", "brooklyn"},
}

_COUNTRY_NAMES: dict[str, tuple[str, ...]] = {
    "in": ("india", "in", "karnataka", "maharashtra", "tamil nadu", "telangana", "delhi", "ncr", "haryana", "uttar pradesh", "kerala", "gujarat", "west bengal", "bengaluru", "bangalore", "mumbai", "hyderabad", "pune", "chennai", "kolkata", "noida", "gurgaon", "gurugram"),
    "us": ("usa", "united states", "u.s.", "us", "texas", "california", "new york", "washington", "illinois", "massachusetts", "georgia", "colorado", "florida", "north carolina", "austin", "seattle", "san francisco", "chicago", "boston"),
    "gb": ("uk", "united kingdom", "england", "scotland", "london", "manchester", "birmingham", "edinburgh", "bristol", "leeds"),
    "ca": ("canada", "ontario", "quebec", "british columbia", "toronto", "vancouver", "montreal", "ottawa"),
    "au": ("australia", "nsw", "victoria", "sydney", "melbourne", "brisbane"),
    "de": ("germany", "deutschland", "berlin", "munich", "hamburg", "frankfurt"),
    "sg": ("singapore",),
}

_WORLDWIDE_TOKENS = ("worldwide", "anywhere", "global", "remote - global", "work from anywhere")


def _extract_city_tokens(searched_location: str) -> set[str]:
    loc_l = (searched_location or "").strip().lower()
    if not loc_l:
        return set()
    first_part = loc_l.split(",")[0].strip()
    tokens = {first_part}
    if first_part in _CITY_SYNONYMS:
        tokens.update(_CITY_SYNONYMS[first_part])
    return {t for t in tokens if t}


def _contains_token(text: str, token: str) -> bool:
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", text))


def classify_posting_location(
    posting: dict[str, Any],
    *,
    searched_location: str = "",
    searched_country_code: str = "",
) -> str:
    """Classify a posting's location relative to the searched target city and country.

    Categories:
    - "In Searched City"
    - "Elsewhere in Searched Country"
    - "Country-Restricted Remote"
    - "Worldwide Remote"
    - "Outside Searched Country"
    - "Unspecified"
    """
    raw_loc = (posting.get("location") or "").strip()
    work_mode = (posting.get("work_mode") or "").strip().lower()
    loc_l = raw_loc.lower()

    if not raw_loc:
        return "Unspecified"

    target_loc_l = (searched_location or "").strip().lower()
    target_cc = (searched_country_code or infer_country_code(searched_location, fallback="")).lower()

    # Check if searched target itself is country-wide (e.g. "India", "USA") rather than a city
    target_is_country_only = bool(
        target_cc and target_loc_l in set(_COUNTRY_NAMES.get(target_cc, ())) and target_loc_l in {"india", "usa", "us", "united states", "uk", "united kingdom", "canada", "australia", "germany", "singapore"}
    )

    if any(tok in loc_l for tok in _WORLDWIDE_TOKENS):
        return "Worldwide Remote"

    city_tokens = set() if target_is_country_only else _extract_city_tokens(searched_location)
    if city_tokens and any(_contains_token(loc_l, tok) for tok in city_tokens):
        return "In Searched City"

    # Determine country of posting location
    posting_cc = infer_country_code(raw_loc, fallback="")
    if not posting_cc and target_cc:
        for hint in _COUNTRY_NAMES.get(target_cc, ()):
            if _contains_token(loc_l, hint):
                posting_cc = target_cc
                break

    # Country-restricted remote (e.g. "USA", "US only", "Remote - India", "Europe only", "UK only")
    is_remote_tagged = work_mode == "remote" or "remote" in loc_l or "only" in loc_l or posting.get("source") == "remotive"
    if is_remote_tagged:
        if posting_cc and target_cc and posting_cc != target_cc:
            return "Outside Searched Country"
        if any(region in loc_l for region in ("europe", "emea", "latam", "north america", "americas", "apac", "asia", "usa", "uk only", "us only", "india")):
            if posting_cc and target_cc and posting_cc == target_cc:
                return "Country-Restricted Remote"
            if target_cc == "in" and any(tok in loc_l for tok in ("india", "apac", "asia")):
                return "Country-Restricted Remote"
            return "Country-Restricted Remote"

    if posting_cc and target_cc:
        if posting_cc == target_cc:
            return "Elsewhere in Searched Country"
        return "Outside Searched Country"

    if target_loc_l == "remote":
        return "Country-Restricted Remote" if raw_loc.lower() != "remote" else "Worldwide Remote"

    return "Unspecified" if loc_l in {"unknown", "unspecified", "n/a"} else "Outside Searched Country"


def summarize_location_intelligence(
    postings: list[dict[str, Any]],
    *,
    searched_location: str = "",
    searched_country_code: str = "",
) -> dict[str, int]:
    """Count unique postings across the 6 standardized location categories."""
    counts: Counter[str] = Counter()
    for p in postings:
        cat = classify_posting_location(
            p,
            searched_location=searched_location,
            searched_country_code=searched_country_code,
        )
        counts[cat] += 1
    ordered_keys = [
        "In Searched City",
        "Elsewhere in Searched Country",
        "Country-Restricted Remote",
        "Worldwide Remote",
        "Outside Searched Country",
        "Unspecified",
    ]
    return {k: counts[k] for k in ordered_keys if counts[k] > 0}
