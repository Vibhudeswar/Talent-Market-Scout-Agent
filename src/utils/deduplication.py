"""Intelligent multi-source job deduplication preserving distinct roles and source provenance."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

_TRACKING_QUERY_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "fbclid",
    "gclid",
    "ref",
    "source",
}

_COMPANY_SUFFIX_RE = re.compile(
    r"\b(?:inc|llc|ltd|limited|corp|corporation|pvt|private|plc|co|gmbh|technologies|tech)\b\.?",
    flags=re.IGNORECASE,
)


def normalize_text(value: str | None) -> str:
    """Lowercase, strip, and collapse internal whitespace."""
    if not value:
        return ""
    return re.sub(r"\s+", " ", value.strip().lower())


def normalize_company(value: str | None) -> str:
    """Normalize company name for cross-source similarity matching."""
    base = normalize_text(value)
    if not base:
        return ""
    cleaned = _COMPANY_SUFFIX_RE.sub("", base)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_title(value: str | None) -> str:
    """Normalize job title punctuation/whitespace while preserving seniority and specialization tokens."""
    base = normalize_text(value)
    if not base:
        return ""
    # Preserve + and # so C++ / C# remain distinct
    cleaned = re.sub(r"[^\w\s+#/-]", " ", base)
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_url(url: str | None) -> str:
    """Normalize a job URL by removing tracking params, fragment, and trailing slash."""
    if not url or not isinstance(url, str):
        return ""
    raw = url.strip()
    if not raw:
        return ""
    try:
        parsed = urlparse(raw)
        if not parsed.scheme or not parsed.netloc:
            return raw.lower().rstrip("/")
        filtered_qs = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=False)
            if k.lower() not in _TRACKING_QUERY_PARAMS
        ]
        clean_path = parsed.path.rstrip("/") or "/"
        normalized = urlunparse(
            (
                parsed.scheme.lower(),
                parsed.netloc.lower(),
                clean_path,
                "",
                urlencode(sorted(filtered_qs)),
                "",
            )
        )
        return normalized
    except Exception:
        return raw.lower().rstrip("/")


def _posting_quality_score(posting: dict[str, Any]) -> tuple[int, int]:
    """Score posting richness to retain the highest-quality listing among duplicates."""
    score = 0
    if posting.get("salary_min") or posting.get("salary_max"):
        score += 4
        if posting.get("salary_period") in {"annual", "monthly", "hourly"}:
            score += 1
    desc = (posting.get("description") or "").strip()
    if len(desc) >= 250:
        score += 3
    elif len(desc) >= 60:
        score += 1
    if posting.get("company"):
        score += 2
    if posting.get("job_url"):
        score += 2
    if posting.get("date_posted"):
        score += 1
    if posting.get("experience_level") not in (None, "", "Unspecified"):
        score += 1
    if posting.get("work_mode") not in (None, "", "unknown"):
        score += 1
    if posting.get("skills"):
        score += 1
    return (score, len(desc))


def _locations_compatible(loc_a: str, loc_b: str) -> bool:
    """Check whether two normalized location strings refer to a compatible metro/region."""
    if not loc_a or not loc_b:
        return True
    if loc_a == loc_b:
        return True
    city_a = loc_a.split(",")[0].strip()
    city_b = loc_b.split(",")[0].strip()
    if city_a and city_b and (city_a == city_b or city_a in loc_b or city_b in loc_a):
        return True
    # Treat Bengaluru / Bangalore as synonymous
    blr = {"bangalore", "bengaluru"}
    if city_a in blr and city_b in blr:
        return True
    return False


def _is_cross_source_similar(
    cand_title: str,
    cand_comp: str,
    cand_loc: str,
    cand_source: str,
    kept_title: str,
    kept_comp: str,
    kept_loc: str,
    kept_sources: list[str],
) -> bool:
    """Match cross-source duplicates using normalized company, title similarity, and location."""
    if not cand_comp or not kept_comp or not cand_title or not kept_title:
        return False
    # Never collapse two distinct IDs/URLs from the same single provider
    if cand_source in kept_sources and len(kept_sources) == 1:
        return False

    comp_sim = SequenceMatcher(None, cand_comp, kept_comp).ratio()
    if comp_sim < 0.88:
        return False

    if not _locations_compatible(cand_loc, kept_loc):
        return False

    if cand_title == kept_title:
        return True

    title_sim = SequenceMatcher(None, cand_title, kept_title).ratio()
    return title_sim >= 0.90


def _merge_best_posting(kept: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Keep the higher-quality posting while preserving all source provenance and filling gaps."""
    kept_sources = list(
        dict.fromkeys([*(kept.get("sources") or []), kept.get("source") or "unknown"])
    )
    cand_sources = list(
        dict.fromkeys([*(candidate.get("sources") or []), candidate.get("source") or "unknown"])
    )
    merged_sources = list(dict.fromkeys([*kept_sources, *cand_sources]))

    merged_urls = dict(kept.get("source_urls") or {})
    if kept.get("source") and kept.get("job_url"):
        merged_urls.setdefault(kept["source"], kept["job_url"])
    for k, v in (candidate.get("source_urls") or {}).items():
        if v:
            merged_urls.setdefault(k, v)
    if candidate.get("source") and candidate.get("job_url"):
        merged_urls.setdefault(candidate["source"], candidate["job_url"])

    if _posting_quality_score(candidate) > _posting_quality_score(kept):
        winner, secondary = dict(candidate), kept
    else:
        winner, secondary = dict(kept), candidate

    # Backfill helpful missing fields from secondary record
    for field in (
        "company",
        "location",
        "date_posted",
        "employment_type",
        "work_mode",
        "experience_level",
        "category",
        "job_url",
        "company_domain",
    ):
        if not winner.get(field) and secondary.get(field):
            winner[field] = secondary[field]

    if not (winner.get("salary_min") or winner.get("salary_max")) and (
        secondary.get("salary_min") or secondary.get("salary_max")
    ):
        for s_field in ("salary_min", "salary_max", "salary_currency", "salary_period", "salary_raw"):
            winner[s_field] = secondary.get(s_field)

    merged_skills = sorted(
        set(winner.get("skills") or []).union(set(secondary.get("skills") or []))
    )
    if merged_skills:
        winner["skills"] = merged_skills

    winner["sources"] = merged_sources
    winner["source_urls"] = merged_urls
    return winner


def deduplicate_job_postings(
    postings: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Remove duplicate job postings while preserving distinct roles and multi-source attribution.

    Deduplication rules:
    1. Exact provider posting_id (scoped by source).
    2. Normalized canonical job_url.
    3. Exact (title, company, location) when both ID and URL are absent and company is known.
    4. Cross-source similarity matching on (company, title, compatible location) when company is known.

    Always retains the highest-quality listing and records all contributing sources.
    """
    seen_ids: dict[str, int] = {}
    seen_urls: dict[str, int] = {}
    seen_fingerprints: dict[tuple[str, str, str], int] = {}
    comp_buckets: dict[str, list[int]] = {}

    unique: list[dict[str, Any]] = []
    meta: list[tuple[str, str, str, list[str]]] = []
    duplicates_removed = 0

    for raw_posting in postings:
        if not isinstance(raw_posting, dict):
            continue

        posting = dict(raw_posting)
        source = normalize_text(str(posting.get("source") or "unknown"))
        if not posting.get("sources"):
            posting["sources"] = [source]
        if posting.get("job_url") and not posting.get("source_urls"):
            posting["source_urls"] = {source: posting["job_url"]}

        posting_id = normalize_text(
            str(posting["posting_id"]) if posting.get("posting_id") is not None else ""
        )
        norm_url = normalize_url(posting.get("job_url"))
        norm_title_raw = normalize_text(posting.get("title"))
        norm_comp_raw = normalize_text(posting.get("company"))
        norm_loc = normalize_text(posting.get("location"))

        clean_title = normalize_title(posting.get("title"))
        clean_comp = normalize_company(posting.get("company"))

        dup_idx: int | None = None

        if posting_id:
            scoped_id = f"{source}:{posting_id}"
            if scoped_id in seen_ids:
                dup_idx = seen_ids[scoped_id]

        if dup_idx is None and norm_url:
            if norm_url in seen_urls:
                dup_idx = seen_urls[norm_url]

        fingerprint: tuple[str, str, str] | None = None
        if norm_title_raw and norm_comp_raw:
            fingerprint = (norm_title_raw, norm_comp_raw, norm_loc)
            if dup_idx is None and not posting_id and not norm_url and fingerprint in seen_fingerprints:
                dup_idx = seen_fingerprints[fingerprint]

        # Cross-source similarity matching only when company is known
        if dup_idx is None and clean_comp and clean_title:
            candidate_indices = comp_buckets.get(clean_comp, [])
            # Also check prefix bucket if company name has minor variations
            if not candidate_indices and len(clean_comp) >= 4:
                for bucket_key, idxs in comp_buckets.items():
                    if bucket_key.startswith(clean_comp[:4]) or clean_comp.startswith(bucket_key[:4]):
                        candidate_indices = candidate_indices + idxs
            for idx in candidate_indices:
                k_title, k_comp, k_loc, k_sources = meta[idx]
                if _is_cross_source_similar(
                    clean_title, clean_comp, norm_loc, source, k_title, k_comp, k_loc, k_sources
                ):
                    dup_idx = idx
                    break

        if dup_idx is not None:
            duplicates_removed += 1
            merged = _merge_best_posting(unique[dup_idx], posting)
            unique[dup_idx] = merged
            meta[dup_idx] = (
                normalize_title(merged.get("title")),
                normalize_company(merged.get("company")),
                normalize_text(merged.get("location")),
                [normalize_text(s) for s in (merged.get("sources") or [source])],
            )
            if posting_id:
                seen_ids.setdefault(f"{source}:{posting_id}", dup_idx)
            if norm_url:
                seen_urls.setdefault(norm_url, dup_idx)
            continue

        new_idx = len(unique)
        unique.append(posting)
        meta.append((clean_title, clean_comp, norm_loc, [source]))

        if posting_id:
            seen_ids[f"{source}:{posting_id}"] = new_idx
        if norm_url:
            seen_urls[norm_url] = new_idx
        if fingerprint is not None:
            seen_fingerprints[fingerprint] = new_idx
        if clean_comp:
            comp_buckets.setdefault(clean_comp, []).append(new_idx)

    return unique, duplicates_removed
