"""Explainable, deterministic job recommendation scoring grounded in retrieved postings."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.tools.sources.base import (
    infer_experience_level,
    infer_work_mode,
    normalize_employment_type,
    sanitize_job_url,
)
from src.utils.location import classify_posting_location
from src.utils.salary import normalize_currency_code
from src.utils.skills import extract_skills_from_text

RECOMMENDATION_DISCLAIMER = (
    "Match scores are transparent relevance heuristics based solely on retrieved posting fields "
    "and your entered preferences. A score reaches 100% only when every evaluated criterion is "
    "explicitly verified in the posting; a high score does not guarantee selection or interview success."
)


@dataclass
class CandidatePreferences:
    """User preferences for personalized job matching."""

    target_role: str = ""
    skills: list[str] = field(default_factory=list)  # Required skills
    preferred_skills: list[str] = field(default_factory=list)
    experience_level: str = ""
    preferred_location: str = ""
    expected_salary_min: float | None = None
    expected_salary_max: float | None = None
    preferred_currency: str = ""
    employment_type: str = ""
    work_mode: str = ""


def _normalize_skill_tokens(skills: list[str]) -> list[str]:
    cleaned: list[str] = []
    for sk in skills:
        s = (sk or "").strip()
        if s and s.lower() not in {c.lower() for c in cleaned}:
            cleaned.append(s)
    return cleaned


def _title_relevance_score(target_role: str, posting_title: str) -> tuple[float, str, bool]:
    """Score job title relevance (0.0 to 1.0) between searched/target role and posting title."""
    stop = {"and", "or", "for", "in", "of", "the", "a", "an", "with", "to"}
    target_tokens = [
        t for t in re.findall(r"[a-z0-9+#]+", target_role.lower()) if t not in stop and len(t) >= 2
    ]
    title_l = posting_title.lower()
    if not target_tokens:
        return 1.0, "No target title specified", True
    if target_role.strip().lower() in title_l:
        return 1.0, f"Exact job title alignment with '{target_role}'", True
    matched = [t for t in target_tokens if re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", title_l)]
    ratio = len(matched) / len(target_tokens)
    if ratio >= 0.75:
        return ratio, f"Strong job title alignment ({len(matched)}/{len(target_tokens)} title terms)", ratio == 1.0
    if matched:
        return ratio, f"Partial job title relevance ({len(matched)}/{len(target_tokens)} terms: {', '.join(matched)})", False
    return 0.0, f"Title '{posting_title}' has low relevance to '{target_role}'", False


def score_posting_match(
    posting: dict[str, Any],
    prefs: CandidatePreferences,
) -> dict[str, Any]:
    """Compute an explainable 0-100 match score evaluating title, required/preferred skills, location, experience, work mode, employment, and salary."""
    title = (posting.get("title") or "").strip()
    desc = (posting.get("description") or "").strip()
    loc = (posting.get("location") or "").strip()
    comp = (posting.get("company") or "").strip()

    posting_skills = set(posting.get("skills") or [])
    if not posting_skills:
        posting_skills = extract_skills_from_text(f"{title} {desc}")
    posting_skills_lower = {s.lower(): s for s in posting_skills}

    reasons: list[str] = []
    verified_matches: list[str] = []
    unavailable_fields: list[str] = []
    breakdown: dict[str, float] = {}
    total_weight = 0.0
    earned_points = 0.0
    criteria_evaluated = 0
    criteria_fully_verified = 0

    # 1. Job Title Relevance (weight: 20)
    if prefs.target_role and prefs.target_role.strip():
        criteria_evaluated += 1
        total_weight += 20.0
        t_ratio, t_reason, t_exact = _title_relevance_score(prefs.target_role.strip(), title)
        pts = round(20.0 * t_ratio, 1)
        earned_points += pts
        breakdown["job_title"] = pts
        reasons.append(t_reason)
        if t_exact:
            criteria_fully_verified += 1
            verified_matches.append("Job Title")

    # 2. Required Skills alignment (weight: 30)
    req_skills = _normalize_skill_tokens(prefs.skills)
    matched_req: list[str] = []
    missing_req: list[str] = []
    if req_skills:
        criteria_evaluated += 1
        total_weight += 30.0
        haystack = f"{title} {desc}".lower()
        for sk in req_skills:
            sk_l = sk.lower()
            if sk_l in posting_skills_lower or sk_l in haystack:
                matched_req.append(sk)
            else:
                missing_req.append(sk)
        pts = round(30.0 * (len(matched_req) / len(req_skills)), 1)
        earned_points += pts
        breakdown["required_skills"] = pts
        if len(matched_req) == len(req_skills):
            criteria_fully_verified += 1
            verified_matches.append(f"Required Skills ({len(matched_req)}/{len(req_skills)})")
            reasons.append(f"Matches all {len(req_skills)} required skill(s): {', '.join(matched_req)}")
        elif matched_req:
            reasons.append(
                f"Matches {len(matched_req)}/{len(req_skills)} required skills ({', '.join(matched_req)}); "
                f"not found in snippet: {', '.join(missing_req)}"
            )
        else:
            reasons.append("None of your required skills were found in the posting snippet")

    # 3. Preferred Skills alignment (weight: 10)
    pref_skills = _normalize_skill_tokens(prefs.preferred_skills)
    matched_pref: list[str] = []
    if pref_skills:
        criteria_evaluated += 1
        total_weight += 10.0
        haystack = f"{title} {desc}".lower()
        for sk in pref_skills:
            sk_l = sk.lower()
            if sk_l in posting_skills_lower or sk_l in haystack:
                matched_pref.append(sk)
        pts = round(10.0 * (len(matched_pref) / len(pref_skills)), 1)
        earned_points += pts
        breakdown["preferred_skills"] = pts
        if len(matched_pref) == len(pref_skills):
            criteria_fully_verified += 1
            verified_matches.append(f"Preferred Skills ({len(matched_pref)}/{len(pref_skills)})")
            reasons.append(f"Matches all preferred skills: {', '.join(matched_pref)}")
        elif matched_pref:
            reasons.append(f"Matches {len(matched_pref)}/{len(pref_skills)} preferred skills ({', '.join(matched_pref)})")
        else:
            reasons.append("Preferred skills not mentioned in snippet")

    # 4. Location alignment (weight: 15)
    pref_loc = (prefs.preferred_location or "").strip()
    if pref_loc:
        criteria_evaluated += 1
        total_weight += 15.0
        loc_cat = classify_posting_location(posting, searched_location=pref_loc)
        if loc_cat == "In Searched City":
            pts = 15.0
            criteria_fully_verified += 1
            verified_matches.append("Location (City)")
            reasons.append(f"Location matches '{loc or pref_loc}'")
        elif loc_cat == "Elsewhere in Searched Country":
            pts = 11.0
            reasons.append(f"Located elsewhere in target country ('{loc}')")
        elif loc_cat == "Worldwide Remote":
            pts = 10.0
            reasons.append("Worldwide remote role (not physically in target city)")
        elif loc_cat == "Country-Restricted Remote":
            pts = 8.0
            reasons.append(f"Country-restricted remote ('{loc}')")
        elif loc_cat == "Unspecified":
            pts = 4.0
            unavailable_fields.append("Location")
            reasons.append("Posting location is unspecified")
        else:
            pts = 0.0
            reasons.append(f"Location '{loc}' is outside '{pref_loc}'")
        earned_points += pts
        breakdown["location"] = pts

    # 5. Experience level alignment (weight: 10)
    pref_exp = (prefs.experience_level or "").strip().lower()
    if pref_exp:
        criteria_evaluated += 1
        total_weight += 10.0
        post_exp = (posting.get("experience_level") or infer_experience_level(title, desc)).lower()
        if post_exp == "unspecified":
            pts = 4.0
            unavailable_fields.append("Experience")
            reasons.append("Experience requirement not disclosed in posting")
        elif pref_exp in post_exp or post_exp in pref_exp:
            pts = 10.0
            criteria_fully_verified += 1
            verified_matches.append("Experience")
            reasons.append(f"Experience aligns ({posting.get('experience_level') or post_exp})")
        else:
            pts = 2.0
            reasons.append(f"Experience '{posting.get('experience_level')}' differs from '{prefs.experience_level}'")
        earned_points += pts
        breakdown["experience"] = pts

    # 6. Work mode alignment (weight: 7.5)
    pref_wm = (prefs.work_mode or "").strip().lower()
    if pref_wm:
        criteria_evaluated += 1
        total_weight += 7.5
        post_wm = (posting.get("work_mode") or infer_work_mode(title, loc, desc)).lower()
        if post_wm == pref_wm:
            earned_points += 7.5
            criteria_fully_verified += 1
            verified_matches.append("Work Mode")
            breakdown["work_mode"] = 7.5
            reasons.append(f"Work mode verified ({post_wm})")
        elif post_wm == "unknown":
            earned_points += 2.5
            unavailable_fields.append("Work Mode")
            breakdown["work_mode"] = 2.5
            reasons.append("Work mode unavailable in posting")
        else:
            breakdown["work_mode"] = 0.0
            reasons.append(f"Work mode '{post_wm}' differs from '{pref_wm}'")

    # 7. Employment type preference (weight: 7.5)
    pref_emp = (prefs.employment_type or "").strip().lower()
    if pref_emp:
        criteria_evaluated += 1
        total_weight += 7.5
        post_emp = (
            posting.get("employment_type")
            or normalize_employment_type(None, desc)
            or ""
        ).lower()
        if post_emp == pref_emp:
            earned_points += 7.5
            criteria_fully_verified += 1
            verified_matches.append("Employment Type")
            breakdown["employment_type"] = 7.5
            reasons.append(f"Employment type verified ({post_emp.replace('_', ' ')})")
        elif not post_emp:
            earned_points += 2.5
            unavailable_fields.append("Employment Type")
            breakdown["employment_type"] = 2.5
            reasons.append("Employment type unavailable in posting")
        else:
            breakdown["employment_type"] = 0.0
            reasons.append(f"Employment type '{post_emp}' differs from '{pref_emp}'")

    # 8. Optional Salary expectation (weight: 10)
    if prefs.expected_salary_min is not None or prefs.expected_salary_max is not None:
        criteria_evaluated += 1
        total_weight += 10.0
        s_min = posting.get("salary_min")
        s_max = posting.get("salary_max")
        s_cur = normalize_currency_code(posting.get("salary_currency"))
        s_per = (posting.get("salary_period") or "").lower()
        pref_cur = normalize_currency_code(prefs.preferred_currency)

        if s_min is None and s_max is None:
            pts = 2.0
            unavailable_fields.append("Salary")
            reasons.append("Salary not disclosed by employer")
        elif pref_cur and s_cur and pref_cur != s_cur:
            pts = 2.5
            reasons.append(f"Salary disclosed in {s_cur} (differs from {pref_cur})")
        elif s_per not in {"annual", "monthly", "hourly"}:
            pts = 2.5
            unavailable_fields.append("Salary Period")
            reasons.append("Salary period unknown")
        elif s_per != "annual":
            pts = 3.0
            reasons.append(f"Salary is {s_per} (cannot compare directly to annual target)")
        else:
            high = float(s_max if s_max is not None else s_min)
            low = float(s_min if s_min is not None else s_max)
            exp_min = float(prefs.expected_salary_min or 0.0)
            if high >= exp_min:
                pts = 10.0
                criteria_fully_verified += 1
                verified_matches.append("Salary")
                reasons.append(f"Disclosed annual salary meets expectation ({s_cur} {low:,.0f}-{high:,.0f})")
            elif high >= exp_min * 0.85:
                pts = 6.0
                reasons.append("Disclosed annual salary is within 15% of minimum target")
            else:
                pts = 1.5
                reasons.append("Disclosed annual salary is below target minimum")
        earned_points += pts
        breakdown["salary"] = pts

    if total_weight == 0:
        completeness = 40.0
        if comp:
            completeness += 15.0
        if posting.get("salary_min") or posting.get("salary_max"):
            completeness += 15.0
        if posting_skills:
            completeness += 10.0
        if posting.get("date_posted"):
            completeness += 5.0
        score = round(min(85.0, completeness), 1)
        reasons.append("Ranked by listing completeness (enter skills or preferences for personalized matching)")
    else:
        raw_score = round((earned_points / total_weight) * 100.0, 1)
        # Never assign 100% unless all evaluated criteria (>=2 when user adds preferences, or all verified without missing fields) are satisfied.
        if criteria_fully_verified < criteria_evaluated or unavailable_fields:
            score = min(raw_score, 95.0)
        elif criteria_evaluated == 1 and verified_matches == ["Location (City)"]:
            score = min(raw_score, 90.0)
        else:
            score = raw_score

    valid_url = sanitize_job_url(posting.get("job_url"))

    return {
        "title": title,
        "company": comp or "Undisclosed",
        "location": loc or "Unspecified",
        "source": posting.get("source") or "unknown",
        "sources": posting.get("sources") or [posting.get("source") or "unknown"],
        "job_url": valid_url,
        "salary_min": posting.get("salary_min"),
        "salary_max": posting.get("salary_max"),
        "salary_currency": posting.get("salary_currency"),
        "salary_period": posting.get("salary_period"),
        "work_mode": posting.get("work_mode") or infer_work_mode(title, loc, desc),
        "experience_level": posting.get("experience_level") or infer_experience_level(title, desc),
        "employment_type": posting.get("employment_type") or "unspecified",
        "date_posted": posting.get("date_posted"),
        "match_score": score,
        "criteria_evaluated": criteria_evaluated,
        "criteria_verified": f"{criteria_fully_verified}/{criteria_evaluated}" if criteria_evaluated else "0/0",
        "verified_matches": verified_matches,
        "unavailable_fields": unavailable_fields,
        "matched_skills": matched_req + matched_pref,
        "missing_skills": missing_req,
        "score_breakdown": breakdown,
        "explanation": "; ".join(reasons) if reasons else "Matches search criteria.",
    }


def recommend_jobs(
    postings: list[dict[str, Any]],
    prefs: CandidatePreferences,
    top_n: int = 15,
) -> dict[str, Any]:
    """Rank unique retrieved postings for the user with transparent explanations."""
    if not postings:
        return {
            "total_evaluated": 0,
            "recommendations": [],
            "disclaimer": RECOMMENDATION_DISCLAIMER,
        }

    scored = [score_posting_match(p, prefs) for p in postings]
    scored.sort(key=lambda r: (r["match_score"], bool(r.get("salary_min") or r.get("salary_max"))), reverse=True)
    return {
        "total_evaluated": len(postings),
        "recommendations": scored[:top_n],
        "disclaimer": RECOMMENDATION_DISCLAIMER,
    }
