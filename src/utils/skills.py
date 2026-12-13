"""Deterministic skill extraction, variant normalization, and once-per-posting counting."""

from __future__ import annotations

import re
from collections import Counter
from itertools import combinations
from typing import Any

from src.schemas import SkillSummary

# Mapping of canonical skill name -> regex pattern variants.
# Patterns use lookarounds instead of plain \b where symbols (+, #, .) appear.
_SKILL_PATTERNS: dict[str, list[str]] = {
    "Python": [r"python", r"python3"],
    "SQL": [r"sql", r"t-sql", r"tsql", r"pl/sql", r"plsql"],
    "PostgreSQL": [r"postgres", r"postgresql"],
    "MySQL": [r"mysql"],
    "Excel": [r"microsoft\s+excel", r"ms\s+excel", r"excel"],
    "Tableau": [r"tableau"],
    "Power BI": [r"power\s*bi", r"powerbi"],
    "Looker": [r"looker"],
    "R": [r"r\s+programming", r"rstudio", r"(?:^|[\s,;/(\[])r(?:$|[\s,;.)/\]:])"],
    "JavaScript": [r"javascript", r"(?:^|[\s,;/(\[])js(?:$|[\s,;.)/\]:])"],
    "TypeScript": [r"typescript", r"(?:^|[\s,;/(\[])ts(?:$|[\s,;.)/\]:])"],
    "React": [r"react(?:\.js|js)?"],
    "Node.js": [r"node(?:\.js|js)"],
    "Java": [r"java(?!script)"],
    "C++": [r"c\+\+"],
    "C#": [r"c#"],
    "Go": [r"golang", r"go\s+language"],
    "AWS": [r"aws", r"amazon\s+web\s+services"],
    "Azure": [r"azure", r"microsoft\s+azure"],
    "Google Cloud": [r"gcp", r"google\s+cloud(?:\s+platform)?"],
    "Docker": [r"docker"],
    "Kubernetes": [r"kubernetes", r"k8s"],
    "Terraform": [r"terraform"],
    "CI/CD": [r"ci/cd", r"ci-cd", r"continuous\s+integration"],
    "Git": [r"git(?:hub|lab)?"],
    "Snowflake": [r"snowflake"],
    "Databricks": [r"databricks"],
    "dbt": [r"dbt"],
    "Apache Spark": [r"pyspark", r"apache\s+spark", r"spark"],
    "Apache Airflow": [r"airflow", r"apache\s+airflow"],
    "Kafka": [r"kafka", r"apache\s+kafka"],
    "Pandas": [r"pandas"],
    "NumPy": [r"numpy"],
    "scikit-learn": [r"scikit-learn", r"sklearn"],
    "PyTorch": [r"pytorch", r"py-torch", r"py\s+torch"],
    "TensorFlow": [r"tensorflow", r"tensor\s+flow"],
    "LangChain": [r"langchain"],
    "LangGraph": [r"langgraph"],
    "Machine Learning": [r"machine\s+learning", r"(?:^|[\s,;/(\[])ml(?:$|[\s,;.)/\]:])"],
    "Deep Learning": [r"deep\s+learning"],
    "NLP": [r"natural\s+language\s+processing", r"(?:^|[\s,;/(\[])nlp(?:$|[\s,;.)/\]:])"],
    "LLMs": [r"large\s+language\s+models?", r"llms?"],
    "ETL / ELT": [r"etl", r"elt", r"data\s+pipelines?"],
    "Data Modeling": [r"data\s+model(?:ing|ling)"],
    "Data Visualization": [r"data\s+visualization", r"data\s+visualisation"],
    "A/B Testing": [r"a/b\s+testing", r"ab\s+testing", r"experimentation"],
    "Statistics": [r"statistics", r"statistical\s+analysis"],
    "REST APIs": [r"rest\s*apis?", r"restful"],
    "GraphQL": [r"graphql"],
    "FastAPI": [r"fastapi"],
    "Django": [r"django"],
    "Linux": [r"linux"],
    "Jira": [r"jira"],
    "Agile / Scrum": [r"agile", r"scrum"],
    "Communication": [r"stakeholder\s+management", r"communication\s+skills"],
}

# Precompile regexes for fast, deterministic matching.
_COMPILED_PATTERNS: dict[str, re.Pattern[str]] = {}
for _canonical, _variants in _SKILL_PATTERNS.items():
    wrapped = []
    for pat in _variants:
        # Patterns with explicit boundary lookarounds shouldn't get double \b.
        if pat.startswith("(?:^"):
            wrapped.append(pat)
        else:
            wrapped.append(rf"(?<![a-z0-9_]){pat}(?![a-z0-9_])")
    _COMPILED_PATTERNS[_canonical] = re.compile("|".join(wrapped), flags=re.IGNORECASE)


_PREFERRED_SECTION_RE = re.compile(
    r"(?:preferred(?:\s+qualifications|\s+skills)?|nice\s+to\s+have|good\s+to\s+have|bonus(?:\s+points?|\s+skills?)?|pluses?)\s*[:\-]",
    flags=re.IGNORECASE,
)
_REQUIRED_SECTION_RE = re.compile(
    r"(?:required(?:\s+qualifications|\s+skills)?|requirements|must\s+have|essential(?:\s+skills)?|minimum\s+qualifications)\s*[:\-]",
    flags=re.IGNORECASE,
)


def extract_skills_from_text(text: str) -> set[str]:
    """Return the set of canonical skills mentioned at least once in text."""
    if not text:
        return set()
    found: set[str] = set()
    for canonical, regex in _COMPILED_PATTERNS.items():
        if regex.search(text):
            found.add(canonical)
    return found


_SKILL_CATEGORIES: dict[str, str] = {
    "Communication": "soft",
    "Agile / Scrum": "methodology",
}


def _extract_categorized_skills(text: str, title: str = "") -> tuple[dict[str, str], set[str]]:
    """Extract each skill once per posting, separating required/preferred/mentioned vs title keywords."""
    title_skills = extract_skills_from_text(title)
    if not text:
        return ({sk: "title_keyword" for sk in title_skills}, title_skills)

    boundaries: list[tuple[int, str]] = []
    for m in _REQUIRED_SECTION_RE.finditer(text):
        boundaries.append((m.start(), "required"))
    for m in _PREFERRED_SECTION_RE.finditer(text):
        boundaries.append((m.start(), "preferred"))

    classified: dict[str, str] = {}
    if not boundaries:
        for sk in extract_skills_from_text(text):
            classified[sk] = "mentioned"
    else:
        boundaries.sort(key=lambda x: x[0])
        if boundaries[0][0] > 0:
            for sk in extract_skills_from_text(text[: boundaries[0][0]]):
                classified[sk] = "mentioned"

        for idx, (start_pos, label) in enumerate(boundaries):
            end_pos = boundaries[idx + 1][0] if idx + 1 < len(boundaries) else len(text)
            segment = text[start_pos:end_pos]
            for sk in extract_skills_from_text(segment):
                # Do not count generic soft skills as required technical skills
                if label == "required" and _SKILL_CATEGORIES.get(sk) == "soft":
                    classified.setdefault(sk, "mentioned")
                    continue
                # Precedence: required > preferred > mentioned, counted once per posting.
                existing = classified.get(sk)
                if existing == "required":
                    continue
                if label == "required" or existing in (None, "mentioned"):
                    classified[sk] = label

    for sk in title_skills:
        classified.setdefault(sk, "title_keyword")

    return classified, title_skills


def analyze_skills(
    postings: list[dict[str, Any]],
    top_n: int = 15,
) -> list[SkillSummary]:
    """Count each canonical skill at most once per unique posting across all analysed postings."""
    total_postings = len(postings)
    if total_postings == 0:
        return []

    counts: Counter[str] = Counter()
    req_counts: Counter[str] = Counter()
    pref_counts: Counter[str] = Counter()
    mentioned_counts: Counter[str] = Counter()
    title_counts: Counter[str] = Counter()

    for posting in postings:
        title_text = posting.get("title") or ""
        desc_text = posting.get("description") or ""
        posting_skills, title_skills = _extract_categorized_skills(desc_text, title=title_text)
        for skill, bucket in posting_skills.items():
            counts[skill] += 1
            if bucket == "required":
                req_counts[skill] += 1
            elif bucket == "preferred":
                pref_counts[skill] += 1
            elif bucket == "mentioned":
                mentioned_counts[skill] += 1
            if skill in title_skills:
                title_counts[skill] += 1

    summaries: list[SkillSummary] = []
    for skill, count in counts.most_common(top_n):
        pct = round((count / total_postings) * 100.0, 1)
        summaries.append(
            SkillSummary(
                skill_name=skill,
                posting_count=count,
                percentage_of_postings=pct,
                required_count=req_counts[skill],
                preferred_count=pref_counts[skill],
                mentioned_count=mentioned_counts[skill],
                title_keyword_count=title_counts[skill],
                unspecified_count=mentioned_counts[skill],
                skill_category=_SKILL_CATEGORIES.get(skill, "technical"),  # type: ignore[arg-type]
                source_type="extracted",
            )
        )
    return summaries


def compute_skill_cooccurrence(
    postings: list[dict[str, Any]],
    top_n: int = 12,
    min_cooccurrence: int = 2,
) -> list[dict[str, Any]]:
    """Compute pairs of canonical skills that frequently appear together in the same posting."""
    total = len(postings)
    if total < 2:
        return []

    pair_counts: Counter[tuple[str, str]] = Counter()
    for posting in postings:
        combined_text = f"{posting.get('title') or ''} {posting.get('description') or ''}"
        found = sorted(extract_skills_from_text(combined_text))
        if len(found) < 2:
            continue
        for a, b in combinations(found, 2):
            pair_counts[(a, b)] += 1

    results: list[dict[str, Any]] = []
    for (a, b), count in pair_counts.most_common(top_n):
        if count < min_cooccurrence:
            continue
        results.append(
            {
                "skill_a": a,
                "skill_b": b,
                "pair": f"{a} + {b}",
                "cooccurrence_count": count,
                "percentage_of_postings": round((count / total) * 100.0, 1),
                "sample_size": total,
            }
        )
    return results
