"""Tests for skill extraction, variant normalization, and once-per-posting counting."""

from src.utils.skills import analyze_skills


def test_skills_counted_once_per_posting_and_variants_normalized():
    postings = [
        {
            "title": "Senior Data Analyst",
            "description": (
                "Must know Postgres, PostgreSQL, and SQL. SQL is used daily. "
                "Experience with JS and PyTorch / py-torch is a plus."
            ),
        },
        {
            "title": "BI Analyst",
            "description": "Strong PostgreSQL, PowerBI, and Python skills. Python scripting required.",
        },
        {
            "title": "Backend Engineer",
            "description": "Work with JavaScript, Kubernetes (k8s), and C++. No R experience needed? Wait: R programming.",
        },
    ]

    results = analyze_skills(postings, top_n=15)
    by_name = {s.skill_name: s for s in results}

    # PostgreSQL appeared in posting 1 (twice) and posting 2 (once) -> total 2 postings (66.7%)
    assert by_name["PostgreSQL"].posting_count == 2
    assert by_name["PostgreSQL"].percentage_of_postings == 66.7

    # SQL appeared twice in posting 1 -> count 1
    assert by_name["SQL"].posting_count == 1

    # JavaScript normalized from 'JS' (posting 1) and 'JavaScript' (posting 3) -> 2
    assert by_name["JavaScript"].posting_count == 2

    # PyTorch normalized from 'PyTorch / py-torch' -> count 1
    assert by_name["PyTorch"].posting_count == 1

    # Power BI, Kubernetes, C++, Python
    assert by_name["Power BI"].posting_count == 1
    assert by_name["Kubernetes"].posting_count == 1
    assert by_name["C++"].posting_count == 1
    assert by_name["Python"].posting_count == 1
    assert all(s.source_type == "extracted" for s in results)


def test_required_vs_preferred_skills_counted_once_per_posting():
    postings = [
        {
            "title": "Data Analyst",
            "description": (
                "Required: SQL, Python, and SQL queries. "
                "Preferred: Tableau and dbt. Nice to have: Python."
            ),
        },
        {
            "title": "Analytics Engineer",
            "description": "Must have: SQL and dbt. Bonus: Tableau.",
        },
    ]
    results = analyze_skills(postings, top_n=10)
    by_name = {s.skill_name: s for s in results}

    # SQL appears in Required in both postings (never double counted)
    assert by_name["SQL"].posting_count == 2
    assert by_name["SQL"].required_count == 2
    assert by_name["SQL"].preferred_count == 0

    # Python appears in both Required and Nice-to-have in posting 1 -> counted once as required
    assert by_name["Python"].posting_count == 1
    assert by_name["Python"].required_count == 1
    assert by_name["Python"].preferred_count == 0

    # Tableau appears in Preferred/Bonus in both postings
    assert by_name["Tableau"].posting_count == 2
    assert by_name["Tableau"].preferred_count == 2

    # dbt appears in Preferred in posting 1 and Required in posting 2
    assert by_name["dbt"].posting_count == 2
    assert by_name["dbt"].required_count == 1
    assert by_name["dbt"].preferred_count == 1

