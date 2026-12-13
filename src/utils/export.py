"""Multi-format export generators: CSV, PDF market report, and specialized Markdown reports."""

from __future__ import annotations

import csv
import io
from typing import Any

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from src.schemas import MarketBrief


def _pdf_safe(text: Any) -> str:
    """Sanitize Unicode characters for standard core PDF fonts (Helvetica)."""
    s = str(text or "")
    replacements = {
        "—": "-",
        "–": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "•": "*",
        "→": "->",
        "₹": "INR ",
        "€": "EUR ",
        "£": "GBP ",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    return s.encode("latin-1", errors="replace").decode("latin-1")


def export_postings_csv(
    unique_postings: list[dict[str, Any]],
    brief: dict[str, Any] | MarketBrief,
) -> str:
    """Export all unique job postings to CSV with search criteria and collection metadata."""
    b = MarketBrief.model_validate(brief) if isinstance(brief, dict) else brief
    buf = io.StringIO()
    writer = csv.writer(buf)

    # Metadata header rows for full traceability
    writer.writerow(["# Talent Market Scout Export", f"Role: {b.role}", f"Location: {b.location}", f"Collected At: {b.generated_at}"])
    writer.writerow(
        [
            "Title",
            "Company",
            "Location",
            "Salary Min",
            "Salary Max",
            "Currency",
            "Salary Period",
            "Experience Level",
            "Employment Type",
            "Work Mode",
            "Skills",
            "Primary Source",
            "All Sources",
            "Date Posted",
            "Application URL",
            "Description",
        ]
    )
    for p in unique_postings:
        srcs = p.get("sources") or [p.get("source") or "unknown"]
        writer.writerow(
            [
                p.get("title") or "",
                p.get("company") or "Undisclosed",
                p.get("location") or "Unspecified",
                p.get("salary_min") if p.get("salary_min") is not None else "",
                p.get("salary_max") if p.get("salary_max") is not None else "",
                p.get("salary_currency") or "",
                p.get("salary_period") or "",
                p.get("experience_level") or "Unspecified",
                p.get("employment_type") or "unspecified",
                p.get("work_mode") or "unknown",
                "; ".join(p.get("skills") or []),
                p.get("source") or "",
                "; ".join(srcs),
                p.get("date_posted") or "",
                p.get("job_url") or "",
                (p.get("description") or "")[:500],
            ]
        )
    return buf.getvalue()


def export_source_comparison_report(brief: dict[str, Any] | MarketBrief) -> str:
    """Generate a standalone Markdown Job-Source Comparison Report."""
    b = MarketBrief.model_validate(brief) if isinstance(brief, dict) else brief
    d = b.demand_summary
    lines = [
        f"# Job-Source Comparison Report: {b.role} - {b.location}",
        "",
        f"- **Data Collection Date:** {b.generated_at}",
        f"- **Original Query:** {b.run_notes.original_request}",
        f"- **Total Raw Postings Retrieved:** {d.postings_retrieved}",
        f"- **Unique Postings After Deduplication:** {d.unique_postings_analysed} ({d.duplicates_removed} duplicates removed)",
        "",
        "## Per-Source Breakdown",
        "| Source | Configured | Enabled | Status | Retrieved | Unique Contributed | Companies | Salary Disclosed | Median Salary | Average Salary | Latency (ms) |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if d.source_comparison:
        for row in d.source_comparison:
            cur = row.get("salary_currency") or ""
            med = f"{cur} {row['median_salary']:,.0f}" if row.get("median_salary") is not None else "Insufficient data"
            avg = f"{cur} {row['average_salary']:,.0f}" if row.get("average_salary") is not None else "Insufficient data"
            status_txt = row.get("status_label") or row.get("detailed_status") or row.get("status")
            lines.append(
                f"| {row.get('source')} | {'Yes' if row.get('configured', True) else 'No'} | "
                f"{'Yes' if row.get('enabled', True) else 'No'} | {status_txt} | {row.get('retrieved_count', 0)} | "
                f"{row.get('unique_contributed', 0)} | {row.get('unique_companies', 0)} | "
                f"{row.get('salary_disclosed_count', 0)} ({row.get('salary_disclosed_pct', 0.0)}%) | "
                f"{med} | {avg} | {row.get('latency_ms', 0)} |"
            )
    else:
        lines.append("| (none) | N/A | 0 | 0 | 0 | 0 | N/A | N/A | 0 |")
    lines.append("")
    if b.run_notes.errors:
        lines.append("## Source Warnings / Errors")
        for e in b.run_notes.errors:
            lines.append(f"- {e}")
        lines.append("")
    return "\n".join(lines)


def export_skills_demand_report(brief: dict[str, Any] | MarketBrief) -> str:
    """Generate a standalone Markdown Skills-Demand & Co-occurrence Report."""
    b = MarketBrief.model_validate(brief) if isinstance(brief, dict) else brief
    lines = [
        f"# Skills-Demand Report: {b.role} - {b.location}",
        "",
        f"- **Data Collection Date:** {b.generated_at}",
        f"- **Sample Size:** {b.demand_summary.unique_postings_analysed} unique postings",
        "",
        "## Top In-Demand Technical Skills",
    ]
    if b.top_skills:
        lines.extend(
            [
                "| Skill | Postings Mentioning | Share (%) | Required | Preferred | Unspecified |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for sk in b.top_skills:
            lines.append(
                f"| {sk.skill_name} | {sk.posting_count} | {sk.percentage_of_postings}% | "
                f"{sk.required_count} | {sk.preferred_count} | {sk.unspecified_count} |"
            )
    else:
        lines.append("Insufficient data: no canonical skills extracted from retrieved postings.")

    lines.extend(["", "## Skills Frequently Appearing Together"])
    if b.skill_cooccurrence:
        lines.extend(
            [
                "| Skill Pair | Co-occurrences | Share (%) | Sample Size |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for p in b.skill_cooccurrence:
            lines.append(
                f"| {p['pair']} | {p['cooccurrence_count']} | {p['percentage_of_postings']}% | {p['sample_size']} |"
            )
    else:
        lines.append("Insufficient co-occurrence data (need at least 2 postings sharing >=2 skills).")

    lines.extend(["", "## Historical Skill Trends"])
    ht = b.historical_trends or {}
    lines.append(f"- {ht.get('message', 'Insufficient historical data.')}")
    if ht.get("available") and ht.get("emerging_skills"):
        for tr in ht["emerging_skills"]:
            sign = "+" if tr["delta_pct"] > 0 else ""
            lines.append(f"  - {tr['skill']}: {tr['current_pct']}% (previous {tr['previous_pct']}%, {sign}{tr['delta_pct']} pp)")
    lines.append("")
    return "\n".join(lines)


def export_salary_analysis_report(brief: dict[str, Any] | MarketBrief) -> str:
    """Generate a standalone Markdown Salary Analysis Report."""
    b = MarketBrief.model_validate(brief) if isinstance(brief, dict) else brief
    s = b.salary_summary
    d = b.demand_summary
    lines = [
        f"# Salary Analysis Report: {b.role} - {b.location}",
        "",
        f"- **Data Collection Date:** {b.generated_at}",
        f"- **Unique Postings Analysed:** {d.unique_postings_analysed}",
        f"- **Postings With Disclosed Salary:** {s.disclosed_count} ({s.disclosed_percentage}%)",
        f"- **Comparable Sample Size:** {s.sample_size}",
        "",
    ]
    if s.sufficient_data:
        cur = s.currency or ""
        lines.extend(
            [
                f"## Comparable Compensation Summary ({cur} / {s.period})",
                "| Metric | Value |",
                "| --- | ---: |",
                f"| Minimum | {cur} {s.minimum:,.2f} |" if s.minimum is not None else "| Minimum | N/A |",
                f"| 25th Percentile | {cur} {s.percentile_25:,.2f} |" if s.percentile_25 is not None else "| 25th Percentile | N/A |",
                f"| Median | {cur} {s.median:,.2f} |" if s.median is not None else "| Median | N/A |",
                f"| Average | {cur} {s.average:,.2f} |" if s.average is not None else "| Average | N/A |",
                f"| 75th Percentile | {cur} {s.percentile_75:,.2f} |" if s.percentile_75 is not None else "| 75th Percentile | N/A |",
                f"| Maximum | {cur} {s.maximum:,.2f} |" if s.maximum is not None else "| Maximum | N/A |",
                f"| Middle 50% Range | {s.middle_50_range or 'N/A'} |",
                "",
            ]
        )
    else:
        lines.append("## Compensation Summary")
        lines.append("Insufficient data: fewer than 3 comparable disclosed non-predicted postings in one currency and period.")
        lines.append("")

    if s.conversion_notes:
        lines.append("## Methodology Notes")
        for note in s.conversion_notes:
            lines.append(f"- {note}")
        lines.append("")
    if s.exclusion_reasons:
        lines.append("## Excluded Salary Records")
        for r in s.exclusion_reasons:
            lines.append(f"- {r}")
        lines.append("")
    return "\n".join(lines)


def export_market_brief_pdf(
    brief: dict[str, Any] | MarketBrief,
    unique_postings: list[dict[str, Any]] | None = None,
) -> bytes:
    """Generate a clean, professional PDF Market Report using fpdf2."""
    b = MarketBrief.model_validate(brief) if isinstance(brief, dict) else brief
    d = b.demand_summary
    s = b.salary_summary

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Title Banner
    pdf.set_fill_color(15, 23, 42)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(
        0,
        12,
        _pdf_safe(f"Talent Market Report: {b.role} - {b.location}"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
        fill=True,
    )
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(
        0,
        7,
        _pdf_safe(f"Generated: {b.generated_at[:19].replace('T', ' ')} UTC  |  Query: {b.run_notes.original_request}"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
        fill=True,
    )
    pdf.ln(4)

    def _section(heading: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_text_color(15, 23, 42)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, _pdf_safe(heading), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_draw_color(203, 213, 225)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(2)
        pdf.set_text_color(30, 41, 59)
        pdf.set_font("Helvetica", "", 10)

    def _bullet(text: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 5.5, _pdf_safe(f"- {text}"))

    # 1. Executive Summary & Outlook
    _section("1. Executive Summary & Hiring Outlook")
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, 5.5, _pdf_safe(b.summary))
    pdf.ln(1)
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 10)
    pdf.multi_cell(pdf.epw, 5.5, _pdf_safe(f"Hiring Outlook: {b.hiring_outlook.outlook} - {b.hiring_outlook.reason}"))
    pdf.ln(3)

    # 2. Key Metrics & Demand
    _section("2. Demand, Volume & Distributions")
    _bullet(
        f"Retrieved: {d.postings_retrieved} | Unique Analysed: {d.unique_postings_analysed} | "
        f"Duplicates Removed: {d.duplicates_removed} | Unique Companies: {d.unique_companies_count}"
    )
    _bullet(f"Recency: {d.recent_postings_7d} in last 7d | {d.recent_postings_30d} in last 30d")
    if d.work_mode_distribution:
        _bullet("Work Modes: " + ", ".join(f"{k}: {v}" for k, v in d.work_mode_distribution.items()))
    if d.experience_distribution:
        _bullet("Experience Levels: " + ", ".join(f"{k}: {v}" for k, v in d.experience_distribution.items()))
    if d.employment_type_distribution:
        _bullet("Employment Types: " + ", ".join(f"{k}: {v}" for k, v in d.employment_type_distribution.items()))
    if d.source_comparison:
        _bullet(
            "Sources: "
            + ", ".join(
                f"{r.get('source')} ({r.get('status')}, unique={r.get('unique_contributed', 0)})"
                for r in d.source_comparison
            )
        )
    pdf.ln(2)

    # 3. Compensation
    _section("3. Compensation Analysis")
    _bullet(f"Salary Disclosure: {s.disclosed_count} of {d.unique_postings_analysed} postings ({s.disclosed_percentage}%)")
    if s.sufficient_data:
        cur = s.currency or ""
        _bullet(
            f"Currency/Period: {cur} ({s.period}) | Min: {cur} {s.minimum:,.0f} | "
            f"Median: {cur} {s.median:,.0f} | Avg: {cur} {(s.average or s.median):,.0f} | Max: {cur} {s.maximum:,.0f}"
        )
        _bullet(f"Middle 50% Range: {s.middle_50_range}")
    else:
        _bullet("Insufficient comparable salary disclosures to compute reliable benchmarks.")
    pdf.ln(2)

    # 4. Skills & Co-occurrence
    _section("4. Top Technical Skills & Co-occurrences")
    if b.top_skills:
        for sk in b.top_skills[:10]:
            _bullet(
                f"{sk.skill_name}: {sk.posting_count} postings ({sk.percentage_of_postings}%) "
                f"[Req: {sk.required_count}, Pref: {sk.preferred_count}]"
            )
    else:
        _bullet("No technical skills extracted.")
    if b.skill_cooccurrence:
        _bullet(
            "Top Skill Pairs: "
            + ", ".join(f"{p['pair']} ({p['cooccurrence_count']})" for p in b.skill_cooccurrence[:5])
        )
    pdf.ln(2)

    # 5. Top Hiring Employers
    _section("5. Top Hiring Employers")
    if d.top_employers:
        for emp in d.top_employers[:8]:
            _bullet(
                f"{emp.company}: {emp.posting_count} posting(s) | Locations: {', '.join(emp.locations[:2]) or 'N/A'}"
            )
    else:
        _bullet("No named employers found.")
    pdf.ln(2)

    # 6. Evidence-Backed Insights & AI Recommendations
    _section("6. Evidence-Backed Insights & AI Recommendations")
    for ins in b.insights:
        _bullet(f"[{ins.confidence} | {ins.supporting_postings_count} postings] {ins.finding} ({ins.evidence})")
    pdf.ln(1)
    rec = b.recommendations
    _bullet(f"AI Recommendation - Suggested Title: {rec.suggested_job_title}")
    _bullet(
        f"AI Recommendation - Salary Band: {rec.suggested_salary_band or 'Not recommended (insufficient data)'}"
    )
    if rec.top_skills_to_highlight:
        _bullet(f"AI Recommendation - Lead Skills: {', '.join(rec.top_skills_to_highlight)}")
    _bullet(f"Rationale (AI): {rec.rationale}")
    pdf.ln(2)

    # 7. Sample Listings
    if unique_postings:
        _section("7. Sample Retrieved Job Listings")
        for p in unique_postings[:10]:
            _bullet(
                f"{p.get('title') or 'Untitled'} | {p.get('company') or 'Undisclosed'} | "
                f"{p.get('location') or 'Unspecified'} | Source: {', '.join(p.get('sources') or [p.get('source') or ''])}"
            )

    return bytes(pdf.output())
