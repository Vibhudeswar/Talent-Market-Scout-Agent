"""Markdown rendering for validated MarketBrief objects."""

from __future__ import annotations

from src.schemas import MarketBrief


def _fmt_num(val: float | None, currency: str | None) -> str:
    if val is None:
        return "N/A"
    prefix = f"{currency} " if currency else ""
    if val >= 1000:
        return f"{prefix}{val:,.0f}"
    return f"{prefix}{val:,.2f}"


def render_market_brief_markdown(brief: MarketBrief) -> str:
    """Format a validated MarketBrief Pydantic model into clean, readable Markdown."""
    lines: list[str] = []
    lines.append(f"# Talent Market Brief: {brief.role} — {brief.location}")
    lines.append("")
    lines.append(f"*Generated at: {brief.generated_at}*")
    if brief.search_criteria:
        sc = brief.search_criteria
        parts = [f"Role: `{sc.get('role') or brief.role}`", f"Location: `{sc.get('location') or brief.location}`"]
        if sc.get("seniority"):
            parts.append(f"Experience: `{sc['seniority']}`")
        if sc.get("employment_type"):
            parts.append(f"Employment: `{sc['employment_type']}`")
        if sc.get("work_mode"):
            parts.append(f"Work Mode: `{sc['work_mode']}`")
        if sc.get("required_skills"):
            parts.append(f"Required Skills: `{', '.join(sc['required_skills'])}`")
        if sc.get("company_filter"):
            parts.append(f"Company: `{sc['company_filter']}`")
        lines.append("*Search Criteria:* " + " | ".join(parts))
    lines.append("")

    # 1. Summary
    lines.append("## Summary")
    lines.append(brief.summary.strip())
    lines.append("")

    # 2. Hiring Outlook
    lines.append("## Hiring Outlook")
    basis = getattr(brief.hiring_outlook, "assessment_basis", "indicative")
    lines.append(f"**{brief.hiring_outlook.outlook}** ({basis}) — {brief.hiring_outlook.reason}")
    lines.append("")

    # 3. Demand & Volume
    d = brief.demand_summary
    lines.append("## Demand & Volume")
    api_total_str = (
        f"{d.api_total_reported:,} (un-deduplicated sum of API index totals)"
        if d.api_total_reported is not None
        else "Not reported by API"
    )
    lines.append(f"- **API-reported index totals:** {api_total_str}")
    if d.api_totals_by_source:
        lines.append(
            "  - *By source:* " + ", ".join(f"{k}: {v:,}" for k, v in d.api_totals_by_source.items())
        )
    lines.append(f"- **Actual raw postings retrieved:** {d.postings_retrieved}")
    lines.append(f"- **Valid normalized postings:** {d.valid_postings_count or d.postings_retrieved} (rejected: {d.rejected_postings_count})")
    lines.append(f"- **Unique postings retained & used for analysis:** {d.unique_postings_analysed}")
    lines.append(f"- **Duplicates removed:** {d.duplicates_removed}")
    if d.location_classification:
        lines.append(
            "- **Location Classification:** "
            + ", ".join(f"{k} ({v})" for k, v in d.location_classification.items())
        )
    lines.append(
        f"- **Recency:** {d.recent_postings_7d} posted in last 7 days | "
        f"{d.recent_postings_30d} in last 30 days | "
        f"{d.unknown_date_count} with unknown date"
    )
    if d.location_distribution:
        lines.append("- **Top Locations:** " + ", ".join(f"{k} ({v})" for k, v in list(d.location_distribution.items())[:6]))
    if d.category_distribution:
        lines.append("- **Job Categories:** " + ", ".join(f"{k} ({v})" for k, v in list(d.category_distribution.items())[:6]))
    if d.work_mode_distribution:
        lines.append("- **Work Mode Distribution:** " + ", ".join(f"{k} ({v})" for k, v in d.work_mode_distribution.items()))
    if d.experience_distribution:
        lines.append("- **Experience Distribution:** " + ", ".join(f"{k} ({v})" for k, v in d.experience_distribution.items()))
    if d.employment_type_distribution:
        lines.append("- **Employment Type Distribution:** " + ", ".join(f"{k} ({v})" for k, v in d.employment_type_distribution.items()))
    if d.source_distribution:
        lines.append("- **Job Source Contribution:** " + ", ".join(f"{k} ({v})" for k, v in d.source_distribution.items()))
    if d.source_comparison:
        lines.append("")
        lines.append("### Job Source Comparison")
        lines.append("| Source | Configured | Enabled | Status | Retrieved | Unique Contributed | Companies | Salary Disclosed |")
        lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: |")
        for sc_row in d.source_comparison:
            status_txt = sc_row.get("status_label") or sc_row.get("detailed_status") or sc_row.get("status")
            lines.append(
                f"| {sc_row.get('source')} | {'Yes' if sc_row.get('configured', True) else 'No'} | "
                f"{'Yes' if sc_row.get('enabled', True) else 'No'} | {status_txt} | "
                f"{sc_row.get('retrieved_count', 0)} | {sc_row.get('unique_contributed', 0)} | "
                f"{sc_row.get('unique_companies', 0)} | "
                f"{sc_row.get('salary_disclosed_count', 0)} ({sc_row.get('salary_disclosed_pct', 0.0)}%) |"
            )
    if d.top_employers:
        lines.append("")
        lines.append("### Top Hiring Employers")
        lines.append("| Employer | Postings | Locations | Sample Titles | Sample Source |")
        lines.append("| --- | ---: | --- | --- | --- |")
        for emp in d.top_employers:
            sample_link = (
                f"[View posting]({emp.sample_urls[0]})" if emp.sample_urls else "N/A"
            )
            locs_str = ", ".join(emp.locations[:3]) if emp.locations else "N/A"
            titles_str = ", ".join(emp.job_titles[:2]) if emp.job_titles else "N/A"
            lines.append(f"| {emp.company} | {emp.posting_count} | {locs_str} | {titles_str} | {sample_link} |")
    if d.undisclosed_company_count:
        lines.append(
            f"- *Note: {d.undisclosed_company_count} posting(s) did not disclose an employer name.*"
        )
    lines.append("")

    # 4. Compensation Analysis
    s = brief.salary_summary
    lines.append("## Compensation Analysis")
    lines.append(
        f"- **Pay disclosure rate:** {s.disclosed_count} of {d.unique_postings_analysed} "
        f"analysed postings ({s.disclosed_percentage}%)"
    )
    if s.sufficient_data:
        lines.append(f"- **Sample Size (Comparable Postings):** {s.sample_size}")
        lines.append(f"- **Currency & Period:** {s.currency} ({s.period})")
        lines.append(f"- **Minimum:** {_fmt_num(s.minimum, s.currency)}")
        lines.append(f"- **25th Percentile:** {_fmt_num(s.percentile_25, s.currency)}")
        lines.append(f"- **Median:** {_fmt_num(s.median, s.currency)}")
        if s.average is not None:
            lines.append(f"- **Average:** {_fmt_num(s.average, s.currency)}")
        lines.append(f"- **75th Percentile:** {_fmt_num(s.percentile_75, s.currency)}")
        lines.append(f"- **Maximum:** {_fmt_num(s.maximum, s.currency)}")
        lines.append(f"- **Middle 50% Range:** {s.middle_50_range}")
    else:
        lines.append("- **Salary Range:** Insufficient comparable disclosed salary data.")
    for note in s.conversion_notes:
        lines.append(f"- *{note}*")
    for reason in s.exclusion_reasons:
        lines.append(f"- *Exclusion:* {reason}")
    lines.append("")

    # 5. Top Extracted Skills
    lines.append("## Top Requested Skills (Extracted from Unique Postings)")
    if brief.top_skills:
        lines.append("| Skill | Postings Mentioning | Share | Required | Preferred | Mentioned Tech | Title Keyword |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for sk in brief.top_skills:
            lines.append(
                f"| {sk.skill_name} | {sk.posting_count} | {sk.percentage_of_postings}% | "
                f"{sk.required_count} | {sk.preferred_count} | {sk.mentioned_count} | {sk.title_keyword_count} |"
            )
    else:
        lines.append("No technical skills could be extracted from the available job descriptions.")
    if brief.skill_cooccurrence:
        lines.append("")
        lines.append("### Skills Frequently Appearing Together")
        lines.append("| Skill Pair | Co-occurring Postings | Share of Analysed Postings |")
        lines.append("| --- | ---: | ---: |")
        for pair in brief.skill_cooccurrence:
            lines.append(
                f"| {pair['pair']} | {pair['cooccurrence_count']} | {pair['percentage_of_postings']}% |"
            )
    if brief.historical_trends:
        ht = brief.historical_trends
        lines.append("")
        lines.append("### Historical Skill Trends")
        lines.append(f"- {ht.get('message', 'Insufficient historical data.')}")
        if ht.get("available") and ht.get("emerging_skills"):
            for tr in ht["emerging_skills"][:6]:
                sign = "+" if tr["delta_pct"] > 0 else ""
                lines.append(
                    f"  - **{tr['skill']}**: {tr['current_pct']}% (was {tr['previous_pct']}%, {sign}{tr['delta_pct']} pp)"
                )
    lines.append("")

    # 6. Insights
    lines.append("## Key Insights")
    for idx, ins in enumerate(brief.insights, start=1):
        lines.append(
            f"{idx}. **[{ins.confidence} Confidence | {ins.supporting_postings_count} postings]** "
            f"{ins.finding}"
        )
        lines.append(f"   - *Evidence:* {ins.evidence}")
        if ins.source_urls:
            links = ", ".join(f"[Source {i + 1}]({u})" for i, u in enumerate(ins.source_urls[:3]))
            lines.append(f"   - *Sources:* {links}")
    lines.append("")

    # 7. Recommendations
    rec = brief.recommendations
    lines.append("## Recommendations for Job Description")
    lines.append(f"- **Suggested Job Title:** {rec.suggested_job_title}")
    if rec.salary_band_supported and rec.suggested_salary_band:
        lines.append(f"- **Suggested Salary Band:** {rec.suggested_salary_band}")
    else:
        lines.append(
            "- **Suggested Salary Band:** Not recommended — insufficient comparable salary data."
        )
    if rec.top_skills_to_highlight:
        lines.append(
            f"- **Top Skills to Lead With:** {', '.join(rec.top_skills_to_highlight)}"
        )
    lines.append(f"- **Rationale:** {rec.rationale}")
    lines.append("")

    # 8. Run Notes & Audit Trail
    rn = brief.run_notes
    lines.append("## Run Notes & Methodology")
    lines.append(f"- **Original Request:** {rn.original_request}")
    if rn.clarification_questions:
        lines.append("- **Clarification Questions & Answers:**")
        for q in rn.clarification_questions:
            ans = rn.clarification_answers.get(q, "(No answer recorded)")
            lines.append(f"  - Q: {q} → A: {ans}")
    else:
        lines.append("- **Clarification:** Skipped (request was sufficiently clear).")
    if rn.search_queries:
        lines.append("- **Search Queries Executed:** " + "; ".join(rn.search_queries))
    lines.append(f"- **Search Attempts:** {rn.search_attempts}")
    lines.append(f"- **Postings Retrieved:** {rn.postings_retrieved}")
    lines.append(f"- **Unique Postings Analysed:** {rn.unique_postings_analysed}")
    lines.append(f"- **Duplicates Removed:** {rn.duplicates_removed}")
    lines.append(f"- **Confidence Thresholds:** {rn.confidence_thresholds_used}")
    if rn.assumptions:
        lines.append("- **Assumptions:** " + "; ".join(rn.assumptions))
    if rn.missing_data:
        lines.append("- **Missing Data:** " + "; ".join(rn.missing_data))
    if rn.api_limitations:
        lines.append("- **API Limitations:** " + "; ".join(rn.api_limitations))
    if rn.errors:
        lines.append("- **Errors / Warnings:** " + "; ".join(rn.errors))
    if rn.audit_log:
        lines.append("")
        lines.append("### Execution Audit Log")
        for entry in rn.audit_log:
            lines.append(f"- {entry}")
    lines.append("")

    # 9. Evidence URLs
    if brief.evidence_urls:
        lines.append("## Evidence Source URLs (Sample)")
        for url in brief.evidence_urls[:20]:
            lines.append(f"- {url}")
        lines.append("")

    return "\n".join(lines)
