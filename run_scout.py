"""CLI runner for executing live Talent Market Scout runs and saving sample artifacts."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command

from src.graph.workflow import build_scout_graph
from src.utils.export import (
    export_market_brief_pdf,
    export_postings_csv,
    export_salary_analysis_report,
    export_skills_demand_report,
    export_source_comparison_report,
)


def _get_interrupt(graph: Any, config: dict[str, Any], result: dict[str, Any]) -> Any:
    if "__interrupt__" in result and result["__interrupt__"]:
        first = result["__interrupt__"][0]
        return getattr(first, "value", first)
    snap = graph.get_state(config)
    if snap and snap.tasks:
        for task in snap.tasks:
            if getattr(task, "interrupts", None):
                return task.interrupts[0].value
    return None


def run_interactive_or_scripted(
    request_text: str,
    *,
    output_dir: Path | None = None,
    scripted_answers: list[str] | None = None,
    currency: str | None = None,
    sources: list[str] | None = None,
    export_all: bool = False,
) -> dict[str, Any]:
    """Run the LangGraph Talent Market Scout workflow end-to-end."""
    graph = build_scout_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    print(f"[Scout] Starting run on thread_id={thread_id}")
    print(f"[Scout] Request: {request_text!r}")

    initial_state: dict[str, Any] = {
        "user_request": request_text,
        "currency": currency,
    }
    if sources:
        initial_state["enabled_sources"] = sources

    result = graph.invoke(
        initial_state,
        config=config,
    )

    qa_records: list[tuple[str, str]] = []
    payload = _get_interrupt(graph, config, result)

    while payload is not None:
        ptype = payload.get("type")
        if ptype == "clarification_needed":
            questions = payload.get("questions") or []
            print("\n[Scout] Clarification required (graph paused via interrupt()):")
            answers: dict[str, str] = {}
            for idx, q in enumerate(questions):
                if scripted_answers is not None:
                    ans = scripted_answers[idx] if idx < len(scripted_answers) else ""
                    print(f"  Q{idx + 1}: {q}\n  A{idx + 1} (scripted): {ans}")
                else:
                    print(f"  Q{idx + 1}: {q}")
                    ans = input("  Your answer: ").strip()
                answers[q] = ans
                qa_records.append((q, ans))
            result = graph.invoke(Command(resume=answers), config=config)
        elif ptype == "approve_search_plan":
            print("\n[Scout] Approving search plan...")
            result = graph.invoke(Command(resume={}), config=config)
        else:
            raise RuntimeError(f"Unsupported interrupt type: {ptype}")

        payload = _get_interrupt(graph, config, result)

    brief = result.get("market_brief")
    markdown = result.get("market_brief_markdown") or ""

    if output_dir and brief:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "market_brief.json").write_text(
            json.dumps(brief, indent=2), encoding="utf-8"
        )
        (output_dir / "market_brief.md").write_text(markdown, encoding="utf-8")

        qa_lines = [
            "# Clarification Questions & Answers",
            "",
            f"- **Original Request:** {request_text}",
            f"- **Thread ID:** `{thread_id}`",
            "",
        ]
        if qa_records:
            qa_lines.append("## Questions Asked During Pause")
            for idx, (q, a) in enumerate(qa_records, start=1):
                qa_lines.append(f"{idx}. **Q:** {q}")
                qa_lines.append(f"   - **A:** {a}")
        else:
            qa_lines.append("## Clarification")
            qa_lines.append("Skipped — request was judged sufficiently clear.")
        (output_dir / "questions_and_answers.md").write_text(
            "\n".join(qa_lines) + "\n", encoding="utf-8"
        )
        if export_all:
            unique = result.get("unique_job_postings") or []
            (output_dir / "job_postings.csv").write_text(
                export_postings_csv(unique, brief), encoding="utf-8"
            )
            (output_dir / "market_report.pdf").write_bytes(
                export_market_brief_pdf(brief, unique)
            )
            (output_dir / "source_comparison_report.md").write_text(
                export_source_comparison_report(brief), encoding="utf-8"
            )
            (output_dir / "skills_demand_report.md").write_text(
                export_skills_demand_report(brief), encoding="utf-8"
            )
            (output_dir / "salary_analysis_report.md").write_text(
                export_salary_analysis_report(brief), encoding="utf-8"
            )
        print(f"[Scout] Saved outputs to {output_dir}")

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Talent Market Scout Agent from CLI.")
    parser.add_argument("request", help="Hiring request, e.g. 'Data Analyst, Bangalore'")
    parser.add_argument("--out", help="Output directory for JSON/Markdown/Q&A files")
    parser.add_argument(
        "--answer",
        action="append",
        dest="answers",
        help="Scripted clarification answer (repeat for multiple questions)",
    )
    parser.add_argument("--currency", help="Optional preferred currency (e.g. USD, INR)")
    parser.add_argument(
        "--source",
        action="append",
        dest="sources",
        help="Optional job source to query (repeat for multiple: adzuna, jooble, theirstack, arbeitnow, remotive)",
    )
    parser.add_argument(
        "--export-all",
        action="store_true",
        help="Also export CSV, PDF, source comparison, skills demand, and salary analysis reports",
    )
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else None
    result = run_interactive_or_scripted(
        args.request,
        output_dir=out_path,
        scripted_answers=args.answers,
        currency=args.currency,
        sources=args.sources,
        export_all=args.export_all,
    )
    brief = result.get("market_brief")
    if not brief:
        print("[Scout] Failed to produce market brief.", file=sys.stderr)
        return 1
    print("\n" + (result.get("market_brief_markdown") or ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
