"""Markdown and JSON report generation with traceable numbered citations."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

from seek.models import ResearchReport, ResearchResponse


def render_markdown_report(report: ResearchReport) -> str:
    """Render a ResearchReport into the 12-section Markdown specification."""
    lines: list[str] = [
        f"# {report.title}",
        "",
        f"> **Report ID:** `{report.report_id}`  ",
        f"> **Depth Mode:** `{report.depth}`  ",
        f"> **Generated (UTC):** {report.generated_at}",
    ]

    if report.partial:
        lines.extend(
            [
                "",
                f"> **Partial Report Notice:** Execution stopped early ({report.partial_reason or 'budget limit reached'}). Completed findings are preserved below.",
            ]
        )

    lines.extend(
        [
            "",
            "## 1. Research Title",
            report.title,
            "",
            "## 2. Research Question",
            report.research_question,
            "",
            "## 3. Executive Summary",
            report.executive_summary,
            "",
            "## 4. Scope and Methodology",
            report.scope_and_methodology,
            "",
            "## 5. Research Findings",
        ]
    )

    if report.research_findings:
        for finding in report.research_findings:
            lines.append(f"- {finding}")
    else:
        lines.append("- Insufficient verified findings were collected within the current budget.")

    lines.extend(
        [
            "",
            "## 6. Detailed Analysis",
            report.detailed_analysis,
            "",
            "## 7. Evidence and Supporting Information",
        ]
    )

    if report.evidence_items:
        for item in report.evidence_items:
            cite = f"[{item.citation_id}]" if item.citation_id else "[unnumbered]"
            kind = "Direct Evidence" if item.evidence_type == "direct_evidence" else "Inference"
            lines.append(f"- **{kind}** {cite}: {item.claim}")
            lines.append(f"  - *Source passage:* \"{item.supporting_passage}\"")
            lines.append(f"  - *URL:* {item.source_url}")
    else:
        lines.append("No verified evidence passages were extracted.")

    lines.extend(["", "## 8. Source Comparisons"])
    if report.source_evaluations:
        lines.extend(
            [
                "| Source | Type | Relevance | Freshness | Publisher / Author | Limitations |",
                "|---|---|---|---|---|---|",
            ]
        )
        for ev in report.source_evaluations:
            safe_title = ev.title.replace("|", "\\|")[:60]
            safe_pub = ev.publisher_or_author.replace("|", "\\|")[:40]
            safe_fresh = ev.freshness.replace("|", "\\|")[:35]
            safe_lim = (ev.limitations_and_bias or "None noted").replace("|", "\\|")[:80]
            lines.append(
                f"| [{safe_title}]({ev.url}) | {ev.source_type} | {ev.relevance} | {safe_fresh} | {safe_pub} | {safe_lim} |"
            )
    else:
        lines.append("No sources were evaluated.")

    lines.extend(["", "## 9. Contradictions and Disagreements"])
    if report.contradictions:
        for idx, c in enumerate(report.contradictions, start=1):
            lines.append(f"### Contradiction {idx}: {c.topic} (`{c.disagreement_type}`)")
            lines.append(f"- **Position A:** {c.position_a} (Sources: {', '.join(c.sources_a) or 'N/A'})")
            lines.append(f"- **Position B:** {c.position_b} (Sources: {', '.join(c.sources_b) or 'N/A'})")
            lines.append(f"- **Analysis:** {c.analysis}")
    else:
        lines.append("No significant contradictions were detected across the retrieved sources.")

    lines.extend(["", "## 10. Limitations and Uncertainties"])
    if report.limitations_and_uncertainties:
        for lim in report.limitations_and_uncertainties:
            lines.append(f"- {lim}")
    else:
        lines.append("- No specific limitations recorded.")

    if report.unresolved_questions:
        lines.append("")
        lines.append("### Unresolved Questions")
        for uq in report.unresolved_questions:
            lines.append(f"- {uq}")

    lines.extend(
        [
            "",
            "## 11. Conclusions",
            report.conclusions,
            "",
            "## 12. References",
        ]
    )

    if report.references:
        for ref in report.references:
            meta_parts = [p for p in (ref.author, ref.published_date, ref.source_type) if p]
            meta_str = f" ({', '.join(meta_parts)})" if meta_parts else ""
            lines.append(f"{ref.index}. {ref.title}{meta_str} — {ref.url}")
    else:
        lines.append("No external references cited.")

    return "\n".join(lines) + "\n"


def save_report_files(
    report: ResearchReport,
    output_dir: str | Path = "reports",
) -> Tuple[Path, Path]:
    """Save both Markdown and structured JSON versions of a report locally."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    md_path = out_path / f"{report.report_id}.md"
    json_path = out_path / f"{report.report_id}.json"

    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return md_path, json_path


def to_legacy_response(report: ResearchReport, tools_used: list[str] | None = None) -> ResearchResponse:
    """Convert a ResearchReport into the legacy ResearchResponse model."""
    return ResearchResponse(
        topic=report.title,
        summary=report.executive_summary,
        sources=[ref.url for ref in report.references],
        tools_used=tools_used or ["seek_search", "seek_web_extractor", "seek_report_generator"],
    )
