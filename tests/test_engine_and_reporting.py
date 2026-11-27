"""End-to-end engine tests (mocked LLM & search), contradiction detection, reporting, and CLI."""

from __future__ import annotations

import json
from types import SimpleNamespace

from main import main as cli_main
from seek.config import DepthMode, build_config
from seek.engine import SeekEngine
from seek.extractor import SafeWebExtractor
from seek.memory import ResearchMemory
from seek.models import ExtractedSource, SearchResult
from seek.reporting import render_markdown_report
from seek.search import MultiSourceSearcher
from tools import save_to_txt


class _MultiIterProvider:
    name = "mock_search"

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        if "benchmark" in query.lower():
            return [
                SearchResult(
                    title="Independent Benchmark",
                    url="https://bench.example.org/2026",
                    snippet="Shows 15% overhead",
                    provider=self.name,
                    domain="bench.example.org",
                    rank=1,
                )
            ]
        return [
            SearchResult(
                title="Vendor Release Notes",
                url="https://docs.python.org/release",
                snippet="Claims near-zero overhead",
                provider=self.name,
                domain="docs.python.org",
                rank=1,
            )
        ]


class _MockExtractor(SafeWebExtractor):
    def fetch_and_extract(self, url: str) -> ExtractedSource:
        if "bench.example.org" in url:
            return ExtractedSource(
                url=url,
                canonical_url=url,
                title="Independent Benchmark",
                domain="bench.example.org",
                published_date="2026-03-01",
                content="Independent tests measured ~15% single-thread overhead.",
                content_length=55,
            )
        return ExtractedSource(
            url=url,
            canonical_url=url,
            title="Vendor Release Notes",
            domain="docs.python.org",
            published_date="2026-01-15",
            content="Release notes state overhead is negligible in most workloads.",
            content_length=62,
        )


class _ScriptedLLM:
    def __init__(self) -> None:
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        sys_text = messages[0].content
        if "research planner" in sys_text.lower():
            data = {
                "intent": "Compare overhead claims",
                "complexity": "moderate",
                "subtasks": [
                    {
                        "id": "st-1",
                        "question": "Check official release notes",
                        "search_queries": ["python release notes"],
                        "evidence_needed": "Official statements",
                    }
                ],
                "rationale": "Start with official docs then verify.",
            }
        elif "evidence extraction" in sys_text.lower():
            human_text = messages[1].content
            if "bench.example.org" in human_text:
                data = {
                    "evidence_items": [
                        {
                            "claim": "Independent benchmarks observed ~15% single-thread overhead.",
                            "evidence_type": "direct_evidence",
                            "supporting_passage": "Independent tests measured ~15% single-thread overhead.",
                            "source_url": "https://bench.example.org/2026",
                            "source_title": "Independent Benchmark",
                        }
                    ],
                    "source_evaluations": [],
                    "information_gaps": [],
                    "follow_up_queries": [],
                }
            else:
                data = {
                    "evidence_items": [
                        {
                            "claim": "Official release notes describe overhead as negligible.",
                            "evidence_type": "direct_evidence",
                            "supporting_passage": "Release notes state overhead is negligible in most workloads.",
                            "source_url": "https://docs.python.org/release",
                            "source_title": "Vendor Release Notes",
                        }
                    ],
                    "source_evaluations": [],
                    "information_gaps": ["Need independent benchmark data"],
                    "follow_up_queries": ["independent benchmark overhead"],
                }
        else:
            data = {
                "title": "Analysis of Overhead Claims",
                "executive_summary": "Sources disagree on single-thread overhead [1][2].",
                "research_findings": [
                    "Official notes report negligible overhead [1].",
                    "Independent benchmarks report ~15% overhead [2].",
                ],
                "detailed_analysis": "Comparing [1] and [2] reveals workload-dependent differences.",
                "contradictions": [
                    {
                        "topic": "Single-thread overhead",
                        "position_a": "Negligible overhead",
                        "sources_a": ["https://docs.python.org/release"],
                        "position_b": "~15% overhead",
                        "sources_b": ["https://bench.example.org/2026"],
                        "analysis": "Different benchmark workloads and measurement scopes.",
                        "disagreement_type": "context_or_scope",
                    }
                ],
                "limitations_and_uncertainties": ["Only two sources evaluated."],
                "unresolved_questions": [],
                "conclusions": "Overhead varies by workload.",
            }

        return SimpleNamespace(
            content=json.dumps(data),
            usage_metadata={"input_tokens": 50, "output_tokens": 50, "total_tokens": 100},
        )


def test_iterative_research_contradiction_and_12_section_report(tmp_path):
    cfg = build_config(
        DepthMode.STANDARD,
        max_iterations=2,
        max_llm_calls=6,
        db_path=str(tmp_path / "mem.db"),
        output_dir=str(tmp_path / "reports"),
    )
    engine = SeekEngine(
        config=cfg,
        llm=_ScriptedLLM(),
        searcher=MultiSourceSearcher(providers=[_MultiIterProvider()]),
        extractor=_MockExtractor(),
        memory=ResearchMemory(cfg.db_path),
        quiet=True,
    )
    report = engine.run("Compare official and benchmark overhead claims", save_outputs=True)

    assert report.partial is False
    assert report.metrics is not None
    assert report.metrics.iterations == 2
    assert len(report.references) == 2
    assert len(report.contradictions) == 1
    assert all(ev.citation_id in (1, 2) for ev in report.evidence_items)

    md = render_markdown_report(report)
    for section_num in range(1, 13):
        assert f"## {section_num}." in md

    json_file = tmp_path / "reports" / f"{report.report_id}.json"
    assert json_file.exists()

    # Verify CLI --history and --show-report work against the saved DB
    rc_hist = cli_main(["--history", "--db-path", cfg.db_path])
    rc_show = cli_main(["--show-report", report.report_id, "--db-path", cfg.db_path])
    assert rc_hist == 0
    assert rc_show == 0


def test_legacy_save_to_txt_preserved(tmp_path):
    out_file = tmp_path / "research_output.txt"
    msg = save_to_txt("Legacy test content", filename=str(out_file))
    assert "Data saved to" in msg
    assert "Legacy test content" in out_file.read_text(encoding="utf-8")
