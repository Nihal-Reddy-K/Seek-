"""Tests for research depth profiles, custom configs, and API budget enforcement."""

from __future__ import annotations

import json
from types import SimpleNamespace

from seek.config import DepthMode, build_config
from seek.engine import SeekEngine
from seek.extractor import SafeWebExtractor
from seek.memory import ResearchMemory
from seek.models import ExtractedSource, SearchResult
from seek.search import MultiSourceSearcher


class _FakeProvider:
    name = "fake"

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        return [
            SearchResult(
                title="Test Source",
                url="https://example.com/article",
                snippet="Sample snippet",
                provider="fake",
                domain="example.com",
                rank=1,
            )
        ]


class _FakeExtractor(SafeWebExtractor):
    def fetch_and_extract(self, url: str) -> ExtractedSource:
        return ExtractedSource(
            url=url,
            canonical_url=url,
            title="Test Source",
            domain="example.com",
            content="Python 3.13 introduces experimental free-threading.",
            content_length=52,
        )


class _CountingLLM:
    def __init__(self, total_tokens_per_call: int = 100) -> None:
        self.calls = 0
        self.total_tokens_per_call = total_tokens_per_call

    def invoke(self, messages):
        self.calls += 1
        # Return valid evidence JSON regardless of prompt
        payload = {
            "intent": "Investigate topic",
            "complexity": "moderate",
            "subtasks": [{"id": "st-1", "question": "q", "search_queries": ["q"]}],
            "evidence_items": [
                {
                    "claim": "Python 3.13 introduces free-threading.",
                    "evidence_type": "direct_evidence",
                    "supporting_passage": "Python 3.13 introduces experimental free-threading.",
                    "source_url": "https://example.com/article",
                    "source_title": "Test Source",
                }
            ],
            "source_evaluations": [],
            "information_gaps": ["Need benchmark data"],
            "follow_up_queries": ["python 3.13 benchmarks"],
        }
        return SimpleNamespace(
            content=json.dumps(payload),
            usage_metadata={
                "input_tokens": self.total_tokens_per_call // 2,
                "output_tokens": self.total_tokens_per_call // 2,
                "total_tokens": self.total_tokens_per_call,
            },
        )


def test_depth_presets_differ_in_limits():
    quick = build_config(DepthMode.QUICK)
    standard = build_config(DepthMode.STANDARD)
    deep = build_config(DepthMode.DEEP)

    assert quick.max_searches < standard.max_searches < deep.max_searches
    assert quick.max_sources < standard.max_sources < deep.max_sources
    assert quick.max_llm_calls < standard.max_llm_calls < deep.max_llm_calls


def test_custom_overrides_applied():
    cfg = build_config(
        DepthMode.CUSTOM,
        max_searches=4,
        max_sources=7,
        max_iterations=3,
        max_llm_calls=5,
        max_tokens=15000,
    )
    assert cfg.depth == DepthMode.CUSTOM
    assert cfg.max_searches == 4
    assert cfg.max_sources == 7
    assert cfg.max_iterations == 3
    assert cfg.max_llm_calls == 5
    assert cfg.max_tokens == 15000


def test_llm_call_budget_produces_partial_report(tmp_path):
    # QUICK mode with max_llm_calls=1: 1 call for evidence analysis, synthesis hits budget -> partial report
    cfg = build_config(
        DepthMode.QUICK,
        max_llm_calls=1,
        db_path=str(tmp_path / "mem.db"),
        output_dir=str(tmp_path / "reports"),
    )
    llm = _CountingLLM()
    engine = SeekEngine(
        config=cfg,
        llm=llm,
        searcher=MultiSourceSearcher(providers=[_FakeProvider()]),
        extractor=_FakeExtractor(),
        memory=ResearchMemory(cfg.db_path),
        quiet=True,
    )
    report = engine.run("What is new in Python 3.13?", save_outputs=True)

    assert llm.calls == 1
    assert report.partial is True
    assert report.metrics is not None
    assert report.metrics.budget_exhausted is True
    assert len(report.references) == 1
    assert (tmp_path / "reports" / f"{report.report_id}.md").exists()


def test_token_budget_stops_gracefully(tmp_path):
    cfg = build_config(
        DepthMode.STANDARD,
        max_tokens=500,
        max_llm_calls=10,
        db_path=str(tmp_path / "mem.db"),
        output_dir=str(tmp_path / "reports"),
    )
    llm = _CountingLLM(total_tokens_per_call=600)
    engine = SeekEngine(
        config=cfg,
        llm=llm,
        searcher=MultiSourceSearcher(providers=[_FakeProvider()]),
        extractor=_FakeExtractor(),
        memory=ResearchMemory(cfg.db_path),
        quiet=True,
    )
    report = engine.run("Token budget test", save_outputs=False)

    assert llm.calls == 1
    assert report.partial is True
    assert report.metrics is not None
    assert "Token budget" in (report.metrics.budget_stop_reason or "")
