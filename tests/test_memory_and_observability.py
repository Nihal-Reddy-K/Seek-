"""Tests for SQLite persistent memory, caching, and observability metrics."""

from __future__ import annotations

from seek.memory import ResearchMemory
from seek.models import ExtractedSource, ResearchReport, SearchResult
from seek.observability import RunObserver


def test_memory_saves_and_retrieves_reports(tmp_path):
    db = ResearchMemory(tmp_path / "seek.db")
    report = ResearchReport(
        report_id="seek_abc123",
        title="Test Report",
        research_question="How does SQLite work?",
        depth="quick",
        executive_summary="SQLite is an embedded SQL database.",
        scope_and_methodology="Quick test",
        detailed_analysis="Detailed text.",
        conclusions="Reliable local store.",
    )
    db.save_report(report)

    loaded = db.get_report("seek_abc123")
    assert loaded is not None
    assert loaded.title == "Test Report"

    history = db.list_history(limit=10)
    assert len(history) == 1
    assert history[0]["report_id"] == "seek_abc123"


def test_memory_caches_search_and_sources(tmp_path):
    db = ResearchMemory(tmp_path / "seek.db")
    results = [SearchResult(title="Doc", url="https://example.org", domain="example.org", rank=1)]
    db.set_cached_search("key1", "query", results)
    cached_search = db.get_cached_search("key1", ttl_hours=24)
    assert cached_search is not None
    assert len(cached_search) == 1

    src = ExtractedSource(
        url="https://example.org",
        canonical_url="https://example.org/",
        title="Doc",
        content="Cached body",
        content_length=11,
    )
    db.set_cached_source(src)
    cached_src = db.get_cached_source("https://example.org/", ttl_hours=24)
    assert cached_src is not None
    assert cached_src.from_cache is True
    assert cached_src.content == "Cached body"


def test_observer_tracks_metrics_and_redacts_logs(tmp_path):
    log_dir = tmp_path / "logs"
    obs = RunObserver(run_id="seek_run1", query="test", depth="standard", log_dir=log_dir, quiet=True)
    obs.record_query("test", ["duckduckgo"], 3, retries=1)
    obs.record_source_fetched(from_cache=False)
    obs.record_source_fetched(from_cache=True)
    obs.record_source_rejected("Blocked 127.0.0.1")
    obs.record_llm_call(prompt_tokens=100, completion_tokens=50, total_tokens=150)
    obs.record_error("Failed with AIzaSySecretKey123456789012345678")

    metrics = obs.finish()
    assert metrics.results_found == 3
    assert metrics.sources_fetched == 2
    assert metrics.cache_hits == 1
    assert metrics.sources_rejected == 1
    assert metrics.llm_calls == 1
    assert metrics.total_tokens == 150

    log_content = (log_dir / "seek_runs.jsonl").read_text(encoding="utf-8")
    assert "AIzaSySecretKey" not in log_content
    assert "[REDACTED_KEY]" in log_content
