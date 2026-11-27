"""Tests for multi-source search, URL canonicalization, deduplication, and retries."""

from __future__ import annotations

from seek.models import SearchResult
from seek.search import (
    MultiSourceSearcher,
    canonicalize_url,
    deduplicate_results,
    domain_allowed,
)


class _FlakyProvider:
    name = "flaky"

    def __init__(self, fail_times: int) -> None:
        self.fail_times = fail_times
        self.attempts = 0

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        self.attempts += 1
        if self.attempts <= self.fail_times:
            raise RuntimeError("Rate limit 429")
        return [
            SearchResult(
                title="Recovered Result",
                url="https://nist.gov/report",
                snippet="Official NIST guidance",
                provider=self.name,
                domain="nist.gov",
                rank=1,
            )
        ]


class _AlwaysFailsProvider:
    name = "broken"

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        raise ConnectionError("Provider offline")


def test_canonicalize_url_strips_tracking_and_www():
    u1 = "https://www.Example.com/docs/page/?utm_source=twitter&b=2&a=1#section"
    u2 = "https://example.com/docs/page?a=1&b=2"
    assert canonicalize_url(u1) == canonicalize_url(u2)


def test_deduplicate_prioritizes_primary_and_filters_domains():
    results = [
        SearchResult(title="Blog", url="https://blog.example.com/post?utm_source=x", domain="blog.example.com", rank=1),
        SearchResult(title="Blog Dup", url="https://blog.example.com/post", domain="blog.example.com", rank=2),
        SearchResult(title="Spam", url="https://spam.invalid/ad", domain="spam.invalid", rank=3),
        SearchResult(title="Primary", url="https://cisa.gov/advisory", domain="cisa.gov", rank=4),
    ]
    deduped = deduplicate_results(results, exclude_domains=["spam.invalid"])
    assert len(deduped) == 2
    assert deduped[0].domain == "cisa.gov"
    assert deduped[1].domain == "blog.example.com"


def test_domain_allowed_include_and_exclude():
    assert domain_allowed("docs.python.org", include_domains=["python.org"])
    assert not domain_allowed("random.com", include_domains=["python.org"])
    assert not domain_allowed("sub.evil.com", exclude_domains=["evil.com"])


def test_multi_source_searcher_retries_and_isolates_failures():
    flaky = _FlakyProvider(fail_times=1)
    broken = _AlwaysFailsProvider()
    searcher = MultiSourceSearcher(providers=[flaky, broken], max_retries=1, backoff_seconds=0.0)

    results, retries, errors = searcher.search_query("test query")
    assert len(results) == 1
    assert results[0].url == "https://nist.gov/report"
    assert retries == 2  # 1 retry for flaky + 1 retry for broken
    assert len(errors) == 1
    assert "broken" in errors[0]
