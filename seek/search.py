"""Pluggable multi-source search, URL canonicalization, deduplication, and domain filtering."""

from __future__ import annotations

import logging
import time
from typing import Protocol, Sequence
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from seek.models import SearchResult

logger = logging.getLogger(__name__)

TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "fbclid",
    "gclid",
    "ref",
    "mc_cid",
    "mc_eid",
}

PRIMARY_SOURCE_DOMAINS = (
    ".gov",
    ".edu",
    "arxiv.org",
    "pubmed.ncbi.nlm.nih.gov",
    "ncbi.nlm.nih.gov",
    "doi.org",
    "ietf.org",
    "rfc-editor.org",
    "w3.org",
    "nist.gov",
    "cisa.gov",
    "docs.python.org",
    "github.com",
)


class SearchProvider(Protocol):
    """Protocol for configurable search backends."""

    name: str

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        """Execute a search query and return normalized SearchResult items."""
        ...


def canonicalize_url(url: str) -> str:
    """Normalize a URL by stripping fragments, tracking params, and trailing slashes."""
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = parsed.path.rstrip("/") or "/"
    filtered_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in TRACKING_PARAMS
    ]
    query = urlencode(sorted(filtered_params))
    return urlunparse((scheme, netloc, path, "", query, ""))


def extract_domain(url: str) -> str:
    """Return lowercase domain without leading www."""
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def is_primary_domain(domain: str) -> bool:
    """Heuristic check for primary/official/academic domains."""
    d = domain.lower()
    return any(d == suffix.lstrip(".") or d.endswith(suffix) for suffix in PRIMARY_SOURCE_DOMAINS)


def domain_allowed(
    domain: str,
    include_domains: Sequence[str] = (),
    exclude_domains: Sequence[str] = (),
) -> bool:
    """Check whether a domain passes include and exclude filters."""
    d = domain.lower()
    for exc in exclude_domains:
        exc_clean = exc.lower().lstrip(".")
        if d == exc_clean or d.endswith(f".{exc_clean}"):
            return False

    if include_domains:
        for inc in include_domains:
            inc_clean = inc.lower().lstrip(".")
            if d == inc_clean or d.endswith(f".{inc_clean}"):
                return True
        return False

    return True


def deduplicate_results(
    results: Sequence[SearchResult],
    include_domains: Sequence[str] = (),
    exclude_domains: Sequence[str] = (),
) -> list[SearchResult]:
    """Filter by domain rules, canonicalize URLs, deduplicate, and prioritize primary domains."""
    seen: set[str] = set()
    unique: list[SearchResult] = []

    for item in results:
        if not item.url:
            continue
        domain = item.domain or extract_domain(item.url)
        if not domain or not domain_allowed(domain, include_domains, exclude_domains):
            continue
        canon = canonicalize_url(item.url)
        if canon in seen:
            continue
        seen.add(canon)
        unique.append(
            item.model_copy(
                update={
                    "domain": domain,
                }
            )
        )

    # Stable sort: primary domains first, preserving original relative rank
    unique.sort(key=lambda r: (0 if is_primary_domain(r.domain) else 1, r.rank))
    return unique


class DuckDuckGoSearchProvider:
    """DuckDuckGo search provider using duckduckgo_search.DDGS."""

    name = "duckduckgo"

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        import warnings

        try:
            from ddgs import DDGS  # type: ignore[import-not-found]
        except ImportError:
            from duckduckgo_search import DDGS

        results: list[SearchResult] = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with DDGS() as ddgs:
                raw_items = ddgs.text(query, max_results=max_results)
                for idx, item in enumerate(raw_items or []):
                    url = item.get("href") or item.get("url") or ""
                    if not url:
                        continue
                    results.append(
                        SearchResult(
                            title=item.get("title") or url,
                            url=url,
                            snippet=item.get("body") or item.get("snippet") or "",
                            provider=self.name,
                            domain=extract_domain(url),
                            rank=idx + 1,
                        )
                    )
        return results


class WikipediaSearchProvider:
    """Wikipedia search provider returning structured article URLs and summaries."""

    name = "wikipedia"

    def search(self, query: str, max_results: int = 3) -> list[SearchResult]:
        import wikipedia

        results: list[SearchResult] = []
        titles = wikipedia.search(query, results=max_results)
        for idx, title in enumerate(titles[:max_results]):
            try:
                page = wikipedia.page(title, auto_suggest=False)
                results.append(
                    SearchResult(
                        title=page.title,
                        url=page.url,
                        snippet=page.summary[:800],
                        provider=self.name,
                        domain="en.wikipedia.org",
                        rank=idx + 1,
                    )
                )
            except Exception:
                continue
        return results


class MultiSourceSearcher:
    """Coordinates multiple search providers with retries and deduplication."""

    def __init__(
        self,
        providers: Sequence[SearchProvider] | None = None,
        max_retries: int = 2,
        backoff_seconds: float = 0.5,
    ) -> None:
        if providers is not None:
            self.providers = list(providers)
        else:
            self.providers = [DuckDuckGoSearchProvider(), WikipediaSearchProvider()]
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds

    def search_query(
        self,
        query: str,
        *,
        max_results_per_provider: int = 5,
        include_domains: Sequence[str] = (),
        exclude_domains: Sequence[str] = (),
    ) -> tuple[list[SearchResult], int, list[str]]:
        """Run query across configured providers with retry handling.

        Returns:
            (deduplicated_results, retry_count, error_messages)
        """
        raw_results: list[SearchResult] = []
        retries = 0
        errors: list[str] = []

        for provider in self.providers:
            attempt = 0
            while attempt <= self.max_retries:
                try:
                    found = provider.search(query, max_results=max_results_per_provider)
                    raw_results.extend(found)
                    break
                except Exception as exc:
                    if attempt < self.max_retries:
                        retries += 1
                        time.sleep(self.backoff_seconds * (attempt + 1))
                        attempt += 1
                    else:
                        msg = f"Search provider '{provider.name}' failed for '{query}': {exc}"
                        logger.warning(msg)
                        errors.append(msg)
                        break

        deduped = deduplicate_results(
            raw_results,
            include_domains=include_domains,
            exclude_domains=exclude_domains,
        )
        return deduped, retries, errors
