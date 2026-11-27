"""Safe web content fetcher and HTML extractor with SSRF and size protections."""

from __future__ import annotations

import re
from typing import Callable, Iterable, Optional
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

from seek.models import ExtractedSource
from seek.search import canonicalize_url, extract_domain
from seek.security import sanitize_untrusted_text, validate_external_url

NOISE_TAGS = (
    "script",
    "style",
    "noscript",
    "nav",
    "footer",
    "header",
    "aside",
    "form",
    "iframe",
    "svg",
    "button",
)


class WebExtractionError(RuntimeError):
    """Raised when a URL fails security validation or extraction."""


def extract_html_content(
    html: str,
    url: str,
    *,
    max_chars: int = 6000,
    provider: str = "web",
) -> ExtractedSource:
    """Parse HTML, strip boilerplate, extract metadata, and sanitize untrusted text."""
    soup = BeautifulSoup(html, "html.parser")

    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    og_title = soup.find("meta", property="og:title")
    if not title and og_title and og_title.get("content"):
        title = str(og_title["content"]).strip()

    author = _extract_meta(
        soup,
        names=("author", "article:author", "dc.creator", "parsely-author"),
    )
    published_date = _extract_meta(
        soup,
        names=(
            "article:published_time",
            "publishdate",
            "date",
            "dc.date",
            "pubdate",
            "og:updated_time",
        ),
    )

    for tag_name in NOISE_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    main_node = soup.find("main") or soup.find("article") or soup.body or soup
    raw_text = main_node.get_text(separator="\n", strip=True)
    normalized = re.sub(r"\n{3,}", "\n\n", raw_text)
    normalized = re.sub(r"[ \t]{2,}", " ", normalized).strip()

    sanitized, warnings = sanitize_untrusted_text(normalized)
    truncated = len(sanitized) > max_chars
    final_content = sanitized[:max_chars]

    return ExtractedSource(
        url=url,
        canonical_url=canonicalize_url(url),
        title=title or url,
        author=author,
        published_date=published_date,
        domain=extract_domain(url),
        provider=provider,
        content=final_content,
        content_length=len(final_content),
        truncated=truncated,
        injection_warnings=warnings,
    )


def _extract_meta(soup: BeautifulSoup, names: tuple[str, ...]) -> Optional[str]:
    """Extract first matching meta tag content by name or property."""
    for name in names:
        tag = soup.find("meta", attrs={"name": re.compile(f"^{re.escape(name)}$", re.I)})
        if tag and tag.get("content"):
            return str(tag["content"]).strip()[:200]
        tag = soup.find("meta", attrs={"property": re.compile(f"^{re.escape(name)}$", re.I)})
        if tag and tag.get("content"):
            return str(tag["content"]).strip()[:200]
    return None


class SafeWebExtractor:
    """Fetches external webpages safely with SSRF checks, redirect validation, and byte caps."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 12.0,
        max_fetch_bytes: int = 1_500_000,
        max_content_chars: int = 6000,
        max_redirects: int = 3,
        resolver: Callable[[str], Iterable[str]] | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_fetch_bytes = max_fetch_bytes
        self.max_content_chars = max_content_chars
        self.max_redirects = max_redirects
        self.resolver = resolver
        self._external_client = client

    def fetch_and_extract(self, url: str) -> ExtractedSource:
        """Validate URL, fetch with manual redirect SSRF checks, and extract text."""
        current_url = url
        headers = {
            "User-Agent": "SeekResearchEngine/1.0 (+https://github.com/seek-research)",
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1",
        }

        own_client = self._external_client is None
        client = self._external_client or httpx.Client(
            timeout=self.timeout_seconds,
            follow_redirects=False,
        )

        try:
            for hop in range(self.max_redirects + 1):
                is_safe, reason = validate_external_url(current_url, resolver=self.resolver)
                if not is_safe:
                    raise WebExtractionError(f"Blocked unsafe URL ({current_url}): {reason}")

                with client.stream("GET", current_url, headers=headers) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        location = resp.headers.get("location")
                        if not location:
                            raise WebExtractionError(f"Redirect without Location header at {current_url}")
                        if hop >= self.max_redirects:
                            raise WebExtractionError(f"Exceeded max redirects ({self.max_redirects})")
                        current_url = urljoin(current_url, location)
                        continue

                    if resp.status_code >= 400:
                        raise WebExtractionError(
                            f"HTTP {resp.status_code} while fetching {current_url}"
                        )

                    content_type = (resp.headers.get("content-type") or "").lower()
                    if content_type and not any(
                        t in content_type for t in ("text/html", "application/xhtml+xml", "text/plain")
                    ):
                        raise WebExtractionError(
                            f"Unsupported content-type '{content_type}' at {current_url}"
                        )

                    chunks: list[bytes] = []
                    total_bytes = 0
                    for chunk in resp.iter_bytes():
                        total_bytes += len(chunk)
                        if total_bytes > self.max_fetch_bytes:
                            chunks.append(chunk[: self.max_fetch_bytes - (total_bytes - len(chunk))])
                            break
                        chunks.append(chunk)

                    raw_bytes = b"".join(chunks)
                    encoding = resp.encoding or "utf-8"
                    text = raw_bytes.decode(encoding, errors="replace")

                    if "text/plain" in content_type:
                        sanitized, warnings = sanitize_untrusted_text(text)
                        truncated = len(sanitized) > self.max_content_chars
                        final_text = sanitized[: self.max_content_chars]
                        return ExtractedSource(
                            url=current_url,
                            canonical_url=canonicalize_url(current_url),
                            title=current_url,
                            domain=extract_domain(current_url),
                            content=final_text,
                            content_length=len(final_text),
                            truncated=truncated,
                            injection_warnings=warnings,
                        )

                    return extract_html_content(
                        text,
                        current_url,
                        max_chars=self.max_content_chars,
                    )

            raise WebExtractionError(f"Failed to resolve {url} after redirects")
        except httpx.HTTPError as exc:
            raise WebExtractionError(f"Network error fetching {current_url}: {exc}") from exc
        finally:
            if own_client:
                client.close()
