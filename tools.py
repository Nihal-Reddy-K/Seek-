"""LangChain-compatible tools for Seek, extending the original tutorial tools."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.tools import Tool

from seek.extractor import SafeWebExtractor, WebExtractionError
from seek.search import DuckDuckGoSearchProvider


def save_to_txt(data: str, filename: str = "research_output.txt") -> str:
    """Append timestamped research output to a local text file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    formatted_text = f"--- Research Output --- {timestamp}\n\n{data}\n\n"

    target = Path(filename)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as f:
        f.write(formatted_text)

    return f"Data saved to {filename} at {timestamp}"


def safe_fetch_webpage(url: str) -> str:
    """Safely fetch and extract text from an external webpage with SSRF protections."""
    extractor = SafeWebExtractor()
    try:
        source = extractor.fetch_and_extract(url)
        return f"Title: {source.title}\nURL: {source.url}\n\n{source.content}"
    except WebExtractionError as exc:
        return f"Fetch blocked or failed: {exc}"


save_tool = Tool(
    name="save_text_to_file",
    func=save_to_txt,
    description="Saves the research output to a text file with a timestamp.",
)

def _ddg_search(query: str) -> str:
    """Run DuckDuckGo search and return formatted snippets."""
    results = DuckDuckGoSearchProvider().search(query, max_results=5)
    return "\n".join(f"{r.title} ({r.url}): {r.snippet}" for r in results)


search_tool = Tool(
    name="search",
    func=_ddg_search,
    description="Search the web for information.",
)

api_wrapper = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=2000)
wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)

fetch_tool = Tool(
    name="safe_fetch_webpage",
    func=safe_fetch_webpage,
    description="Safely fetch and extract readable text from an external HTTP/HTTPS URL.",
)
