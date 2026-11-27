# Seek Architecture

## Design Philosophy

Seek preserves the original LangChain + Google Gemini tutorial foundation (`main.py` and `tools.py`) while introducing a modular `seek/` package. Deterministic Python handles everything that does not require language reasoning (URL canonicalization, deduplication, domain filtering, SSRF checks, HTML cleaning, caching, citation numbering, and budget enforcement), reserving Gemini calls strictly for planning, evidence extraction, and synthesis.

## System Flow

```mermaid
sequenceDiagram
    participant U as User / CLI (main.py)
    participant E as SeekEngine (seek/engine.py)
    participant M as ResearchMemory (seek/memory.py)
    participant S as MultiSourceSearcher (seek/search.py)
    participant X as SafeWebExtractor (seek/extractor.py)
    participant L as Gemini LLM

    U->>E: run(query, config)
    E->>L: Plan subtasks (skipped in quick mode)
    loop Up to max_iterations & budgets
        E->>M: Check search cache
        alt Cache miss
            E->>S: Search providers + dedup
            S->>M: Store search results
        end
        E->>M: Check source cache
        alt Cache miss
            E->>X: Fetch & extract (SSRF + size checks)
            X->>M: Store sanitized source
        end
        E->>L: Extract evidence & detect gaps
    end
    E->>L: Synthesize report & contradictions
    E->>M: Persist ResearchReport
    E->>U: Save .md + .json reports
```

## Module Responsibilities

- `main.py`: CLI (`argparse`), `--history`, `--show-report`, and `build_legacy_agent_executor()` preserving the original LangChain `AgentExecutor` interface.
- `tools.py`: Preserves `save_tool`, `search_tool`, `wiki_tool`, and adds `fetch_tool` backed by `SafeWebExtractor`.
- `seek/models.py`: Pydantic v2 schemas for plans, sources, evidence items, contradictions, metrics, and reports.
- `seek/config.py`: `DepthMode` presets (`quick`, `standard`, `deep`, `custom`) and runtime overrides.
- `seek/security.py`: Input validation, SSRF URL/IP validation, indirect prompt-injection sanitization/fencing, and secret redaction.
- `seek/search.py`: Pluggable `SearchProvider` protocol, DuckDuckGo & Wikipedia providers, URL canonicalization, and primary-domain sorting.
- `seek/extractor.py`: `httpx` streaming fetcher with manual redirect SSRF validation and `BeautifulSoup` extraction.
- `seek/memory.py`: SQLite storage for reports, search cache, and source cache.
- `seek/observability.py`: `RunObserver` tracking metrics and writing redacted JSONL logs.
- `seek/reporting.py`: 12-section Markdown renderer, JSON exporter, and `ResearchResponse` adapter.
- `seek/engine.py`: Core autonomous loop, prompt-level caching, and graceful partial-report fallback on budget exhaustion.
