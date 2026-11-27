# Seek — Autonomous AI Research Engine

Seek is a security-hardened, credit-efficient autonomous AI research engine built in Python on top of LangChain and Google Gemini. It evolves a beginner LangChain tool-calling tutorial agent into a structured research system with multi-source search, safe web extraction, evidence-to-claim provenance, contradiction analysis, iterative gap detection, SQLite caching, and 12-section Markdown + JSON reporting.

## Problem Statement

Basic LLM search wrappers suffer from shallow single-pass lookups, unverified citations, no SSRF or prompt-injection defenses when reading external webpages, and unbounded API calls that burn through limited Gemini credits. Seek solves this by pairing deterministic Python pipelines (deduplication, caching, SSRF validation, citation binding, budget enforcement) with bounded Gemini reasoning steps.

## Key Features

- **Intelligent Research Planning**: Decomposes complex queries into focused subtasks (and uses deterministic planning in `quick` mode to save API credits).
- **Multi-Source Search & Deduplication**: Pluggable `DuckDuckGoSearchProvider` and `WikipediaSearchProvider`, URL canonicalization, domain include/exclude filtering, primary-source prioritization, and retry handling.
- **Safe Deep Web Extraction**: `httpx` + `BeautifulSoup` extraction with streaming byte limits, timeouts, noise stripping, metadata extraction (title, author, publication date), and SSRF protections.
- **Evidence Provenance & Source Intelligence**: Distinguishes direct evidence from inference, links claims to exact source passages and URLs, and evaluates sources qualitatively without fabricated numeric credibility scores.
- **Iterative Research & Contradiction Detection**: Detects information gaps for follow-up queries, compares conflicting claims across sources, and distinguishes genuine contradictions from scope, definition, or temporal differences.
- **API Credit Optimization**: Enforces strict per-run limits on searches, sources, iterations, LLM calls, tokens, and execution time, with SQLite caching and graceful partial-report generation.
- **Observability**: Tracks run ID, queries, cache hits, fetched/rejected sources, LLM calls, token usage, and durations in redacted JSONL logs.

## Architecture

```mermaid
flowchart TD
    CLI["main.py (CLI & Legacy Agent)"] --> Config["seek/config.py (Depth Modes & Budgets)"]
    CLI --> Engine["seek/engine.py (SeekEngine)"]
    Engine --> Memory["seek/memory.py (SQLite Cache & History)"]
    Engine --> Search["seek/search.py (Multi-Source + Dedup)"]
    Engine --> Extractor["seek/extractor.py (Safe Web Extractor)"]
    Extractor --> Security["seek/security.py (SSRF & Injection Defense)"]
    Engine --> Security
    Engine --> Obs["seek/observability.py (Metrics & Redacted Logs)"]
    Engine --> Report["seek/reporting.py (12-Section MD + JSON)"]
```

## Technology Stack

- **Language**: Python 3.13+
- **AI / Orchestration**: LangChain (`langchain`, `langchain-core`, `langchain-classic`), Google Gemini (`langchain-google-genai`, default `gemini-3.8-flash`)
- **Data & Validation**: Pydantic v2
- **Search & Extraction**: `duckduckgo-search`, `wikipedia`, `httpx`, `beautifulsoup4`
- **Persistence**: SQLite (`sqlite3` standard library)
- **Testing**: `pytest`

## Installation (Windows)

```powershell
git clone <your-repo-url>
cd Seek
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Environment Configuration

Copy `.env.example` to `.env` and add your Gemini API key:

```powershell
Copy-Item .env.example .env
```

Environment variables:
- `GOOGLE_API_KEY`: Your Google Gemini API key.
- `SEEK_GEMINI_MODEL` (optional): Override default model (`gemini-3.8-flash`).
- `SEEK_INPUT_COST_PER_1M` / `SEEK_OUTPUT_COST_PER_1M` (optional): Token pricing for cost estimation.

## Usage Examples

```powershell
# Standard research
python main.py "Research the current state of AI agents"

# Deep research
python main.py "Compare Kubernetes and Docker Swarm" --depth deep

# Quick credit-saving lookup
python main.py "Explain TLS 1.3 handshake" --depth quick

# Custom constraints and domain filtering
python main.py "Research AI agent security" --depth custom --max-sources 8 --max-llm-calls 4 --include-domain nist.gov

# View past sessions and saved reports
python main.py --history
python main.py --show-report <REPORT_ID>
```

## Research Depth Modes

| Mode | Max Searches | Max Sources | Max Iterations | Max LLM Calls | Max Tokens | Timeout |
|---|---:|---:|---:|---:|---:|---:|
| `quick` | 2 | 3 | 1 | 2 | 12,000 | 45s |
| `standard` | 6 | 6 | 2 | 6 | 40,000 | 120s |
| `deep` | 12 | 12 | 3 | 12 | 90,000 | 300s |
| `custom` | user-defined | user-defined | user-defined | user-defined | user-defined | user-defined |

## Sample Report Output

Below is an excerpt of a generated 12-section Markdown report (`reports/seek_example.md`):

```markdown
# Analysis of Overhead Claims

> **Report ID:** `seek_example`  
> **Depth Mode:** `standard`  

## 1. Research Title
Analysis of Overhead Claims

## 2. Research Question
Compare official and benchmark overhead claims

## 3. Executive Summary
Sources disagree on single-thread overhead [1][2].

...

## 9. Contradictions and Disagreements
### Contradiction 1: Single-thread overhead (`context_or_scope`)
- **Position A:** Negligible overhead (Sources: https://docs.python.org/release)
- **Position B:** ~15% overhead (Sources: https://bench.example.org/2026)
- **Analysis:** Different benchmark workloads and measurement scopes.

## 12. References
1. Vendor Release Notes (2026-01-15, primary) — https://docs.python.org/release
2. Independent Benchmark (2026-03-01, secondary) — https://bench.example.org/2026
```

## Testing

All unit and security tests use mocked LLM and search providers so running the suite consumes zero Gemini API credits:

```powershell
.\venv\Scripts\pytest.exe -v
```

## Security Features

See [SECURITY.md](SECURITY.md) for the full threat model. Key controls include:
- SSRF blocking for non-HTTP(S) schemes, private/loopback/link-local/metadata IPs, DNS rebinding, and unsafe redirects.
- Indirect prompt-injection sanitization and `<UNTRUSTED_WEB_DATA>` fencing.
- Streaming response size limits, request timeouts, input validation, and API key redaction in logs.

## Known Limitations

- Free-text search via DuckDuckGo/Wikipedia can be rate-limited; retry/backoff mitigates transient failures.
- JavaScript-heavy SPAs that require headless browser rendering are not executed (only static HTML/text is fetched for security and speed).
- LLM-based evidence extraction quality depends on the configured Gemini model and truncated page budget.

## Future Roadmap

- Optional arXiv / Semantic Scholar structured academic search provider.
- Configurable PDF text extraction with strict page/byte caps.
- Export to BibTeX alongside Markdown and JSON.

## Attribution & License

- **Tutorial Foundation**: The original `main.py` (`ResearchResponse`, `ChatGoogleGenerativeAI`, `AgentExecutor`) and `tools.py` (`search_tool`, `wiki_tool`, `save_tool`) were adapted from a beginner LangChain AI agent tutorial (Tech With Tim's *Build an AI Agent From Scratch in Python* pattern) and extended into the Seek engine.
- **License**: Pending selection by repository owner.
