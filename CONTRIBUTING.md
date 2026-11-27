# Contributing to Seek

## Development Setup (Windows)

1. Create and activate the virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Run the test suite (no API key required; all LLM and search calls are mocked):
   ```powershell
   .\venv\Scripts\pytest.exe -v
   ```

## Guidelines

- Preserve backwards compatibility with `main.py`, `tools.py`, and `ResearchResponse`.
- Never commit `.env`, API keys, SQLite databases (`*.db`), or generated `reports/` / `logs/`.
- Add unit tests for any new search provider, extraction rule, security check, or report section.
- Keep LLM calls bounded and prefer deterministic Python for parsing, filtering, and formatting.
