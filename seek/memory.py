"""SQLite persistent memory for research sessions, reports, and search/page caching."""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator, Optional

from seek.models import ExtractedSource, ResearchReport, SearchResult


class ResearchMemory:
    """SQLite-backed store for research reports and cached search/web data."""

    def __init__(self, db_path: str | Path = "seek_memory.db") -> None:
        self.db_path = Path(db_path)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS research_sessions (
                    report_id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    title TEXT NOT NULL,
                    depth TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    partial INTEGER NOT NULL DEFAULT 0,
                    report_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS search_cache (
                    cache_key TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    results_json TEXT NOT NULL,
                    cached_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS source_cache (
                    canonical_url TEXT PRIMARY KEY,
                    source_json TEXT NOT NULL,
                    cached_at TEXT NOT NULL
                );
                """
            )

    def save_report(self, report: ResearchReport) -> None:
        """Persist a completed or partial ResearchReport."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO research_sessions
                (report_id, query, title, depth, created_at, partial, report_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.report_id,
                    report.research_question,
                    report.title,
                    report.depth,
                    report.generated_at,
                    1 if report.partial else 0,
                    report.model_dump_json(),
                ),
            )

    def get_report(self, report_id: str) -> Optional[ResearchReport]:
        """Retrieve a saved ResearchReport by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT report_json FROM research_sessions WHERE report_id = ?",
                (report_id,),
            ).fetchone()
        if not row:
            return None
        return ResearchReport.model_validate_json(row["report_json"])

    def list_history(self, limit: int = 20) -> list[dict]:
        """Return recent research sessions ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT report_id, query, title, depth, created_at, partial
                FROM research_sessions
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_cached_search(
        self, cache_key: str, *, ttl_hours: int = 24
    ) -> Optional[list[SearchResult]]:
        """Return cached search results if present and within TTL."""
        if ttl_hours <= 0:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT results_json, cached_at FROM search_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if not row or self._is_expired(row["cached_at"], ttl_hours):
            return None
        raw = json.loads(row["results_json"])
        return [SearchResult.model_validate(item) for item in raw]

    def set_cached_search(self, cache_key: str, query: str, results: list[SearchResult]) -> None:
        """Store search results in SQLite cache."""
        now = datetime.now(timezone.utc).isoformat()
        payload = json.dumps([r.model_dump() for r in results])
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO search_cache (cache_key, query, results_json, cached_at)
                VALUES (?, ?, ?, ?)
                """,
                (cache_key, query, payload, now),
            )

    def get_cached_source(
        self, canonical_url: str, *, ttl_hours: int = 24
    ) -> Optional[ExtractedSource]:
        """Return cached ExtractedSource if present and within TTL."""
        if ttl_hours <= 0:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT source_json, cached_at FROM source_cache WHERE canonical_url = ?",
                (canonical_url,),
            ).fetchone()
        if not row or self._is_expired(row["cached_at"], ttl_hours):
            return None
        source = ExtractedSource.model_validate_json(row["source_json"])
        return source.model_copy(update={"from_cache": True})

    def set_cached_source(self, source: ExtractedSource) -> None:
        """Store an ExtractedSource in SQLite cache."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO source_cache (canonical_url, source_json, cached_at)
                VALUES (?, ?, ?)
                """,
                (source.canonical_url, source.model_dump_json(), now),
            )

    @staticmethod
    def _is_expired(cached_at_iso: str, ttl_hours: int) -> bool:
        try:
            cached_dt = datetime.fromisoformat(cached_at_iso)
            if cached_dt.tzinfo is None:
                cached_dt = cached_dt.replace(tzinfo=timezone.utc)
            return datetime.now(timezone.utc) - cached_dt > timedelta(hours=ttl_hours)
        except Exception:
            return True
