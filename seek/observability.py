"""Engineering observability: execution metrics, secret-safe structured logs, and progress output."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from seek.models import ExecutionMetrics
from seek.security import redact_secrets


class RunObserver:
    """Tracks metrics, emits terminal progress, and writes redacted JSONL logs."""

    def __init__(
        self,
        *,
        run_id: str,
        query: str,
        depth: str,
        log_dir: str | Path = "logs",
        quiet: bool = False,
    ) -> None:
        self._start_monotonic = time.monotonic()
        self.quiet = quiet
        self.log_dir = Path(log_dir)
        self.metrics = ExecutionMetrics(
            run_id=run_id,
            query=query,
            depth=depth,
            started_at=datetime.now(timezone.utc).isoformat(),
        )

    def progress(self, stage: str, message: str) -> None:
        """Print readable progress to stderr/stdout unless quiet."""
        safe_msg = redact_secrets(message)
        if not self.quiet:
            print(f"[Seek | {stage}] {safe_msg}", file=sys.stdout, flush=True)

    def record_query(self, query: str, providers: list[str], results_count: int, retries: int = 0) -> None:
        self.metrics.search_queries.append(query)
        for p in providers:
            if p not in self.metrics.providers_used:
                self.metrics.providers_used.append(p)
        self.metrics.results_found += results_count
        self.metrics.retries += retries

    def record_source_fetched(self, from_cache: bool = False) -> None:
        self.metrics.sources_fetched += 1
        if from_cache:
            self.metrics.cache_hits += 1

    def record_source_rejected(self, reason: str) -> None:
        self.metrics.sources_rejected += 1
        self.metrics.rejected_reasons.append(redact_secrets(reason)[:200])

    def record_llm_call(
        self,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        input_cost_per_1m: float = 0.0,
        output_cost_per_1m: float = 0.0,
    ) -> None:
        self.metrics.llm_calls += 1
        self.metrics.prompt_tokens += prompt_tokens
        self.metrics.completion_tokens += completion_tokens
        resolved_total = total_tokens or (prompt_tokens + completion_tokens)
        self.metrics.total_tokens += resolved_total
        if input_cost_per_1m or output_cost_per_1m:
            self.metrics.estimated_cost_usd += (
                (prompt_tokens / 1_000_000.0) * input_cost_per_1m
                + (completion_tokens / 1_000_000.0) * output_cost_per_1m
            )

    def record_error(self, error: str) -> None:
        self.metrics.errors.append(redact_secrets(error)[:300])

    def finish(
        self,
        *,
        budget_exhausted: bool = False,
        budget_stop_reason: Optional[str] = None,
    ) -> ExecutionMetrics:
        self.metrics.finished_at = datetime.now(timezone.utc).isoformat()
        self.metrics.duration_seconds = round(time.monotonic() - self._start_monotonic, 3)
        self.metrics.budget_exhausted = budget_exhausted
        self.metrics.budget_stop_reason = budget_stop_reason
        self._write_log()
        return self.metrics

    def _write_log(self) -> None:
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log_file = self.log_dir / "seek_runs.jsonl"
            payload = self.metrics.model_dump()
            serialized = redact_secrets(json.dumps(payload, ensure_ascii=False))
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(serialized + "\n")
        except Exception:
            # Never fail a research run due to log file write issues
            pass
