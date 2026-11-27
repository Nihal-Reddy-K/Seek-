"""Pydantic data models for Seek research workflows and reports."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class DepthMode(str, Enum):
    """Supported research depth profiles."""

    QUICK = "quick"
    STANDARD = "standard"
    DEEP = "deep"
    CUSTOM = "custom"


class ResearchResponse(BaseModel):
    """Legacy-compatible summary response preserved from the original tutorial."""

    topic: str
    summary: str
    sources: list[str] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)


class Subtask(BaseModel):
    """Focused research subtask generated during planning."""

    id: str
    question: str
    search_queries: list[str] = Field(default_factory=list)
    evidence_needed: str = ""
    completed: bool = False


class ResearchPlan(BaseModel):
    """Structured plan decomposing a user's research question."""

    original_query: str
    intent: str
    complexity: Literal["simple", "moderate", "complex"] = "moderate"
    subtasks: list[Subtask] = Field(default_factory=list)
    rationale: str = ""


class SearchResult(BaseModel):
    """Normalized result returned by a search provider."""

    title: str
    url: str
    snippet: str = ""
    provider: str = "unknown"
    published_date: Optional[str] = None
    domain: str = ""
    rank: int = 0


class ExtractedSource(BaseModel):
    """Cleaned content and metadata extracted from a retrieved webpage or API."""

    url: str
    canonical_url: str
    title: str = ""
    author: Optional[str] = None
    published_date: Optional[str] = None
    domain: str = ""
    provider: str = "web"
    content: str = ""
    content_length: int = 0
    truncated: bool = False
    fetched_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    injection_warnings: list[str] = Field(default_factory=list)
    from_cache: bool = False


class SourceEvaluation(BaseModel):
    """Explainable qualitative evaluation of a source (no arbitrary numeric scores)."""

    url: str
    title: str
    publisher_or_author: str = "Unknown"
    source_type: Literal["primary", "secondary", "reference", "unknown"] = "unknown"
    relevance: Literal["high", "medium", "low"] = "medium"
    freshness: str = "Publication date unavailable"
    supporting_evidence_quality: str = ""
    limitations_and_bias: str = ""
    usefulness_summary: str = ""


class EvidenceItem(BaseModel):
    """Traceable factual claim or inference linked to a source URL and passage."""

    claim: str
    evidence_type: Literal["direct_evidence", "inference"] = "direct_evidence"
    supporting_passage: str
    source_url: str
    source_title: str = ""
    citation_id: Optional[int] = None
    subtask_id: Optional[str] = None


class Contradiction(BaseModel):
    """Identified disagreement or tension between sources."""

    topic: str
    position_a: str
    sources_a: list[str] = Field(default_factory=list)
    position_b: str
    sources_b: list[str] = Field(default_factory=list)
    analysis: str
    disagreement_type: Literal[
        "genuine_contradiction",
        "definition_difference",
        "temporal_change",
        "context_or_scope",
    ] = "context_or_scope"


class ReferenceEntry(BaseModel):
    """Numbered reference entry for report generation."""

    index: int
    title: str
    url: str
    domain: str = ""
    author: Optional[str] = None
    published_date: Optional[str] = None
    source_type: str = "unknown"


class ExecutionMetrics(BaseModel):
    """Engineering observability metrics for a single research run."""

    run_id: str
    query: str
    depth: str
    started_at: str
    finished_at: Optional[str] = None
    duration_seconds: float = 0.0
    subtasks_count: int = 0
    search_queries: list[str] = Field(default_factory=list)
    providers_used: list[str] = Field(default_factory=list)
    results_found: int = 0
    sources_fetched: int = 0
    sources_rejected: int = 0
    rejected_reasons: list[str] = Field(default_factory=list)
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    iterations: int = 0
    cache_hits: int = 0
    retries: int = 0
    errors: list[str] = Field(default_factory=list)
    budget_exhausted: bool = False
    budget_stop_reason: Optional[str] = None


class ResearchReport(BaseModel):
    """Full structured research report with provenance, contradictions, and metrics."""

    report_id: str
    title: str
    research_question: str
    depth: str
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    partial: bool = False
    partial_reason: Optional[str] = None
    executive_summary: str
    scope_and_methodology: str
    research_findings: list[str] = Field(default_factory=list)
    detailed_analysis: str
    evidence_items: list[EvidenceItem] = Field(default_factory=list)
    source_evaluations: list[SourceEvaluation] = Field(default_factory=list)
    contradictions: list[Contradiction] = Field(default_factory=list)
    limitations_and_uncertainties: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    conclusions: str
    references: list[ReferenceEntry] = Field(default_factory=list)
    metrics: Optional[ExecutionMetrics] = None
