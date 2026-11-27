"""Configuration and depth-mode profiles for Seek."""

from __future__ import annotations

import os
from typing import Optional

from pydantic import BaseModel, Field

from seek.models import DepthMode


class ResearchConfig(BaseModel):
    """Execution limits, search preferences, and API budget controls."""

    depth: DepthMode = DepthMode.STANDARD
    model_name: str = "gemini-3.8-flash"
    temperature: float = 0.0

    # Execution & budget limits (enforced by SeekEngine)
    max_searches: int = Field(default=6, ge=1, le=50)
    max_sources: int = Field(default=6, ge=1, le=50)
    max_iterations: int = Field(default=2, ge=1, le=10)
    max_llm_calls: int = Field(default=6, ge=1, le=40)
    max_tokens: int = Field(default=40_000, ge=500, le=500_000)
    timeout_seconds: float = Field(default=120.0, ge=5.0, le=1800.0)

    # Content & HTTP limits
    max_content_chars: int = Field(default=6000, ge=500, le=50_000)
    max_fetch_bytes: int = Field(default=1_500_000, ge=10_000, le=10_000_000)
    http_timeout_seconds: float = Field(default=12.0, ge=2.0, le=60.0)
    max_redirects: int = Field(default=3, ge=0, le=10)

    # Search & domain controls
    search_providers: list[str] = Field(default_factory=lambda: ["duckduckgo", "wikipedia"])
    include_domains: list[str] = Field(default_factory=list)
    exclude_domains: list[str] = Field(default_factory=list)

    # Persistence & output
    use_cache: bool = True
    cache_ttl_hours: int = Field(default=24, ge=0, le=720)
    db_path: str = "seek_memory.db"
    output_dir: str = "reports"
    log_dir: str = "logs"

    # Optional token pricing (USD per 1M tokens) for cost estimation
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0


DEPTH_PRESETS: dict[DepthMode, dict] = {
    DepthMode.QUICK: {
        "max_searches": 2,
        "max_sources": 3,
        "max_iterations": 1,
        "max_llm_calls": 2,
        "max_tokens": 12_000,
        "timeout_seconds": 45.0,
        "max_content_chars": 3500,
    },
    DepthMode.STANDARD: {
        "max_searches": 6,
        "max_sources": 6,
        "max_iterations": 2,
        "max_llm_calls": 6,
        "max_tokens": 40_000,
        "timeout_seconds": 120.0,
        "max_content_chars": 6000,
    },
    DepthMode.DEEP: {
        "max_searches": 12,
        "max_sources": 12,
        "max_iterations": 3,
        "max_llm_calls": 12,
        "max_tokens": 90_000,
        "timeout_seconds": 300.0,
        "max_content_chars": 8000,
    },
    DepthMode.CUSTOM: {},
}


def build_config(
    depth: DepthMode | str = DepthMode.STANDARD,
    *,
    model_name: Optional[str] = None,
    max_searches: Optional[int] = None,
    max_sources: Optional[int] = None,
    max_iterations: Optional[int] = None,
    max_llm_calls: Optional[int] = None,
    max_tokens: Optional[int] = None,
    timeout_seconds: Optional[float] = None,
    include_domains: Optional[list[str]] = None,
    exclude_domains: Optional[list[str]] = None,
    use_cache: bool = True,
    db_path: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> ResearchConfig:
    """Build a ResearchConfig from a depth preset plus explicit overrides."""
    mode = DepthMode(depth) if isinstance(depth, str) else depth
    params: dict = {"depth": mode}
    params.update(DEPTH_PRESETS.get(mode, {}))

    env_model = os.getenv("SEEK_GEMINI_MODEL")
    if model_name:
        params["model_name"] = model_name
    elif env_model:
        params["model_name"] = env_model

    overrides = {
        "max_searches": max_searches,
        "max_sources": max_sources,
        "max_iterations": max_iterations,
        "max_llm_calls": max_llm_calls,
        "max_tokens": max_tokens,
        "timeout_seconds": timeout_seconds,
        "include_domains": include_domains,
        "exclude_domains": exclude_domains,
        "use_cache": use_cache,
        "db_path": db_path,
        "output_dir": output_dir,
    }
    for key, value in overrides.items():
        if value is not None:
            params[key] = value

    env_in_cost = os.getenv("SEEK_INPUT_COST_PER_1M")
    env_out_cost = os.getenv("SEEK_OUTPUT_COST_PER_1M")
    if env_in_cost:
        params["input_cost_per_1m"] = float(env_in_cost)
    if env_out_cost:
        params["output_cost_per_1m"] = float(env_out_cost)

    return ResearchConfig(**params)
