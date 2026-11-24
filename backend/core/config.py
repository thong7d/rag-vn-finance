"""
config.py — Pydantic Settings for FastAPI backend.
All values are loaded from environment variables (set in Render dashboard).
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal
from pydantic import model_validator, Field
from urllib.parse import urlparse, urlencode, parse_qs, urlunparse

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    environment: Literal["development", "test", "production"] = "development"
    max_concurrent_inferences: int = Field(4, ge=1, le=4)
    guest_requests_per_minute: int = Field(8, ge=1, le=1000)
    ip_requests_per_minute: int = Field(20, ge=1, le=1000)
    daily_token_budget: int = Field(5_000_000, ge=1, le=10_000_000_000)
    guest_daily_token_budget: int = Field(1_000_000, ge=1, le=10_000_000_000)
    max_input_bytes: int = Field(24_000, ge=20_000, le=48_000)
    embedding_timeout_seconds: float = Field(15, gt=0, le=20)
    provider_timeout_seconds: float = Field(8, gt=0, le=15)
    request_deadline_seconds: float = Field(60, gt=0, le=60)
    startup_timeout_seconds: float = Field(120, gt=0, le=300)
    session_secret: str = ""
    admin_api_key: str = ""
    session_ttl_seconds: int = Field(30 * 24 * 3600, ge=60, le=30 * 24 * 3600)
    release_deployment_path: Path | None = None
    release_deployment_sha256: str | None = Field(None, pattern=r"^[0-9a-f]{64}$")
    release_cache_dir: Path = Path("/tmp/finance-news-releases")

    @model_validator(mode="after")
    def validate_security(self):
        if (self.release_deployment_path is None) != (self.release_deployment_sha256 is None):
            raise ValueError("Release deployment path and checksum must be configured together")
        if self.environment == "production":
            if len(self.session_secret) < 32:
                raise ValueError("Production SESSION_SECRET must contain at least 32 characters")
            if "*" in self.cors_origins:
                raise ValueError("Production origins must be explicit")
        return self

    # ── API Keys ─────────────────────────────────────────────────────────────
    openrouter_api_key: str = ""
    gemini_api_key: str = ""
    gemini_api_key_2: str | None = None
    mistral_api_key: str = ""
    cohere_api_key: str = ""
    hf_token: str = ""
    hf_embedding_space: str = "thong7d/e5-embedding-api"

    # ── Qdrant Cloud ──────────────────────────────────────────────────────────
    qdrant_url: str = ""
    qdrant_api_key: str = ""

    # ── BM25 on HuggingFace Hub ───────────────────────────────────────────────
    hf_bm25_repo: str = "thong7d/rag-vn-finance-bm25"
    chunk_strategy: str = "sentence_aware"

    # ── Retrieval ─────────────────────────────────────────────────────────────
    top_k_hybrid: int = 30        # candidates sent to Cohere Reranker
    top_k_rerank: int = 5         # final passages sent to LLM
    rrf_k: int = 60

    # ── Generation ───────────────────────────────────────────────────────────
    generation_max_tokens: int = Field(1024, ge=1, le=2048)
    generation_temperature: float = 0.2

    # ── Query Decomposition ──────────────────────────────────────────────────
    decompose_max_subqueries: int = Field(3, ge=1, le=3)
    retrieval_parallel_queries: int = Field(2, ge=1, le=3)

    # ── CORS ─────────────────────────────────────────────────────────────────
    # Comma-separated list; set to your Vercel domain on production
    allowed_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # ── Database (PostgreSQL / Neon Serverless) ───────────────────────────────
    database_url: str | None = None
    database_migration_url: str | None = None
    database_ssl: bool = True

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore", hide_input_in_errors=True)

    @property
    def async_database_url(self) -> str | None:
        """
        Convert DATABASE_URL to asyncpg-compatible format:
          1. Switch scheme to postgresql+asyncpg://
          2. Strip params unsupported by asyncpg (sslmode, channel_binding)
             SSL is handled separately via connect_args in engine.py.
        """
        if not self.database_url:
            return None
        url = self.database_url
        # Switch scheme
        if url.startswith("postgresql://"):
            url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
        elif url.startswith("postgres://"):
            url = url.replace("postgres://", "postgresql+asyncpg://", 1)

        # Strip asyncpg-incompatible query params (libpq-only)
        _STRIP_PARAMS = {"sslmode", "channel_binding"}
        parsed = urlparse(url)
        qs = parse_qs(parsed.query, keep_blank_values=True)
        filtered_qs = {k: v for k, v in qs.items() if k not in _STRIP_PARAMS}
        clean_query = urlencode(filtered_qs, doseq=True)
        cleaned = parsed._replace(query=clean_query)
        return urlunparse(cleaned)

    @property
    def cors_origins(self) -> list[str]:
        if self.allowed_origins == "*":
            return ["*"]
        return [o.strip() for o in self.allowed_origins.split(",")]


@lru_cache()
def get_settings() -> Settings:
    """Cached singleton — called at import time by services."""
    return Settings()
