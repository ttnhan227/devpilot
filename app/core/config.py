"""Application settings loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"

ProviderName = Literal["gemini", "openai", "openai-compatible"]


class Settings(BaseSettings):
    """Typed runtime configuration for DevPilot."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DevPilot"
    app_version: str = "1.0.0"
    log_level: str = "INFO"

    llm_provider: ProviderName = "gemini"
    llm_api_key: str | None = None
    llm_model: str = "gemini-3.5-flash-lite"
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_base_url: str | None = None

    # Day 2 — RAG settings (optional DATABASE_URL falls back to InMemoryVectorStore)
    database_url: str | None = None
    embedding_model: str | None = None
    embedding_dimensions: int = Field(default=768, gt=0)
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=120, ge=0)
    rag_top_k: int = Field(default=4, gt=0)
    rag_max_file_bytes: int = Field(default=524288, gt=0)

    # Security hardening (localhost host/origin guards & outbound base URL policy)
    allow_private_llm_urls: bool = False
    allowed_hosts: str = "127.0.0.1,localhost,testserver,*.localhost"
    allowed_origins: str | None = None

    # Day 3 — MCP read-only workspace tools
    workspace_root: str = "."
    workspaces_base_dir: str | None = None
    mcp_max_file_bytes: int = Field(default=65536, gt=0)
    mcp_max_search_results: int = Field(default=50, gt=0)

    # Day 4 — Bounded investigation agent
    agent_max_steps: int = Field(default=5, ge=1, le=10)
    agent_max_history_messages: int = Field(default=20, ge=2, le=100)

    # Day 5 — Reliability, permissions & structured tracing
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_retry_base_delay_seconds: float = Field(default=0.2, ge=0.0)
    agent_allowed_tools: str | None = None
    agent_max_tool_calls_per_run: int = Field(default=12, ge=1, le=50)
    agent_tool_timeout_seconds: float = Field(default=10.0, gt=0.0)
    trace_max_entries: int = Field(default=200, ge=10, le=2000)

    @model_validator(mode="after")
    def validate_chunk_settings(self) -> "Settings":
        """Ensure chunk_overlap is strictly smaller than chunk_size."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    @property
    def has_api_key(self) -> bool:
        """Return True when a non-blank LLM API key is configured."""
        return bool(self.llm_api_key and self.llm_api_key.strip())

    @property
    def has_database_url(self) -> bool:
        """Return True when a non-blank PostgreSQL DATABASE_URL is configured."""
        return bool(self.database_url and self.database_url.strip())

    @property
    def resolved_base_url(self) -> str:
        """Return the effective API base URL without a trailing slash."""
        if self.llm_base_url and self.llm_base_url.strip():
            return self.llm_base_url.strip().rstrip("/")
        if self.llm_provider == "gemini":
            return DEFAULT_GEMINI_BASE_URL
        return DEFAULT_OPENAI_BASE_URL

    @property
    def resolved_embedding_model(self) -> str:
        """Return the configured embedding model or the provider default."""
        if self.embedding_model and self.embedding_model.strip():
            return self.embedding_model.strip()
        if self.llm_provider == "gemini":
            return DEFAULT_GEMINI_EMBEDDING_MODEL
        return DEFAULT_OPENAI_EMBEDDING_MODEL

    @property
    def resolved_workspace_root(self) -> Path:
        """Return the resolved absolute path of the sandboxed MCP workspace root."""
        return Path(self.workspace_root).resolve()

    @property
    def resolved_workspaces_base_dir(self) -> Path:
        """Return the base directory containing selectable sibling workspaces."""
        if self.workspaces_base_dir and self.workspaces_base_dir.strip():
            return Path(self.workspaces_base_dir.strip()).resolve()
        return self.resolved_workspace_root.parent

    @property
    def parsed_agent_allowed_tools(self) -> frozenset[str] | None:
        """Parse comma-separated AGENT_ALLOWED_TOOLS into a frozenset, or None if unrestricted."""
        if not self.agent_allowed_tools or not self.agent_allowed_tools.strip():
            return None
        names = {part.strip() for part in self.agent_allowed_tools.split(",") if part.strip()}
        return frozenset(names) if names else None

    @property
    def parsed_allowed_hosts(self) -> list[str]:
        """Parse comma-separated ALLOWED_HOSTS for TrustedHostMiddleware."""
        hosts = [part.strip() for part in self.allowed_hosts.split(",") if part.strip()]
        return hosts or ["127.0.0.1", "localhost", "testserver", "*.localhost"]

    @property
    def parsed_allowed_origins(self) -> frozenset[str]:
        """Parse optional comma-separated ALLOWED_ORIGINS for mutating API requests."""
        if not self.allowed_origins or not self.allowed_origins.strip():
            return frozenset()
        return frozenset(
            part.strip().rstrip("/")
            for part in self.allowed_origins.split(",")
            if part.strip()
        )


@lru_cache
def _load_base_settings() -> Settings:
    """Load and cache base Settings from environment variables and .env."""
    return Settings()


def get_settings() -> Settings:
    """Return effective Settings with any active in-memory runtime overrides applied."""
    from app.core.runtime_settings import get_runtime_settings_store

    return get_runtime_settings_store().apply_to(_load_base_settings())
