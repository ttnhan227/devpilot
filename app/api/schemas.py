"""Strict Pydantic v2 request, response, RAG, and error schemas."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ConfidenceLevel = Literal["high", "medium", "low"]


class HealthResponse(BaseModel):
    """Response payload for the GET /health endpoint."""

    status: Literal["ok"] = "ok"
    provider: str
    model: str
    active_workspace: str = ""


class Citation(BaseModel):
    """Source citation pointing to a retrieved chunk injected into a grounded answer."""

    source_path: str
    start_line: int
    end_line: int
    score: float


class AskRequest(BaseModel):
    """Request payload for the POST /api/v1/ask endpoint."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Developer question for DevPilot.",
    )
    project_context: str | None = Field(
        default=None,
        max_length=30000,
        description="Optional code, stack, or repository context.",
    )
    use_rag: bool = Field(
        default=False,
        description="Retrieve indexed chunks and ground the answer when true.",
    )
    top_k: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Maximum number of chunks to retrieve when use_rag is true.",
    )

    @field_validator("question")
    @classmethod
    def validate_question_not_blank(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank questions."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be blank")
        return cleaned


class StructuredAnswerPayload(BaseModel):
    """Strict schema validated directly against the raw JSON returned by the LLM."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(..., min_length=1)
    confidence: ConfidenceLevel
    key_points: list[str] = Field(
        ...,
        min_length=1,
        description="Concise user-facing bullet points supporting the answer.",
    )
    suggested_next_actions: list[str] = Field(default_factory=list)


class AskResponse(StructuredAnswerPayload):
    """Public response payload returned by POST /api/v1/ask."""

    provider: str
    model: str
    citations: list[Citation] = Field(default_factory=list)


class IngestRequest(BaseModel):
    """Request payload for POST /api/v1/ingest."""

    directory: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Local directory path to scan, chunk, embed, and index.",
    )
    extensions: list[str] | None = Field(
        default=None,
        description="Optional list of file extensions to index (e.g. ['.md', '.py']).",
    )

    @field_validator("directory")
    @classmethod
    def validate_directory_not_blank(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank directory paths."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("directory must not be blank")
        return cleaned


class IngestResponse(BaseModel):
    """Summary returned after indexing a directory."""

    files_indexed: int
    chunks_indexed: int
    skipped_files: int


class SearchRequest(BaseModel):
    """Request payload for POST /api/v1/search."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Natural-language or code search query.",
    )
    top_k: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Maximum number of ranked chunks to return.",
    )

    @field_validator("query")
    @classmethod
    def validate_query_not_blank(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank queries."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be blank")
        return cleaned


class SearchResultItem(BaseModel):
    """Single ranked chunk returned by POST /api/v1/search."""

    source_path: str
    start_line: int
    end_line: int
    score: float
    content: str


class SearchResponse(BaseModel):
    """Response payload for POST /api/v1/search."""

    query: str
    results: list[SearchResultItem]


class ErrorResponse(BaseModel):
    """Consistent structured error envelope returned on LLM failures."""

    error: str
    detail: str


class ToolStepRecord(BaseModel):
    """Audit record for a single tool invocation executed during an investigation."""

    step: int
    tool_name: str
    arguments: dict[str, object]
    ok: bool
    result_preview: str
    duration_ms: float


class InvestigateRequest(BaseModel):
    """Request payload for POST /api/v1/investigate."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Developer question for a multi-step tool-assisted investigation.",
    )
    conversation_id: str | None = Field(
        default=None,
        description="Optional existing conversation ID for multi-turn follow-up questions.",
    )
    max_steps: int | None = Field(
        default=None,
        ge=1,
        le=15,
        description="Optional step ceiling override (defaults to automatic depth detection, hard cap 15).",
    )
    allowed_tools: list[str] | None = Field(
        default=None,
        description="Optional tool subset; can only narrow the server's permission policy.",
    )

    @field_validator("question")
    @classmethod
    def validate_investigate_question_not_blank(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank investigation questions."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be blank")
        return cleaned


class InvestigateResponse(StructuredAnswerPayload):
    """Structured response returned by POST /api/v1/investigate."""

    conversation_id: str
    tool_trace: list[ToolStepRecord] = Field(default_factory=list)
    steps_used: int
    stopped_reason: Literal["completed", "max_steps_reached", "tool_budget_reached"]
    provider: str
    model: str


class ConversationTurnResponse(BaseModel):
    """Single user or assistant turn in a persisted investigation conversation."""

    role: Literal["user", "assistant"]
    content: str
    timestamp: str


class ConversationHistoryResponse(BaseModel):
    """Response payload for GET /api/v1/conversations/{conversation_id}."""

    conversation_id: str
    messages: list[ConversationTurnResponse]
    created_at: str
    updated_at: str


class EvalRunRequest(BaseModel):
    """Request payload for POST /api/v1/evals/run."""

    mode: Literal["offline", "live"] = Field(
        default="offline",
        description="Run deterministic offline evals (default) or live provider evals.",
    )


class WorkspaceItem(BaseModel):
    """Single selectable workspace entry returned by GET /api/v1/workspaces."""

    name: str
    path: str
    is_git_repo: bool
    active: bool
    custom: bool = False


class WorkspaceListResponse(BaseModel):
    """Response payload for workspace listing and selection endpoints."""

    base_dir: str
    active_workspace: str
    workspaces: list[WorkspaceItem]


class WorkspaceSelectRequest(BaseModel):
    """Request payload for POST /api/v1/workspaces/select."""

    workspace: str = Field(
        ...,
        min_length=1,
        description="Workspace folder name under WORKSPACES_BASE_DIR or allowed absolute path.",
    )

    @field_validator("workspace")
    @classmethod
    def validate_workspace_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("workspace must not be blank")
        return cleaned


class WorkspaceOpenRequest(BaseModel):
    """Request payload for POST /api/v1/workspaces/open."""

    path: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Full local path to any non-system project folder.",
    )

    @field_validator("path")
    @classmethod
    def validate_path_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("path must not be blank")
        return cleaned


class WorkspaceBrowseResponse(BaseModel):
    """Response payload for POST /api/v1/workspaces/browse."""

    cancelled: bool = False
    workspace_list: WorkspaceListResponse | None = None


class WorkspaceStats(BaseModel):
    """Aggregate file counts for the active workspace."""

    total_files: int
    source_files: int
    test_files: int
    doc_files: int
    top_extensions: dict[str, int]


class WorkspaceFinding(BaseModel):
    """Actionable deterministic finding surfaced by the workspace scanner."""

    severity: Literal["info", "warning"]
    title: str
    detail: str
    file_path: str | None = None
    suggested_prompt: str


class WorkspaceFileItem(BaseModel):
    """Key file entry for instant clicking in the Code Explorer."""

    path: str
    size_bytes: int


class WorkspaceRuntimeInfo(BaseModel):
    """Live provider and sandbox guardrail summary (never exposes API keys)."""

    provider: str
    model: str
    api_key_configured: bool
    max_steps: int
    allowed_tools: list[str] | None = None
    max_tool_calls_per_run: int


class WorkspaceReportResponse(BaseModel):
    """Rich deterministic workspace overview returned by GET /api/v1/workspaces/report."""

    workspace_name: str
    workspace_path: str
    git_branch: str | None = None
    summary: str
    technologies: list[str]
    integrations: list[str]
    stats: WorkspaceStats
    findings: list[WorkspaceFinding]
    suggested_prompts: list[str]
    key_files: list[WorkspaceFileItem]
    runtime: WorkspaceRuntimeInfo


class RuntimeSettingsResponse(BaseModel):
    """Sanitized runtime provider/model configuration (never exposes raw API keys)."""

    llm_provider: Literal["gemini", "openai", "openai-compatible"]
    llm_model: str
    llm_base_url: str | None = None
    has_api_key: bool
    api_key_masked: str | None = None
    agent_max_steps: int


class RuntimeSettingsUpdateRequest(BaseModel):
    """Partial in-memory runtime settings update from the Workbench Settings modal."""

    llm_provider: Literal["gemini", "openai", "openai-compatible"] | None = None
    llm_model: str | None = None
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    clear_api_key: bool = False
    agent_max_steps: int | None = Field(default=None, ge=1, le=10)
    persist_to_env: bool = False
