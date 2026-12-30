"""Tool registry bridging WorkspaceToolbox and optional RAGService with permissions & timeouts."""

import asyncio
import json
import time
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app.agents.permissions import ToolPermissionError, ToolPermissionPolicy
from app.core.tracing import record_span, record_tool_outcome, sanitize_detail
from app.mcp.tools import ToolSecurityError, WorkspaceToolbox
from app.retrieval.rag_service import RAGService
from app.services.llm_client import LLMError, ToolDefinition

_PREVIEW_MAX_CHARS = 240


class _ListFilesArgs(BaseModel):
    subpath: str = "."
    pattern: str = "*"


class _ReadFileArgs(BaseModel):
    path: str
    start_line: int = Field(default=1, ge=1)
    end_line: int = Field(default=200, ge=1)


class _SearchCodeArgs(BaseModel):
    query: str = Field(..., min_length=1)
    subpath: str = "."
    file_glob: str = "*"
    case_sensitive: bool = False


class _ProjectOverviewArgs(BaseModel):
    pass


class _GitDiffArgs(BaseModel):
    max_chars: int = Field(default=8000, ge=200, le=32000)


class _SearchDocsArgs(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)


class ToolExecutionOutcome(BaseModel):
    """Structured result returned from ToolRegistry.execute() without raising tool exceptions."""

    ok: bool
    output_json: str
    result_preview: str
    duration_ms: float


def _truncate_text(text: str, limit: int) -> str:
    """Truncate text cleanly to a character cap."""
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 16)] + "... [truncated]"


def _build_definitions(include_search_docs: bool) -> list[ToolDefinition]:
    """Return canonical JSON Schema tool definitions convertible to Gemini and OpenAI formats."""
    defs = [
        ToolDefinition(
            name="list_files",
            description="List non-ignored, non-sensitive files under subpath matching a glob pattern.",
            parameters={
                "type": "object",
                "properties": {
                    "subpath": {
                        "type": "string",
                        "description": "Relative directory inside the workspace (default '.').",
                    },
                    "pattern": {
                        "type": "string",
                        "description": "Filename or path glob pattern (default '*').",
                    },
                },
                "required": [],
            },
        ),
        ToolDefinition(
            name="read_file",
            description="Read a bounded UTF-8 line range (max 300 lines span) from a workspace file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path to the file inside the workspace.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "1-based start line (default 1).",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "1-based inclusive end line (default 200).",
                    },
                },
                "required": ["path"],
            },
        ),
        ToolDefinition(
            name="search_code",
            description="Search UTF-8 workspace files for matching lines up to the configured cap.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Substring to search for.",
                    },
                    "subpath": {
                        "type": "string",
                        "description": "Relative directory or file to search (default '.').",
                    },
                    "file_glob": {
                        "type": "string",
                        "description": "Glob filter for filenames (default '*').",
                    },
                    "case_sensitive": {
                        "type": "boolean",
                        "description": "Match exact letter case when true (default false).",
                    },
                },
                "required": ["query"],
            },
        ),
        ToolDefinition(
            name="project_overview",
            description="Return a read-only summary of directories, file extensions, manifests, stacks, and git branch.",
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
            },
        ),
        ToolDefinition(
            name="git_status_and_diff",
            description="Inspect uncommitted git status (--short), diff --stat, and a truncated git diff patch (read-only).",
            parameters={
                "type": "object",
                "properties": {
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum characters of diff patch to return (default 8000).",
                    },
                },
                "required": [],
            },
        ),
    ]

    if include_search_docs:
        defs.append(
            ToolDefinition(
                name="search_docs",
                description="Run semantic vector search over documents previously indexed with /api/v1/ingest.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural-language or technical search query.",
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Maximum number of ranked chunks to return (default 4).",
                        },
                    },
                    "required": ["query"],
                },
            )
        )

    return defs


class ToolRegistry:
    """Validates and executes read-only developer tools with permission policy and timeouts."""

    def __init__(
        self,
        toolbox: WorkspaceToolbox,
        rag_service: RAGService | None = None,
        *,
        permission_policy: ToolPermissionPolicy | None = None,
        tool_timeout_seconds: float = 10.0,
        max_observation_chars: int = 8000,
    ) -> None:
        if tool_timeout_seconds <= 0:
            raise ValueError("tool_timeout_seconds must be > 0")
        self.toolbox = toolbox
        self.rag_service = rag_service
        self.permission_policy = permission_policy or ToolPermissionPolicy()
        self.tool_timeout_seconds = tool_timeout_seconds
        self.max_observation_chars = max_observation_chars
        self._definitions = _build_definitions(include_search_docs=rag_service is not None)

    def definitions(self, policy: ToolPermissionPolicy | None = None) -> list[ToolDefinition]:
        """Return canonical tool definitions filtered by the active permission policy."""
        effective = policy or self.permission_policy
        return effective.filter_definitions(self._definitions)

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        policy: ToolPermissionPolicy | None = None,
        calls_so_far: int = 0,
    ) -> ToolExecutionOutcome:
        """Execute a named tool safely with permission checks, timeout guard, and tracing."""
        raw_args = arguments if isinstance(arguments, dict) else {}
        effective = policy or self.permission_policy
        started = time.perf_counter()

        try:
            effective.check_tool_allowed(name, calls_so_far=calls_so_far)
            payload = await asyncio.wait_for(
                self._dispatch(name, raw_args),
                timeout=self.tool_timeout_seconds,
            )
            serialized = json.dumps(payload, ensure_ascii=False)
            bounded = _truncate_text(serialized, self.max_observation_chars)
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            record_tool_outcome(ok=True)
            record_span(
                name=f"tool:{name}",
                kind="tool",
                duration_ms=duration_ms,
                ok=True,
                detail=f"bytes={len(serialized)}",
            )
            return ToolExecutionOutcome(
                ok=True,
                output_json=bounded,
                result_preview=sanitize_detail(
                    _truncate_text(bounded, _PREVIEW_MAX_CHARS),
                    max_len=_PREVIEW_MAX_CHARS,
                ),
                duration_ms=duration_ms,
            )
        except TimeoutError:
            error_name = "ToolTimeoutError"
            error_detail = f"Tool '{name}' exceeded timeout of {self.tool_timeout_seconds}s."
            return self._record_error(name, started, error_name, error_detail)
        except (
            ToolPermissionError,
            ToolSecurityError,
            FileNotFoundError,
            ValueError,
            ValidationError,
            LLMError,
        ) as exc:
            return self._record_error(name, started, type(exc).__name__, str(exc))

    def _record_error(
        self,
        name: str,
        started: float,
        error_name: str,
        error_detail: str,
    ) -> ToolExecutionOutcome:
        """Build a structured failure observation and record trace span metadata."""
        error_payload = {
            "error": error_name,
            "detail": error_detail,
        }
        serialized = json.dumps(error_payload, ensure_ascii=False)
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        record_tool_outcome(ok=False)
        record_span(
            name=f"tool:{name}",
            kind="tool",
            duration_ms=duration_ms,
            ok=False,
            detail=f"{error_name}: {error_detail}",
        )
        return ToolExecutionOutcome(
            ok=False,
            output_json=serialized,
            result_preview=sanitize_detail(
                _truncate_text(serialized, _PREVIEW_MAX_CHARS),
                max_len=_PREVIEW_MAX_CHARS,
            ),
            duration_ms=duration_ms,
        )

    async def _dispatch(self, name: str, raw_args: dict[str, Any]) -> dict[str, Any]:
        """Validate tool arguments and call the underlying read-only tool."""
        if name == "list_files":
            args = _ListFilesArgs.model_validate(raw_args)
            result = await asyncio.to_thread(
                self.toolbox.list_files,
                subpath=args.subpath,
                pattern=args.pattern,
            )
            return result.model_dump()

        if name == "read_file":
            args = _ReadFileArgs.model_validate(raw_args)
            result = await asyncio.to_thread(
                self.toolbox.read_file,
                path=args.path,
                start_line=args.start_line,
                end_line=args.end_line,
            )
            return result.model_dump()

        if name == "search_code":
            args = _SearchCodeArgs.model_validate(raw_args)
            result = await asyncio.to_thread(
                self.toolbox.search_code,
                query=args.query,
                subpath=args.subpath,
                file_glob=args.file_glob,
                case_sensitive=args.case_sensitive,
            )
            return result.model_dump()

        if name == "project_overview":
            _ProjectOverviewArgs.model_validate(raw_args)
            result = await asyncio.to_thread(self.toolbox.project_overview)
            return result.model_dump()

        if name == "git_status_and_diff":
            args = _GitDiffArgs.model_validate(raw_args)
            result = await asyncio.to_thread(
                self.toolbox.git_status_and_diff,
                max_chars=args.max_chars,
            )
            return result.model_dump()

        if name == "search_docs":
            if self.rag_service is None:
                raise ValueError("search_docs tool is not enabled for this session.")
            args = _SearchDocsArgs.model_validate(raw_args)
            chunks = await self.rag_service.search(
                query=args.query,
                top_k=args.top_k,
                workspace_id=str(self.toolbox.workspace_root),
            )
            return {
                "query": args.query,
                "results": [
                    {
                        "source_path": chunk.source_path,
                        "start_line": chunk.start_line,
                        "end_line": chunk.end_line,
                        "score": round(chunk.score, 6),
                        "content": chunk.content,
                    }
                    for chunk in chunks
                ],
            }

        raise ValueError(f"Unknown tool '{name}'.")
