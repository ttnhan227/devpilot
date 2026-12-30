"""FastAPI route definitions for DevPilot."""

import asyncio
from collections.abc import AsyncIterator
import json
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse

from app.agents import (
    ConversationStore,
    InvestigationAgent,
    get_conversation_store,
    get_investigation_agent,
)
from app.api.schemas import (
    AskRequest,
    AskResponse,
    ConversationHistoryResponse,
    ConversationTurnResponse,
    ErrorResponse,
    EvalRunRequest,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    InvestigateRequest,
    InvestigateResponse,
    RuntimeSettingsResponse,
    RuntimeSettingsUpdateRequest,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
    WorkspaceBrowseResponse,
    WorkspaceItem,
    WorkspaceListResponse,
    WorkspaceOpenRequest,
    WorkspaceReportResponse,
    WorkspaceSelectRequest,
)
from app.core.config import Settings, get_settings
from app.core.runtime_settings import (
    RuntimeSettingsStore,
    get_runtime_settings_store,
    mask_api_key,
    persist_settings_to_env,
)
from app.core.tracing import (
    RequestTrace,
    TraceStore,
    TraceSummaryResponse,
    bind_trace,
    defer_current_trace,
    end_trace,
    get_trace_store,
    record_error_code,
    sanitize_detail,
)
from app.core.workspaces import (
    WorkspaceManager,
    WorkspaceNotAllowedError,
    get_workspace_manager,
    pick_folder_native,
)
from app.evals import EvalReport, EvaluationRunner
from app.mcp.inspector import inspect_workspace
from app.mcp.tools import ListFilesResult, ReadFileResult, ToolSecurityError, WorkspaceToolbox
from app.retrieval import RAGService, get_rag_service
from app.services import LLMClient, LLMError, get_llm_client

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health(
    settings: Settings = Depends(get_settings),
    workspace_manager: WorkspaceManager = Depends(get_workspace_manager),
) -> HealthResponse:
    """Report service health, active LLM provider configuration, and active workspace."""
    return HealthResponse(
        status="ok",
        provider=settings.llm_provider,
        model=settings.llm_model,
        active_workspace=workspace_manager.active_workspace.name,
    )


@router.post(
    "/api/v1/ask",
    response_model=AskResponse,
    tags=["ask"],
    responses={
        502: {"model": ErrorResponse, "description": "Malformed LLM JSON or upstream error."},
        503: {"model": ErrorResponse, "description": "LLM API key is not configured."},
        504: {"model": ErrorResponse, "description": "LLM request timed out."},
    },
)
async def ask(
    payload: AskRequest,
    client: LLMClient = Depends(get_llm_client),
    rag_service: RAGService = Depends(get_rag_service),
    workspace_manager: WorkspaceManager = Depends(get_workspace_manager),
) -> AskResponse:
    """Ask a developer question, optionally grounded with retrieved RAG citations."""
    if not payload.use_rag:
        return await client.ask(payload)

    grounded_context, citations = await rag_service.build_grounded_context(
        question=payload.question,
        existing_context=payload.project_context,
        top_k=payload.top_k,
        workspace_id=str(workspace_manager.active_workspace),
    )
    enriched_request = payload.model_copy(update={"project_context": grounded_context})
    response = await client.ask(enriched_request)
    return response.model_copy(update={"citations": citations})


@router.post(
    "/api/v1/ingest",
    response_model=IngestResponse,
    tags=["rag"],
    responses={
        400: {"model": ErrorResponse, "description": "Directory does not exist or is invalid."},
        403: {"model": ErrorResponse, "description": "Directory escapes the active workspace."},
        502: {"model": ErrorResponse, "description": "Malformed embedding or upstream error."},
        503: {"model": ErrorResponse, "description": "LLM API key is not configured."},
        504: {"model": ErrorResponse, "description": "Embedding request timed out."},
    },
)
async def ingest(
    payload: IngestRequest,
    rag_service: RAGService = Depends(get_rag_service),
    workspace_manager: WorkspaceManager = Depends(get_workspace_manager),
) -> IngestResponse:
    """Chunk, embed, and upsert UTF-8 files from a directory strictly inside the active workspace."""
    cleaned_dir = payload.directory.strip()
    if cleaned_dir.startswith(("\\\\", "//")):
        raise WorkspaceNotAllowedError(f"UNC or network path is not allowed: {payload.directory}")

    toolbox = WorkspaceToolbox(workspace_manager.active_workspace)
    try:
        resolved_target = toolbox.resolve_safe_path(cleaned_dir, check_sensitive=False)
    except ToolSecurityError as exc:
        raise WorkspaceNotAllowedError(str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        return await rag_service.ingest_directory(
            directory=str(resolved_target),
            extensions=payload.extensions,
            workspace_id=str(workspace_manager.active_workspace),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/api/v1/search",
    response_model=SearchResponse,
    tags=["rag"],
    responses={
        502: {"model": ErrorResponse, "description": "Malformed embedding or upstream error."},
        503: {"model": ErrorResponse, "description": "LLM API key is not configured."},
        504: {"model": ErrorResponse, "description": "Embedding request timed out."},
    },
)
async def search(
    payload: SearchRequest,
    rag_service: RAGService = Depends(get_rag_service),
    workspace_manager: WorkspaceManager = Depends(get_workspace_manager),
) -> SearchResponse:
    """Embed a query and return top-K semantically similar chunks for the active workspace."""
    chunks = await rag_service.search(
        query=payload.query,
        top_k=payload.top_k,
        workspace_id=str(workspace_manager.active_workspace),
    )
    return SearchResponse(
        query=payload.query,
        results=[
            SearchResultItem(
                source_path=chunk.source_path,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                score=round(chunk.score, 6),
                content=chunk.content,
            )
            for chunk in chunks
        ],
    )


@router.post(
    "/api/v1/investigate",
    response_model=InvestigateResponse,
    tags=["agent"],
    responses={
        502: {"model": ErrorResponse, "description": "Malformed LLM response or upstream error."},
        503: {"model": ErrorResponse, "description": "LLM API key is not configured."},
        504: {"model": ErrorResponse, "description": "LLM request timed out."},
    },
)
async def investigate(
    payload: InvestigateRequest,
    agent: InvestigationAgent = Depends(get_investigation_agent),
) -> InvestigateResponse:
    """Run a bounded multi-step tool-assisted investigation with conversation memory."""
    return await agent.investigate(
        question=payload.question,
        conversation_id=payload.conversation_id,
        max_steps=payload.max_steps,
        allowed_tools=payload.allowed_tools,
    )


@router.post(
    "/api/v1/investigate/stream",
    tags=["agent"],
)
async def investigate_stream(
    payload: InvestigateRequest,
    agent: InvestigationAgent = Depends(get_investigation_agent),
    trace_store: TraceStore = Depends(get_trace_store),
) -> StreamingResponse:
    """Stream live step_start, tool_result, and final SSE events for an investigation."""
    active_trace = defer_current_trace()
    stream_started = time.perf_counter()

    async def event_stream() -> AsyncIterator[str]:
        trace_token = bind_trace(active_trace)
        had_error = False
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def _emit(event: dict[str, Any]) -> None:
            await queue.put(event)

        async def _run() -> None:
            nonlocal had_error
            try:
                result = await agent.investigate(
                    question=payload.question,
                    conversation_id=payload.conversation_id,
                    max_steps=payload.max_steps,
                    allowed_tools=payload.allowed_tools,
                    on_event=_emit,
                )
                await queue.put({"type": "final", "response": result.model_dump()})
            except LLMError as exc:
                had_error = True
                record_error_code(exc.error_code)
                await queue.put(
                    {
                        "type": "error",
                        "error": exc.error_code,
                        "detail": sanitize_detail(exc.detail),
                    }
                )
            except Exception as exc:
                had_error = True
                record_error_code(type(exc).__name__)
                await queue.put(
                    {
                        "type": "error",
                        "error": type(exc).__name__,
                        "detail": sanitize_detail(str(exc)),
                    }
                )
            finally:
                await queue.put(None)

        task = asyncio.create_task(_run())
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        finally:
            if not task.done():
                task.cancel()
            duration_ms = (time.perf_counter() - stream_started) * 1000.0
            end_trace(trace_token)
            if active_trace is not None:
                status_label = "error" if had_error else "ok"
                trace_store.add(
                    active_trace.to_model(duration_ms=duration_ms, status=status_label)
                )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get(
    "/api/v1/conversations/{conversation_id}",
    response_model=ConversationHistoryResponse,
    tags=["agent"],
    responses={
        404: {"model": ErrorResponse, "description": "Conversation ID not found."},
    },
)
async def get_conversation(
    conversation_id: str,
    store: ConversationStore = Depends(get_conversation_store),
) -> ConversationHistoryResponse:
    """Return the persisted user/assistant turns for an investigation conversation."""
    session = store.get(conversation_id)
    if session is None:
        raise HTTPException(
            status_code=404,
            detail=f"Conversation '{conversation_id}' not found.",
        )

    return ConversationHistoryResponse(
        conversation_id=session.conversation_id,
        messages=[
            ConversationTurnResponse(
                role=turn.role,
                content=turn.content,
                timestamp=turn.timestamp,
            )
            for turn in session.messages
        ],
        created_at=session.created_at,
        updated_at=session.updated_at,
    )


@router.get(
    "/api/v1/traces",
    response_model=TraceSummaryResponse,
    tags=["observability"],
)
async def list_traces(
    limit: int = Query(default=50, ge=1, le=200),
    trace_store: TraceStore = Depends(get_trace_store),
) -> TraceSummaryResponse:
    """Return recent execution traces and aggregate reliability counters."""
    return trace_store.summary(limit=limit)


@router.get(
    "/api/v1/traces/{trace_id}",
    response_model=RequestTrace,
    tags=["observability"],
    responses={
        404: {"model": ErrorResponse, "description": "Trace ID not found."},
    },
)
async def get_trace(
    trace_id: str,
    trace_store: TraceStore = Depends(get_trace_store),
) -> RequestTrace:
    """Return the full ordered span breakdown for a specific trace_id."""
    trace = trace_store.get(trace_id)
    if trace is None:
        raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found.")
    return trace


@router.post(
    "/api/v1/evals/run",
    response_model=EvalReport,
    tags=["evaluations"],
    responses={
        502: {"model": ErrorResponse, "description": "Malformed LLM response or upstream error."},
        503: {"model": ErrorResponse, "description": "LLM API key is not configured (live mode)."},
        504: {"model": ErrorResponse, "description": "LLM request timed out."},
    },
)
async def run_evaluations(
    payload: EvalRunRequest,
    settings: Settings = Depends(get_settings),
) -> EvalReport:
    """Run DevPilot's golden evaluation dataset in offline or live mode."""
    runner = EvaluationRunner(settings=settings)
    return await runner.run(mode=payload.mode)


def _workspace_list_response(manager: WorkspaceManager) -> WorkspaceListResponse:
    return WorkspaceListResponse(
        base_dir=str(manager.base_dir),
        active_workspace=str(manager.active_workspace),
        workspaces=[
            WorkspaceItem(
                name=item.name,
                path=item.path,
                is_git_repo=item.is_git_repo,
                active=item.active,
                custom=item.custom,
            )
            for item in manager.list_workspaces()
        ],
    )


@router.get(
    "/api/v1/workspaces",
    response_model=WorkspaceListResponse,
    tags=["workspaces"],
)
async def list_workspaces(
    workspace_manager: WorkspaceManager = Depends(get_workspace_manager),
) -> WorkspaceListResponse:
    """List selectable sibling and user-opened workspaces."""
    return _workspace_list_response(workspace_manager)


@router.post(
    "/api/v1/workspaces/select",
    response_model=WorkspaceListResponse,
    tags=["workspaces"],
    responses={
        400: {"model": ErrorResponse, "description": "Workspace directory does not exist."},
        403: {"model": ErrorResponse, "description": "Workspace escapes allowed base directory."},
    },
)
async def select_workspace(
    payload: WorkspaceSelectRequest,
    workspace_manager: WorkspaceManager = Depends(get_workspace_manager),
) -> WorkspaceListResponse:
    """Switch the active workspace root dynamically after strict boundary validation."""
    workspace_manager.select_workspace(payload.workspace)
    return _workspace_list_response(workspace_manager)


@router.post(
    "/api/v1/workspaces/open",
    response_model=WorkspaceListResponse,
    tags=["workspaces"],
    responses={
        400: {"model": ErrorResponse, "description": "Folder does not exist or path is relative."},
        403: {"model": ErrorResponse, "description": "System or network directory is not allowed."},
    },
)
async def open_workspace(
    payload: WorkspaceOpenRequest,
    workspace_manager: WorkspaceManager = Depends(get_workspace_manager),
) -> WorkspaceListResponse:
    """Open and remember any local project folder (blocking OS system roots)."""
    workspace_manager.open_workspace(payload.path)
    return _workspace_list_response(workspace_manager)


@router.post(
    "/api/v1/workspaces/browse",
    response_model=WorkspaceBrowseResponse,
    tags=["workspaces"],
)
async def browse_workspace(
    workspace_manager: WorkspaceManager = Depends(get_workspace_manager),
) -> WorkspaceBrowseResponse:
    """Launch the local OS folder picker dialog and open the chosen project folder."""
    try:
        chosen = await asyncio.to_thread(
            pick_folder_native,
            str(workspace_manager.active_workspace.parent),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=501,
            detail=f"Native folder picker is unavailable on this host ({type(exc).__name__}). Paste the folder path instead.",
        ) from exc

    if not chosen:
        return WorkspaceBrowseResponse(cancelled=True, workspace_list=None)

    workspace_manager.open_workspace(chosen)
    return WorkspaceBrowseResponse(
        cancelled=False,
        workspace_list=_workspace_list_response(workspace_manager),
    )


@router.get(
    "/api/v1/workspaces/report",
    response_model=WorkspaceReportResponse,
    tags=["workspaces"],
)
async def workspace_report(
    settings: Settings = Depends(get_settings),
    workspace_manager: WorkspaceManager = Depends(get_workspace_manager),
) -> WorkspaceReportResponse:
    """Auto-scan the active workspace deterministically (zero LLM or shell calls)."""
    return inspect_workspace(workspace_manager.active_workspace, settings)


@router.get(
    "/api/v1/workspaces/files",
    response_model=ListFilesResult,
    tags=["workspaces"],
)
async def workspace_files(
    pattern: str = Query(default="*"),
    settings: Settings = Depends(get_settings),
    workspace_manager: WorkspaceManager = Depends(get_workspace_manager),
) -> ListFilesResult:
    """List non-ignored, non-sensitive files in the active workspace matching pattern."""
    toolbox = WorkspaceToolbox(
        workspace_manager.active_workspace,
        max_file_bytes=settings.mcp_max_file_bytes,
        max_search_results=settings.mcp_max_search_results,
    )
    return toolbox.list_files(pattern=pattern)


@router.get(
    "/api/v1/workspaces/file",
    response_model=ReadFileResult,
    tags=["workspaces"],
    responses={
        400: {"model": ErrorResponse, "description": "Invalid file path, line range, or binary file."},
        403: {"model": ErrorResponse, "description": "Path escapes workspace or targets a secret file."},
    },
)
async def workspace_file(
    path: str = Query(..., min_length=1),
    start_line: int = Query(default=1, ge=1),
    end_line: int = Query(default=200, ge=1),
    settings: Settings = Depends(get_settings),
    workspace_manager: WorkspaceManager = Depends(get_workspace_manager),
) -> ReadFileResult:
    """Read a bounded UTF-8 line range from an allowed file in the active workspace."""
    toolbox = WorkspaceToolbox(
        workspace_manager.active_workspace,
        max_file_bytes=settings.mcp_max_file_bytes,
        max_search_results=settings.mcp_max_search_results,
    )
    try:
        return toolbox.read_file(path=path, start_line=start_line, end_line=end_line)
    except ToolSecurityError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _runtime_settings_response(settings: Settings) -> RuntimeSettingsResponse:
    return RuntimeSettingsResponse(
        llm_provider=settings.llm_provider,
        llm_model=settings.llm_model,
        llm_base_url=settings.llm_base_url,
        has_api_key=settings.has_api_key,
        api_key_masked=mask_api_key(settings.llm_api_key),
        agent_max_steps=settings.agent_max_steps,
    )


@router.get(
    "/api/v1/settings",
    response_model=RuntimeSettingsResponse,
    tags=["system"],
)
async def read_runtime_settings(
    settings: Settings = Depends(get_settings),
) -> RuntimeSettingsResponse:
    """Return active runtime provider settings with API key strictly masked."""
    return _runtime_settings_response(settings)


@router.put(
    "/api/v1/settings",
    response_model=RuntimeSettingsResponse,
    tags=["system"],
)
async def update_runtime_settings(
    payload: RuntimeSettingsUpdateRequest,
    settings: Settings = Depends(get_settings),
    store: RuntimeSettingsStore = Depends(get_runtime_settings_store),
) -> RuntimeSettingsResponse:
    """Update in-memory LLM provider/model/key overrides without restarting the server."""
    store.update(
        llm_provider=payload.llm_provider,
        llm_model=payload.llm_model,
        llm_base_url=payload.llm_base_url,
        llm_base_url_provided="llm_base_url" in payload.model_fields_set,
        llm_api_key=payload.llm_api_key,
        clear_api_key=payload.clear_api_key,
        agent_max_steps=payload.agent_max_steps,
        current_base_url=settings.resolved_base_url,
        allow_private_urls=settings.allow_private_llm_urls,
    )
    updated = store.apply_to(settings)
    if payload.persist_to_env:
        persist_settings_to_env(updated)
    return _runtime_settings_response(updated)
