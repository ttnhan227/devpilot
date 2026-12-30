"""FastAPI route definitions for DevPilot (Day 1 + Day 2 RAG + Day 4 Agents)."""

from fastapi import APIRouter, Depends, HTTPException, Query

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
    HealthResponse,
    IngestRequest,
    IngestResponse,
    InvestigateRequest,
    InvestigateResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
)
from app.core.config import Settings, get_settings
from app.core.tracing import RequestTrace, TraceStore, TraceSummaryResponse, get_trace_store
from app.retrieval import RAGService, get_rag_service
from app.services import LLMClient, get_llm_client

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Report service health and active LLM provider configuration."""
    return HealthResponse(
        status="ok",
        provider=settings.llm_provider,
        model=settings.llm_model,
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
) -> AskResponse:
    """Ask a developer question, optionally grounded with retrieved RAG citations."""
    if not payload.use_rag:
        return await client.ask(payload)

    grounded_context, citations = await rag_service.build_grounded_context(
        question=payload.question,
        existing_context=payload.project_context,
        top_k=payload.top_k,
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
        502: {"model": ErrorResponse, "description": "Malformed embedding or upstream error."},
        503: {"model": ErrorResponse, "description": "LLM API key is not configured."},
        504: {"model": ErrorResponse, "description": "Embedding request timed out."},
    },
)
async def ingest(
    payload: IngestRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> IngestResponse:
    """Chunk, embed, and upsert UTF-8 files from a local directory into the vector store."""
    try:
        return await rag_service.ingest_directory(
            directory=payload.directory,
            extensions=payload.extensions,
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
) -> SearchResponse:
    """Embed a query and return top-K semantically similar chunks."""
    chunks = await rag_service.search(query=payload.query, top_k=payload.top_k)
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
