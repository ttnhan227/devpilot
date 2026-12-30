"""FastAPI application entry point for DevPilot with X-Trace-Id correlation middleware."""

import time
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.api.schemas import ErrorResponse
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.core.tracing import (
    TraceStore,
    end_trace,
    get_trace_store,
    record_error_code,
    start_trace,
)
from app.services.llm_client import LLMError


def _resolve_trace_store(application: FastAPI) -> TraceStore:
    """Resolve the active TraceStore, respecting FastAPI dependency_overrides in tests."""
    override = application.dependency_overrides.get(get_trace_store)
    if override is not None:
        return override()
    return get_trace_store(get_settings())


def create_app() -> FastAPI:
    """Create and configure the DevPilot FastAPI application."""
    settings = get_settings()
    configure_logging(settings.log_level)

    application = FastAPI(
        title="DevPilot API",
        version=settings.app_version,
        description="DevPilot — Structured LLM, RAG, MCP & Bounded Agent API",
    )

    @application.middleware("http")
    async def trace_requests(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        active, token = start_trace(request.url.path)
        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Trace-Id"] = active.trace_id
            return response
        except Exception as exc:
            record_error_code(type(exc).__name__)
            raise
        finally:
            duration_ms = (time.perf_counter() - started) * 1000.0
            end_trace(token)
            if not request.url.path.startswith("/api/v1/traces"):
                status_label = "error" if status_code >= 400 else "ok"
                trace_store = _resolve_trace_store(application)
                trace_store.add(active.to_model(duration_ms=duration_ms, status=status_label))

    @application.exception_handler(LLMError)
    async def handle_llm_error(_request: Request, exc: LLMError) -> JSONResponse:
        record_error_code(exc.error_code)
        body = ErrorResponse(error=exc.error_code, detail=exc.detail)
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    application.include_router(router)
    return application


app = create_app()
