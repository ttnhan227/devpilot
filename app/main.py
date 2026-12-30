"""FastAPI application entry point for DevPilot with X-Trace-Id middleware and Web UI mount."""

from collections.abc import Awaitable, Callable
from pathlib import Path
import re
import time

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.api.routes import router
from app.api.schemas import ErrorResponse
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.core.runtime_settings import InvalidBaseUrlError
from app.core.tracing import (
    TraceStore,
    end_trace,
    get_trace_store,
    record_error_code,
    start_trace,
)
from app.core.workspaces import WorkspaceNotAllowedError, WorkspaceNotFoundError
from app.services.llm_client import LLMError

WEB_DIR = Path(__file__).resolve().parent / "web"
_LOCAL_ORIGIN_PATTERN = re.compile(r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$", re.IGNORECASE)
_MUTATING_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _is_allowed_origin(origin: str, extra_allowed: frozenset[str]) -> bool:
    normalized = origin.strip().rstrip("/")
    if _LOCAL_ORIGIN_PATTERN.match(normalized):
        return True
    return normalized in extra_allowed


def _resolve_trace_store(application: FastAPI) -> TraceStore:
    """Resolve the active TraceStore, respecting FastAPI dependency_overrides in tests."""
    override = application.dependency_overrides.get(get_trace_store)
    if override is not None:
        return override()
    return get_trace_store(get_settings())


def _should_record_trace(path: str) -> bool:
    """Skip trace storage for trace-viewer and static workbench asset requests."""
    if path in {"/", "/favicon.ico"}:
        return False
    return not (path.startswith("/static/") or path.startswith("/api/v1/traces"))


def create_app() -> FastAPI:
    """Create and configure the DevPilot FastAPI application."""
    settings = get_settings()
    configure_logging(settings.log_level)

    application = FastAPI(
        title="DevPilot API",
        version=settings.app_version,
        description="DevPilot — Structured LLM, RAG, MCP & Bounded Agent API",
    )

    application.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=settings.parsed_allowed_hosts,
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
            origin = request.headers.get("origin")
            if (
                origin
                and request.method in _MUTATING_METHODS
                and request.url.path.startswith("/api/v1/")
                and not _is_allowed_origin(origin, settings.parsed_allowed_origins)
            ):
                record_error_code("origin_not_allowed")
                body = ErrorResponse(
                    error="origin_not_allowed",
                    detail=f"Origin '{origin}' is not allowed for mutating API requests.",
                )
                response = JSONResponse(status_code=403, content=body.model_dump())
                status_code = response.status_code
                response.headers["X-Trace-Id"] = active.trace_id
                return response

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
            if not active.deferred and _should_record_trace(request.url.path):
                status_label = "error" if status_code >= 400 else "ok"
                trace_store = _resolve_trace_store(application)
                trace_store.add(active.to_model(duration_ms=duration_ms, status=status_label))

    @application.exception_handler(LLMError)
    async def handle_llm_error(_request: Request, exc: LLMError) -> JSONResponse:
        record_error_code(exc.error_code)
        body = ErrorResponse(error=exc.error_code, detail=exc.detail)
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @application.exception_handler(WorkspaceNotAllowedError)
    async def handle_workspace_not_allowed(
        _request: Request,
        exc: WorkspaceNotAllowedError,
    ) -> JSONResponse:
        record_error_code("workspace_not_allowed")
        body = ErrorResponse(error="workspace_not_allowed", detail=str(exc))
        return JSONResponse(status_code=403, content=body.model_dump())

    @application.exception_handler(WorkspaceNotFoundError)
    async def handle_workspace_not_found(
        _request: Request,
        exc: WorkspaceNotFoundError,
    ) -> JSONResponse:
        record_error_code("workspace_not_found")
        body = ErrorResponse(error="workspace_not_found", detail=str(exc))
        return JSONResponse(status_code=400, content=body.model_dump())

    @application.exception_handler(InvalidBaseUrlError)
    async def handle_invalid_base_url(
        _request: Request,
        exc: InvalidBaseUrlError,
    ) -> JSONResponse:
        record_error_code("invalid_base_url")
        body = ErrorResponse(error="invalid_base_url", detail=str(exc))
        return JSONResponse(status_code=400, content=body.model_dump())

    application.include_router(router)

    if WEB_DIR.is_dir():
        application.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

        @application.get("/", include_in_schema=False)
        async def workbench_index() -> FileResponse:
            return FileResponse(
                WEB_DIR / "index.html",
                media_type="text/html; charset=utf-8",
                headers={"X-Content-Type-Options": "nosniff"},
            )

    return application


app = create_app()
