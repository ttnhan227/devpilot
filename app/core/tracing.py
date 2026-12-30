"""Lightweight request correlation, secret-safe span recording, and in-memory TraceStore."""

from collections import deque
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
import re
from typing import Literal
import uuid

from fastapi import Depends
from pydantic import BaseModel, Field

from app.core.config import Settings, get_settings

SpanKind = Literal["llm", "tool", "rag"]

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(x-goog-api-key['\"]?\s*[:=]\s*['\"]?)[^'\"\s,;]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(api[_-]?key['\"]?\s*[:=]\s*['\"]?)[^'\"\s,;]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"), "[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"), "[REDACTED]"),
)


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def sanitize_detail(text: str, *, max_len: int = 240) -> str:
    """Redact common secret patterns and bound span/error detail length."""
    cleaned = text.replace("\n", " ").strip()
    for pattern, replacement in _SECRET_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max(0, max_len - 3)] + "..."


class TraceSpan(BaseModel):
    """Single timed LLM, tool, or RAG operation inside a request trace."""

    name: str
    kind: SpanKind
    duration_ms: float
    ok: bool
    detail: str = ""


class RequestTrace(BaseModel):
    """Complete execution trace recorded for a single HTTP request."""

    trace_id: str
    endpoint: str
    started_at: str
    duration_ms: float
    status: Literal["ok", "error"]
    provider: str | None = None
    model: str | None = None
    steps_used: int = 0
    tool_calls_total: int = 0
    tool_calls_failed: int = 0
    error_code: str | None = None
    spans: list[TraceSpan] = Field(default_factory=list)


class TraceSummaryResponse(BaseModel):
    """Aggregate counters plus recent traces returned by GET /api/v1/traces."""

    total_requests: int
    error_count: int
    avg_duration_ms: float
    tool_call_counts: dict[str, int]
    tool_error_counts: dict[str, int]
    traces: list[RequestTrace]


@dataclass
class _ActiveTrace:
    trace_id: str
    endpoint: str
    started_at: str
    provider: str | None = None
    model: str | None = None
    steps_used: int = 0
    tool_calls_total: int = 0
    tool_calls_failed: int = 0
    error_code: str | None = None
    spans: list[TraceSpan] = field(default_factory=list)
    deferred: bool = False

    def to_model(self, *, duration_ms: float, status: Literal["ok", "error"]) -> RequestTrace:
        return RequestTrace(
            trace_id=self.trace_id,
            endpoint=self.endpoint,
            started_at=self.started_at,
            duration_ms=round(duration_ms, 2),
            status=status,
            provider=self.provider,
            model=self.model,
            steps_used=self.steps_used,
            tool_calls_total=self.tool_calls_total,
            tool_calls_failed=self.tool_calls_failed,
            error_code=self.error_code,
            spans=list(self.spans),
        )


_current_trace: ContextVar[_ActiveTrace | None] = ContextVar("devpilot_active_trace", default=None)


def start_trace(endpoint: str) -> tuple[_ActiveTrace, Token[_ActiveTrace | None]]:
    """Create and bind a new ActiveTrace for the current async request context."""
    active = _ActiveTrace(
        trace_id=uuid.uuid4().hex,
        endpoint=endpoint,
        started_at=_utc_now_iso(),
    )
    token = _current_trace.set(active)
    return active, token


def end_trace(token: Token[_ActiveTrace | None]) -> None:
    """Restore the previous trace context variable token."""
    _current_trace.reset(token)


def defer_current_trace() -> _ActiveTrace | None:
    """Mark the active trace as deferred so a streaming generator finalizes it."""
    active = _current_trace.get()
    if active is not None:
        active.deferred = True
    return active


def bind_trace(active: _ActiveTrace | None) -> Token[_ActiveTrace | None]:
    """Bind an existing trace instance to the current async context."""
    return _current_trace.set(active)


def get_current_trace() -> _ActiveTrace | None:
    """Return the active request trace, or None outside a traced request."""
    return _current_trace.get()


def current_llm_span_count() -> int:
    """Return how many llm spans have been recorded so far in the active trace."""
    active = _current_trace.get()
    if active is None:
        return 0
    return sum(1 for span in active.spans if span.kind == "llm")


def record_span(
    *,
    name: str,
    kind: SpanKind,
    duration_ms: float,
    ok: bool,
    detail: str = "",
) -> None:
    """Append a sanitized TraceSpan to the active request trace if present."""
    active = _current_trace.get()
    if active is None:
        return
    active.spans.append(
        TraceSpan(
            name=name,
            kind=kind,
            duration_ms=round(duration_ms, 2),
            ok=ok,
            detail=sanitize_detail(detail),
        )
    )


def record_model_metadata(provider: str, model: str) -> None:
    """Attach active provider/model metadata to the current request trace."""
    active = _current_trace.get()
    if active is None:
        return
    active.provider = provider
    active.model = model


def record_steps_used(steps: int) -> None:
    """Record how many agent steps were executed for the current request trace."""
    active = _current_trace.get()
    if active is None:
        return
    active.steps_used = steps


def record_tool_outcome(*, ok: bool) -> None:
    """Increment tool call and failure counters on the current request trace."""
    active = _current_trace.get()
    if active is None:
        return
    active.tool_calls_total += 1
    if not ok:
        active.tool_calls_failed += 1


def record_error_code(error_code: str) -> None:
    """Attach a structured error_code to the current request trace."""
    active = _current_trace.get()
    if active is None:
        return
    active.error_code = sanitize_detail(error_code, max_len=80)


class TraceStore:
    """Bounded in-memory ring buffer storing recent RequestTrace entries."""

    def __init__(self, max_entries: int = 200) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be > 0")
        self.max_entries = max_entries
        self._entries: deque[RequestTrace] = deque(maxlen=max_entries)

    def add(self, trace: RequestTrace) -> None:
        """Append a completed RequestTrace, evicting the oldest when full."""
        self._entries.append(trace)

    def get(self, trace_id: str) -> RequestTrace | None:
        """Find a recorded trace by its trace_id."""
        for trace in reversed(self._entries):
            if trace.trace_id == trace_id:
                return trace
        return None

    def summary(self, *, limit: int = 50) -> TraceSummaryResponse:
        """Return aggregate counters and the most recent traces (newest first)."""
        entries = list(self._entries)
        total = len(entries)
        error_count = sum(1 for item in entries if item.status == "error")
        avg_duration = round(sum(item.duration_ms for item in entries) / total, 2) if total else 0.0

        tool_call_counts: dict[str, int] = {}
        tool_error_counts: dict[str, int] = {}
        for item in entries:
            for span in item.spans:
                if span.kind == "tool":
                    tool_call_counts[span.name] = tool_call_counts.get(span.name, 0) + 1
                    if not span.ok:
                        tool_error_counts[span.name] = tool_error_counts.get(span.name, 0) + 1

        recent = list(reversed(entries))[: max(0, limit)]
        return TraceSummaryResponse(
            total_requests=total,
            error_count=error_count,
            avg_duration_ms=avg_duration,
            tool_call_counts=dict(sorted(tool_call_counts.items())),
            tool_error_counts=dict(sorted(tool_error_counts.items())),
            traces=recent,
        )

    def clear(self) -> None:
        """Remove all stored traces."""
        self._entries.clear()


@lru_cache
def _cached_trace_store(max_entries: int) -> TraceStore:
    """Keep TraceStore alive across requests within one server process."""
    return TraceStore(max_entries=max_entries)


def get_trace_store(settings: Settings = Depends(get_settings)) -> TraceStore:
    """FastAPI dependency returning the process-scoped TraceStore."""
    return _cached_trace_store(settings.trace_max_entries)
