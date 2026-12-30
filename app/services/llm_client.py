"""Provider-independent LLMClient interface, tool-calling models, retries, and helpers."""

import asyncio
from collections.abc import Sequence
import time
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.api.schemas import AskRequest, AskResponse, StructuredAnswerPayload
from app.core.config import Settings
from app.core.tracing import SpanKind, record_span, sanitize_detail

SYSTEM_PROMPT = (
    "You are DevPilot, a concise and practical software engineering assistant. "
    "Respond ONLY with a valid JSON object matching the required schema. "
    "Provide a clear answer, a calibrated confidence level ('high', 'medium', or 'low'), "
    "concise user-facing key_points summarizing the explanation (never hidden chain-of-thought), "
    "and actionable suggested_next_actions."
)

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_MAX_ERROR_SNIPPET_LENGTH = 240


class LLMError(Exception):
    """Base exception for structured LLM failures mapped to HTTP responses."""

    def __init__(self, status_code: int, error_code: str, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.error_code = error_code
        self.detail = detail


class LLMConfigurationError(LLMError):
    """Raised when required LLM configuration (such as LLM_API_KEY) is missing."""

    def __init__(self, detail: str) -> None:
        super().__init__(status_code=503, error_code="llm_not_configured", detail=detail)


class LLMResponseFormatError(LLMError):
    """Raised when the provider returns malformed JSON or data violating our schema."""

    def __init__(self, detail: str) -> None:
        super().__init__(status_code=502, error_code="llm_malformed_response", detail=detail)


class LLMUpstreamError(LLMError):
    """Raised when the upstream provider returns an error status or network failure."""

    def __init__(self, detail: str) -> None:
        super().__init__(status_code=502, error_code="llm_upstream_error", detail=detail)


class LLMTimeoutError(LLMError):
    """Raised when an upstream LLM request exceeds the configured timeout."""

    def __init__(self, detail: str) -> None:
        super().__init__(status_code=504, error_code="llm_timeout", detail=detail)


class ToolDefinition(BaseModel):
    """Provider-independent JSON Schema declaration for a callable tool."""

    name: str
    description: str
    parameters: dict[str, Any]


class ToolCall(BaseModel):
    """Canonical representation of a single tool invocation requested by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    thought_signature: str | None = None


class AgentMessage(BaseModel):
    """Canonical conversation message shared across Gemini and OpenAI-compatible adapters."""

    role: Literal["user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None


class AgentTurnResult(BaseModel):
    """Result of one provider-independent tool-calling LLM turn."""

    tool_calls: list[ToolCall] = Field(default_factory=list)
    final_text: str | None = None
    provider: str
    model: str


class LLMClient(Protocol):
    """Provider-independent interface for structured Q&A and tool-calling turns."""

    async def ask(self, request: AskRequest) -> AskResponse:
        """Send a developer question and return a strictly validated AskResponse."""
        ...

    async def run_tool_turn(
        self,
        messages: Sequence[AgentMessage],
        tools: Sequence[ToolDefinition],
        system_prompt: str,
    ) -> AgentTurnResult:
        """Execute a single tool-calling turn returning either tool_calls or final_text."""
        ...


def require_api_key(settings: Settings) -> str:
    """Return the configured non-blank API key or raise LLMConfigurationError (503)."""
    if not settings.has_api_key:
        raise LLMConfigurationError(
            "LLM_API_KEY is not configured. Add it to .env and restart the server."
        )
    return (settings.llm_api_key or "").strip()


def build_user_prompt(request: AskRequest) -> str:
    """Combine the user question and optional project context into one prompt."""
    if request.project_context and request.project_context.strip():
        return (
            f"Project context:\n{request.project_context.strip()}\n\n"
            f"Question:\n{request.question}"
        )
    return f"Question:\n{request.question}"


async def post_json(
    url: str,
    *,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout_seconds: float,
    provider: str,
    transport: httpx.AsyncBaseTransport | None = None,
    max_retries: int = 2,
    retry_base_delay_seconds: float = 0.2,
    span_kind: SpanKind = "llm",
    span_name: str | None = None,
) -> dict[str, Any]:
    """Execute an async POST with bounded exponential backoff on transient failures only."""
    timeout = httpx.Timeout(timeout_seconds)
    effective_span_name = span_name or f"{span_kind}:{provider}"
    started = time.perf_counter()
    last_error: LLMError | None = None
    attempts_used = 0

    async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
        for attempt in range(max(0, max_retries) + 1):
            attempts_used = attempt + 1
            should_retry = False

            try:
                response = await client.post(url, headers=headers, json=body)
            except httpx.TimeoutException as exc:
                last_error = LLMTimeoutError(
                    f"LLM provider '{provider}' timed out after {timeout_seconds}s."
                )
                should_retry = attempt < max_retries
                if not should_retry:
                    duration_ms = (time.perf_counter() - started) * 1000.0
                    record_span(
                        name=effective_span_name,
                        kind=span_kind,
                        duration_ms=duration_ms,
                        ok=False,
                        detail=f"timeout attempts={attempts_used}",
                    )
                    raise last_error from exc
            except httpx.RequestError as exc:
                last_error = LLMUpstreamError(
                    f"Failed to reach LLM provider '{provider}': {sanitize_detail(str(exc))}"
                )
                should_retry = isinstance(exc, httpx.TransportError) and attempt < max_retries
                if not should_retry:
                    duration_ms = (time.perf_counter() - started) * 1000.0
                    record_span(
                        name=effective_span_name,
                        kind=span_kind,
                        duration_ms=duration_ms,
                        ok=False,
                        detail=f"request_error attempts={attempts_used}",
                    )
                    raise last_error from exc
            else:
                if response.status_code >= 400:
                    snippet = sanitize_detail(response.text, max_len=_MAX_ERROR_SNIPPET_LENGTH)
                    last_error = LLMUpstreamError(
                        f"LLM provider '{provider}' returned HTTP "
                        f"{response.status_code}: {snippet or 'no error body'}"
                    )
                    if response.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                        should_retry = True
                    else:
                        duration_ms = (time.perf_counter() - started) * 1000.0
                        record_span(
                            name=effective_span_name,
                            kind=span_kind,
                            duration_ms=duration_ms,
                            ok=False,
                            detail=f"http={response.status_code} attempts={attempts_used}",
                        )
                        raise last_error
                else:
                    try:
                        data = response.json()
                    except ValueError as exc:
                        duration_ms = (time.perf_counter() - started) * 1000.0
                        record_span(
                            name=effective_span_name,
                            kind=span_kind,
                            duration_ms=duration_ms,
                            ok=False,
                            detail=f"invalid_json_envelope attempts={attempts_used}",
                        )
                        raise LLMResponseFormatError(
                            f"LLM provider '{provider}' returned invalid JSON envelope."
                        ) from exc

                    if not isinstance(data, dict):
                        duration_ms = (time.perf_counter() - started) * 1000.0
                        record_span(
                            name=effective_span_name,
                            kind=span_kind,
                            duration_ms=duration_ms,
                            ok=False,
                            detail=f"non_object_envelope attempts={attempts_used}",
                        )
                        raise LLMResponseFormatError(
                            f"LLM provider '{provider}' returned a non-object JSON envelope."
                        )

                    duration_ms = (time.perf_counter() - started) * 1000.0
                    record_span(
                        name=effective_span_name,
                        kind=span_kind,
                        duration_ms=duration_ms,
                        ok=True,
                        detail=f"http={response.status_code} attempts={attempts_used}",
                    )
                    return data

            if should_retry:
                delay = retry_base_delay_seconds * (2**attempt)
                if delay > 0:
                    await asyncio.sleep(delay)

    assert last_error is not None
    raise last_error


def parse_structured_answer(
    raw_text: str,
    *,
    provider: str,
    model: str,
) -> AskResponse:
    """Strictly validate raw model JSON against StructuredAnswerPayload and attach metadata."""
    try:
        structured = StructuredAnswerPayload.model_validate_json(raw_text)
    except ValidationError as exc:
        raise LLMResponseFormatError(
            f"LLM returned malformed or schema-invalid JSON: {exc}"
        ) from exc

    return AskResponse(
        **structured.model_dump(),
        provider=provider,
        model=model,
    )
