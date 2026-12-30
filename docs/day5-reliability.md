# DevPilot — Day 5 Engineering Reliability & Tracing Note

## Reliability Controls Added on Day 5

### 1. Permission Narrowing (`app/agents/permissions.py`)
`ToolPermissionPolicy` defines two least-privilege controls:
- `allowed_tools` (`AGENT_ALLOWED_TOOLS`): optional server-level allowlist.
- `max_tool_calls_per_run` (`AGENT_MAX_TOOL_CALLS_PER_RUN`, default `12`): caps total executed tool calls per investigation so a model emitting many parallel tool calls cannot overload the host.

When a caller passes `allowed_tools` on `POST /api/v1/investigate`, `policy.narrow(requested)` computes the **set intersection** with the server allowlist:
- A request can **narrow** permissions (e.g., server allows all tools, caller allows only `["project_overview"]`).
- A request can **never widen** permissions (e.g., if server denies `read_file`, requesting `["read_file"]` still fails with `ToolPermissionError`, recorded as `ok=false` in both `tool_trace` and `TraceSpan`).

### 2. Retryable vs. Non-Retryable Upstream Errors (`app/services/llm_client.py`)
`post_json()` performs bounded exponential backoff (`LLM_MAX_RETRIES`, default `2`, delay `LLM_RETRY_BASE_DELAY_SECONDS * 2**attempt`):
- **Retried (transient):** HTTP `429`, `500`, `502`, `503`, `504`, `httpx.TimeoutException`, and `httpx.TransportError`.
- **Never retried (deterministic client/auth errors):** HTTP `400`, `401`, `403`, `404`, `422`. These fail immediately on attempt 1 so bad credentials or invalid requests don't waste latency or quota.

### 3. Per-Tool Timeout Guard (`app/agents/tool_registry.py`)
Each tool dispatch runs inside `asyncio.wait_for(..., timeout=AGENT_TOOL_TIMEOUT_SECONDS)` (default `10.0s`, with sync filesystem work dispatched via `asyncio.to_thread`). Timeouts become structured `ToolTimeoutError` observations (`ok=false`) so the agent can recover cleanly.

### 4. `X-Trace-Id` Correlation & Secret-Safe Spans (`app/core/tracing.py`)
- FastAPI middleware in `app/main.py` generates a `trace_id` per request using Python `contextvars` and attaches it in the `X-Trace-Id` response header.
- Each request stores ordered `TraceSpan` entries (`kind`: `"llm"`, `"tool"`, or `"rag"`, `duration_ms`, `ok`, and sanitized `detail`).
- `sanitize_detail()` redacts `Bearer` tokens, `x-goog-api-key`, and `api_key=...` patterns; tool spans only log compact metadata (`bytes=...` or error class/message), never secret file contents or `LLM_API_KEY`.
- `TraceStore` keeps the last `TRACE_MAX_ENTRIES` (`200`) traces in memory (excluding `/api/v1/traces*` reads so inspections don't pollute counters).

## Inspecting Failing Agent Runs
1. Grab the `X-Trace-Id` response header from any API call.
2. Query `GET /api/v1/traces/{trace_id}` to inspect ordered `llm`, `rag`, and `tool` spans, exact durations, `steps_used`, `tool_calls_failed`, and `error_code`.
3. Query `GET /api/v1/traces` for aggregate counters (`total_requests`, `error_count`, `avg_duration_ms`, `tool_call_counts`, `tool_error_counts`).
