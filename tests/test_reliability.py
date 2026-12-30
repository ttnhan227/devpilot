"""Day 5 pytest suite: retries, permission narrowing, call budgets, timeouts, and tracing."""

import asyncio
import json
from collections.abc import Generator, Sequence
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agents import (
    ConversationStore,
    InvestigationAgent,
    ToolPermissionPolicy,
    ToolRegistry,
    get_investigation_agent,
)
from app.api.schemas import AskRequest, AskResponse
from app.core.config import Settings
from app.core.tracing import TraceStore, get_trace_store
from app.main import app
from app.mcp.tools import WorkspaceToolbox
from app.services import (
    AgentMessage,
    AgentTurnResult,
    GeminiLLMClient,
    LLMUpstreamError,
    ToolCall,
    ToolDefinition,
)


def _make_settings(**overrides: object) -> Settings:
    """Create isolated Settings without reading any local .env file."""
    defaults: dict[str, object] = {
        "llm_provider": "gemini",
        "llm_api_key": "super-secret-api-key-12345",
        "llm_model": "gemini-2.5-flash",
        "llm_timeout_seconds": 5.0,
        "llm_max_retries": 2,
        "llm_retry_base_delay_seconds": 0.0,
        "agent_max_steps": 5,
        "agent_max_tool_calls_per_run": 12,
        "agent_tool_timeout_seconds": 5.0,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)  # type: ignore[arg-type]


def _build_workspace(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "notes.md").write_text("# Notes\nhello world\n", encoding="utf-8")
    (root / "app.py").write_text("VALUE = 42\n", encoding="utf-8")
    return root


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient and always clear dependency overrides."""
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


class _ScriptedLLMClient:
    def __init__(self, turns: list[AgentTurnResult]) -> None:
        self._turns = list(turns)
        self.received_tool_names: list[list[str]] = []

    async def ask(self, request: AskRequest) -> AskResponse:
        raise AssertionError("ask() not expected in InvestigationAgent tests")

    async def run_tool_turn(
        self,
        messages: Sequence[AgentMessage],
        tools: Sequence[ToolDefinition],
        system_prompt: str,
    ) -> AgentTurnResult:
        self.received_tool_names.append([tool.name for tool in tools])
        return self._turns.pop(0)


# ---------------------------------------------------------------------------
# 1. Transient retry & non-retryable failure tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retry_recovers_from_503_and_does_not_retry_401() -> None:
    """503 and ReadTimeout retry up to max_retries; 401 fails immediately on attempt 1."""
    attempts_503 = 0

    async def handler_503_then_200(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts_503
        attempts_503 += 1
        if attempts_503 == 1:
            return httpx.Response(status_code=503, text="temporarily unavailable")
        payload = {
            "answer": "Recovered on retry.",
            "confidence": "high",
            "key_points": ["Transient 503 succeeded on attempt 2."],
            "suggested_next_actions": [],
        }
        return httpx.Response(
            status_code=200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]},
        )

    settings = _make_settings(llm_max_retries=2, llm_retry_base_delay_seconds=0.0)
    gemini_retry = GeminiLLMClient(
        settings=settings,
        transport=httpx.MockTransport(handler_503_then_200),
    )
    res = await gemini_retry.ask(AskRequest(question="Test retry"))
    assert res.answer == "Recovered on retry."
    assert attempts_503 == 2

    attempts_401 = 0

    async def handler_401(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts_401
        attempts_401 += 1
        return httpx.Response(status_code=401, text="invalid api key")

    gemini_401 = GeminiLLMClient(settings=settings, transport=httpx.MockTransport(handler_401))
    with pytest.raises(LLMUpstreamError, match="HTTP 401"):
        await gemini_401.ask(AskRequest(question="Should not retry"))
    assert attempts_401 == 1

    attempts_timeout = 0

    async def handler_timeout_then_200(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_timeout
        attempts_timeout += 1
        if attempts_timeout == 1:
            raise httpx.ReadTimeout("timeout once", request=request)
        payload = {
            "answer": "Recovered after timeout.",
            "confidence": "high",
            "key_points": ["Retried timeout successfully."],
            "suggested_next_actions": [],
        }
        return httpx.Response(
            status_code=200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]},
        )

    gemini_timeout = GeminiLLMClient(
        settings=settings,
        transport=httpx.MockTransport(handler_timeout_then_200),
    )
    res_timeout = await gemini_timeout.ask(AskRequest(question="Test timeout retry"))
    assert res_timeout.answer == "Recovered after timeout."
    assert attempts_timeout == 2


# ---------------------------------------------------------------------------
# 2. Permission policy narrowing & server restriction enforcement
# ---------------------------------------------------------------------------


def test_permission_policy_denies_tool_and_cannot_widen_via_request(
    client: TestClient,
    tmp_path: Path,
) -> None:
    """Request allowed_tools can only narrow server policy, never widen it."""
    workspace = _build_workspace(tmp_path / "repo")
    settings = _make_settings()
    server_policy = ToolPermissionPolicy(
        allowed_tools=frozenset({"project_overview", "search_code"}),
        max_tool_calls_per_run=10,
    )
    registry = ToolRegistry(
        toolbox=WorkspaceToolbox(workspace),
        permission_policy=server_policy,
    )
    store = ConversationStore()

    scripted = _ScriptedLLMClient(
        [
            AgentTurnResult(
                tool_calls=[
                    ToolCall(id="p1", name="project_overview", arguments={}),
                    ToolCall(id="p2", name="read_file", arguments={"path": "notes.md"}),
                ],
                provider="gemini",
                model="gemini-2.5-flash",
            ),
            AgentTurnResult(
                final_text=json.dumps(
                    {
                        "answer": "read_file was denied; answered from project_overview.",
                        "confidence": "medium",
                        "key_points": ["Server policy blocked read_file even when requested."],
                        "suggested_next_actions": [],
                    }
                ),
                provider="gemini",
                model="gemini-2.5-flash",
            ),
        ]
    )

    app.dependency_overrides[get_investigation_agent] = lambda: InvestigationAgent(
        scripted, registry, store, settings
    )

    # Attempt to widen permissions by requesting read_file alongside project_overview
    response = client.post(
        "/api/v1/investigate",
        json={
            "question": "Check overview and read notes.md",
            "allowed_tools": ["project_overview", "read_file"],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["stopped_reason"] == "completed"
    # Model only saw the narrowed intersection: {"project_overview"}
    assert scripted.received_tool_names[0] == ["project_overview"]
    # Even if model hallucinates a call to read_file, execution is denied cleanly
    assert body["tool_trace"][0]["tool_name"] == "project_overview"
    assert body["tool_trace"][0]["ok"] is True
    assert body["tool_trace"][1]["tool_name"] == "read_file"
    assert body["tool_trace"][1]["ok"] is False
    assert "ToolPermissionError" in body["tool_trace"][1]["result_preview"]


# ---------------------------------------------------------------------------
# 3. Tool-call budget cap
# ---------------------------------------------------------------------------


def test_tool_call_budget_cap_halts_excessive_calls(
    client: TestClient,
    tmp_path: Path,
) -> None:
    """max_tool_calls_per_run halts excessive parallel calls with stopped_reason='tool_budget_reached'."""
    workspace = _build_workspace(tmp_path / "repo")
    settings = _make_settings()
    policy = ToolPermissionPolicy(allowed_tools=None, max_tool_calls_per_run=2)
    registry = ToolRegistry(
        toolbox=WorkspaceToolbox(workspace),
        permission_policy=policy,
    )
    store = ConversationStore()

    scripted = _ScriptedLLMClient(
        [
            AgentTurnResult(
                tool_calls=[
                    ToolCall(id=f"b{i}", name="search_code", arguments={"query": f"q{i}"})
                    for i in range(5)
                ],
                provider="gemini",
                model="gemini-2.5-flash",
            )
        ]
    )

    app.dependency_overrides[get_investigation_agent] = lambda: InvestigationAgent(
        scripted, registry, store, settings
    )

    response = client.post("/api/v1/investigate", json={"question": "Run too many calls"})
    assert response.status_code == 200
    body = response.json()
    assert body["stopped_reason"] == "tool_budget_reached"
    assert len(body["tool_trace"]) == 3
    assert [entry["ok"] for entry in body["tool_trace"]] == [True, True, False]
    assert "ToolPermissionError" in body["tool_trace"][2]["result_preview"]


# ---------------------------------------------------------------------------
# 4. Per-tool timeout guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tool_execution_timeout_returns_structured_error(tmp_path: Path) -> None:
    """A slow tool exceeding tool_timeout_seconds yields a structured ToolTimeoutError."""
    workspace = _build_workspace(tmp_path / "repo")

    class _SlowRAGService:
        async def search(
            self,
            query: str,
            top_k: int | None = None,
            *,
            workspace_id: str = "default",
        ) -> list[object]:
            await asyncio.sleep(0.25)
            return []

    registry = ToolRegistry(
        toolbox=WorkspaceToolbox(workspace),
        rag_service=_SlowRAGService(),  # type: ignore[arg-type]
        tool_timeout_seconds=0.05,
    )

    outcome = await registry.execute("search_docs", {"query": "slow"})
    assert outcome.ok is False
    assert "ToolTimeoutError" in outcome.output_json


# ---------------------------------------------------------------------------
# 5. Tracing middleware & observability endpoints
# ---------------------------------------------------------------------------


def test_tracing_middleware_and_endpoints_record_spans_without_secret_leaks(
    client: TestClient,
    tmp_path: Path,
) -> None:
    """X-Trace-Id links requests to /api/v1/traces spans without leaking API keys."""
    workspace = _build_workspace(tmp_path / "repo")
    settings = _make_settings(llm_api_key="super-secret-api-key-12345")
    trace_store = TraceStore(max_entries=50)
    registry = ToolRegistry(toolbox=WorkspaceToolbox(workspace))
    conv_store = ConversationStore()

    scripted = _ScriptedLLMClient(
        [
            AgentTurnResult(
                tool_calls=[
                    ToolCall(id="t1", name="project_overview", arguments={}),
                    ToolCall(id="t2", name="read_file", arguments={"path": ".env"}),
                ],
                provider="gemini",
                model="gemini-2.5-flash",
            ),
            AgentTurnResult(
                final_text=json.dumps(
                    {
                        "answer": "Done inspecting.",
                        "confidence": "high",
                        "key_points": ["Checked overview."],
                        "suggested_next_actions": [],
                    }
                ),
                provider="gemini",
                model="gemini-2.5-flash",
            ),
        ]
    )

    app.dependency_overrides[get_trace_store] = lambda: trace_store
    app.dependency_overrides[get_investigation_agent] = lambda: InvestigationAgent(
        scripted, registry, conv_store, settings
    )

    res = client.post("/api/v1/investigate", json={"question": "Trace this run"})
    assert res.status_code == 200
    trace_id = res.headers.get("X-Trace-Id")
    assert trace_id

    detail_resp = client.get(f"/api/v1/traces/{trace_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["trace_id"] == trace_id
    assert detail["endpoint"] == "/api/v1/investigate"
    assert detail["status"] == "ok"
    assert detail["steps_used"] == 2
    assert detail["tool_calls_total"] == 2
    assert detail["tool_calls_failed"] == 1
    kinds = {span["kind"] for span in detail["spans"]}
    assert "llm" in kinds
    assert "tool" in kinds
    assert "super-secret-api-key-12345" not in json.dumps(detail)

    summary_resp = client.get("/api/v1/traces")
    assert summary_resp.status_code == 200
    summary = summary_resp.json()
    assert summary["total_requests"] == 1
    assert summary["error_count"] == 0
    assert summary["avg_duration_ms"] >= 0
    assert summary["tool_call_counts"]["tool:project_overview"] == 1
    assert summary["tool_call_counts"]["tool:read_file"] == 1
    assert summary["tool_error_counts"]["tool:read_file"] == 1

    assert client.get("/api/v1/traces/does-not-exist").status_code == 404


def test_openapi_schema_includes_day5_trace_routes(client: TestClient) -> None:
    """OpenAPI schema exposes /api/v1/traces and /api/v1/traces/{trace_id}."""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]
    assert "/api/v1/traces" in paths
    assert "/api/v1/traces/{trace_id}" in paths
