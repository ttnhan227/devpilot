"""Day 4 pytest suite: ToolRegistry, Gemini/OpenAI tool turns, InvestigationAgent, and memory."""

import json
from collections.abc import Generator, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agents import (
    ConversationStore,
    InvestigationAgent,
    ToolRegistry,
    get_conversation_store,
    get_investigation_agent,
)
from app.api.schemas import AskRequest, AskResponse
from app.core.config import Settings
from app.main import app
from app.mcp.tools import WorkspaceToolbox
from app.services import (
    AgentMessage,
    AgentTurnResult,
    GeminiLLMClient,
    OpenAICompatibleLLMClient,
    ToolCall,
    ToolDefinition,
)


def _make_settings(**overrides: object) -> Settings:
    """Create isolated Settings without reading any local .env file."""
    defaults: dict[str, object] = {
        "llm_provider": "gemini",
        "llm_api_key": "test-api-key",
        "llm_model": "gemini-2.5-flash",
        "llm_timeout_seconds": 10.0,
        "agent_max_steps": 5,
        "agent_max_history_messages": 20,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)  # type: ignore[arg-type]


def _build_workspace(root: Path) -> Path:
    """Create a small sample workspace for tool-calling tests."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "src").mkdir()
    (root / "requirements.txt").write_text("fastapi>=0.115\n", encoding="utf-8")
    (root / ".env").write_text("LLM_API_KEY=do-not-leak\n", encoding="utf-8")
    (root / "src" / "app.py").write_text(
        "def compute_total(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    return root


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient and always clear dependency overrides."""
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


class _ScriptedLLMClient:
    """Deterministic fake LLMClient replaying scripted AgentTurnResults."""

    def __init__(self, turns: list[AgentTurnResult]) -> None:
        self._turns = list(turns)
        self.received_messages: list[list[AgentMessage]] = []

    async def ask(self, request: AskRequest) -> AskResponse:
        raise AssertionError("ask() should not be called by InvestigationAgent")

    async def run_tool_turn(
        self,
        messages: Sequence[AgentMessage],
        tools: Sequence[ToolDefinition],
        system_prompt: str,
    ) -> AgentTurnResult:
        self.received_messages.append([m.model_copy(deep=True) for m in messages])
        assert tools, "Expected non-empty tool definitions"
        assert system_prompt
        if not self._turns:
            raise AssertionError("Scripted LLMClient ran out of turns")
        return self._turns.pop(0)


# ---------------------------------------------------------------------------
# 1. Multi-step happy path
# ---------------------------------------------------------------------------


def test_investigate_multi_step_happy_path(client: TestClient, tmp_path: Path) -> None:
    """Turn 1: overview + search_code -> Turn 2: read_file -> Turn 3: final answer."""
    workspace = _build_workspace(tmp_path / "repo")
    settings = _make_settings()
    toolbox = WorkspaceToolbox(workspace)
    registry = ToolRegistry(toolbox=toolbox)
    store = ConversationStore(max_messages=10)

    final_json = json.dumps(
        {
            "answer": "compute_total in src/app.py returns a + b.",
            "confidence": "high",
            "key_points": [
                "Workspace uses Python (requirements.txt detected).",
                "src/app.py lines 1-2 define compute_total(a, b).",
            ],
            "suggested_next_actions": ["Add unit tests for negative inputs."],
        }
    )
    scripted = _ScriptedLLMClient(
        [
            AgentTurnResult(
                tool_calls=[
                    ToolCall(id="c1", name="project_overview", arguments={}),
                    ToolCall(id="c2", name="search_code", arguments={"query": "compute_total"}),
                ],
                provider="gemini",
                model="gemini-2.5-flash",
            ),
            AgentTurnResult(
                tool_calls=[
                    ToolCall(
                        id="c3",
                        name="read_file",
                        arguments={"path": "src/app.py", "start_line": 1, "end_line": 10},
                    )
                ],
                provider="gemini",
                model="gemini-2.5-flash",
            ),
            AgentTurnResult(
                final_text=final_json,
                provider="gemini",
                model="gemini-2.5-flash",
            ),
        ]
    )

    agent = InvestigationAgent(scripted, registry, store, settings)
    app.dependency_overrides[get_investigation_agent] = lambda: agent
    app.dependency_overrides[get_conversation_store] = lambda: store

    response = client.post(
        "/api/v1/investigate",
        json={"question": "How is compute_total implemented?", "max_steps": 5},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["stopped_reason"] == "completed"
    assert body["steps_used"] == 3
    assert body["confidence"] == "high"
    assert "compute_total" in body["answer"]
    assert [t["tool_name"] for t in body["tool_trace"]] == [
        "project_overview",
        "search_code",
        "read_file",
    ]
    assert all(t["ok"] is True and t["duration_ms"] >= 0 for t in body["tool_trace"])
    assert body["conversation_id"]


# ---------------------------------------------------------------------------
# 2. Provider protocol tests (Gemini & OpenAI-compatible)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gemini_run_tool_turn_protocol_via_mock_transport() -> None:
    """GeminiLLMClient serializes functionDeclarations and functionResponse properly."""
    captured_bodies: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        if len(captured_bodies) == 1:
            return httpx.Response(
                status_code=200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "functionCall": {
                                            "name": "read_file",
                                            "args": {"path": "src/app.py"},
                                        },
                                        "thoughtSignature": "sig-gemini-35-abc",
                                    }
                                ]
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            status_code=200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"thought": True, "text": "internal thought summary"},
                                {"text": '{"answer":"ok","confidence":"high","key_points":["k"],"suggested_next_actions":[]}'},
                            ]
                        }
                    }
                ]
            },
        )

    settings = _make_settings(llm_provider="gemini", llm_model="gemini-2.5-flash")
    client = GeminiLLMClient(settings=settings, transport=httpx.MockTransport(handler))
    tools = [
        ToolDefinition(
            name="read_file",
            description="Read a file",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        )
    ]

    turn1 = await client.run_tool_turn(
        messages=[AgentMessage(role="user", content="Read src/app.py")],
        tools=tools,
        system_prompt="You are DevPilot.",
    )
    assert len(turn1.tool_calls) == 1
    assert turn1.tool_calls[0].name == "read_file"
    assert turn1.tool_calls[0].arguments == {"path": "src/app.py"}
    assert turn1.tool_calls[0].thought_signature == "sig-gemini-35-abc"
    decls = captured_bodies[0]["tools"][0]["functionDeclarations"]
    assert decls[0]["parameters"]["type"] == "OBJECT"

    turn2 = await client.run_tool_turn(
        messages=[
            AgentMessage(role="user", content="Read src/app.py"),
            AgentMessage(role="assistant", tool_calls=turn1.tool_calls),
            AgentMessage(
                role="tool",
                tool_call_id=turn1.tool_calls[0].id,
                tool_name="read_file",
                content='{"content": "return a + b"}',
            ),
        ],
        tools=tools,
        system_prompt="You are DevPilot.",
    )
    assert turn2.tool_calls == []
    assert turn2.final_text is not None
    assert "internal thought summary" not in turn2.final_text
    # Verify thoughtSignature preservation and functionResponse formatting on follow-up turn
    last_contents = captured_bodies[1]["contents"]
    assert last_contents[-2]["role"] == "model"
    assert last_contents[-2]["parts"][0]["thoughtSignature"] == "sig-gemini-35-abc"
    assert last_contents[-1]["role"] == "user"
    assert last_contents[-1]["parts"][0]["functionResponse"]["name"] == "read_file"


@pytest.mark.asyncio
async def test_openai_run_tool_turn_protocol_via_mock_transport() -> None:
    """OpenAICompatibleLLMClient serializes tools, tool_calls, and role='tool' messages."""
    captured_bodies: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        if len(captured_bodies) == 1:
            return httpx.Response(
                status_code=200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_abc",
                                        "type": "function",
                                        "function": {
                                            "name": "search_code",
                                            "arguments": json.dumps({"query": "compute_total"}),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            status_code=200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"answer":"done","confidence":"high","key_points":["ok"],"suggested_next_actions":[]}',
                        }
                    }
                ]
            },
        )

    settings = _make_settings(llm_provider="openai-compatible", llm_model="gpt-4o-mini")
    client = OpenAICompatibleLLMClient(settings=settings, transport=httpx.MockTransport(handler))
    tools = [
        ToolDefinition(
            name="search_code",
            description="Search code",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
    ]

    turn1 = await client.run_tool_turn(
        messages=[AgentMessage(role="user", content="Find compute_total")],
        tools=tools,
        system_prompt="You are DevPilot.",
    )
    assert len(turn1.tool_calls) == 1
    assert turn1.tool_calls[0].id == "call_abc"
    assert turn1.tool_calls[0].name == "search_code"
    assert turn1.tool_calls[0].arguments == {"query": "compute_total"}
    assert captured_bodies[0]["tools"][0]["type"] == "function"

    turn2 = await client.run_tool_turn(
        messages=[
            AgentMessage(role="user", content="Find compute_total"),
            AgentMessage(role="assistant", tool_calls=turn1.tool_calls),
            AgentMessage(
                role="tool",
                tool_call_id="call_abc",
                tool_name="search_code",
                content='{"matches": []}',
            ),
        ],
        tools=tools,
        system_prompt="You are DevPilot.",
    )
    assert turn2.tool_calls == []
    assert turn2.final_text is not None
    sent_messages = captured_bodies[1]["messages"]
    assert sent_messages[-1] == {
        "role": "tool",
        "tool_call_id": "call_abc",
        "content": '{"matches": []}',
    }


# ---------------------------------------------------------------------------
# 3. Error recovery & max_steps guard
# ---------------------------------------------------------------------------


def test_investigate_recovers_from_tool_security_error(
    client: TestClient,
    tmp_path: Path,
) -> None:
    """Attempting to read .env yields an ok=False observation and the agent recovers cleanly."""
    workspace = _build_workspace(tmp_path / "repo")
    settings = _make_settings()
    registry = ToolRegistry(toolbox=WorkspaceToolbox(workspace))
    store = ConversationStore()

    scripted = _ScriptedLLMClient(
        [
            AgentTurnResult(
                tool_calls=[ToolCall(id="sec1", name="read_file", arguments={"path": ".env"})],
                provider="gemini",
                model="gemini-2.5-flash",
            ),
            AgentTurnResult(
                final_text=json.dumps(
                    {
                        "answer": "Access to .env is blocked by security policy.",
                        "confidence": "high",
                        "key_points": ["Sensitive files are rejected by ToolSecurityError."],
                        "suggested_next_actions": ["Inspect .env.example instead."],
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

    response = client.post(
        "/api/v1/investigate",
        json={"question": "Show me what is inside .env"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["stopped_reason"] == "completed"
    assert body["steps_used"] == 2
    assert len(body["tool_trace"]) == 1
    assert body["tool_trace"][0]["ok"] is False
    assert "ToolSecurityError" in body["tool_trace"][0]["result_preview"]
    # Confirm the error observation was fed back to the LLM on turn 2
    turn2_tool_msg = scripted.received_messages[1][-1]
    assert turn2_tool_msg.role == "tool"
    assert "ToolSecurityError" in (turn2_tool_msg.content or "")


def test_investigate_max_steps_guard_halts_cleanly(
    client: TestClient,
    tmp_path: Path,
) -> None:
    """When the model never stops calling tools, the loop halts at max_steps."""
    workspace = _build_workspace(tmp_path / "repo")
    settings = _make_settings()
    registry = ToolRegistry(toolbox=WorkspaceToolbox(workspace))
    store = ConversationStore()

    looping_turns = [
        AgentTurnResult(
            tool_calls=[ToolCall(id=f"loop_{i}", name="project_overview", arguments={})],
            provider="gemini",
            model="gemini-2.5-flash",
        )
        for i in range(5)
    ]
    scripted = _ScriptedLLMClient(looping_turns)

    app.dependency_overrides[get_investigation_agent] = lambda: InvestigationAgent(
        scripted, registry, store, settings
    )

    response = client.post(
        "/api/v1/investigate",
        json={"question": "Loop forever.", "max_steps": 2},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["stopped_reason"] == "max_steps_reached"
    assert body["steps_used"] == 2
    assert len(body["tool_trace"]) == 2


# ---------------------------------------------------------------------------
# 4. Multi-turn conversation state & history endpoint
# ---------------------------------------------------------------------------


def test_investigate_multi_turn_conversation_state_and_history_endpoint(
    client: TestClient,
    tmp_path: Path,
) -> None:
    """Follow-up calls with conversation_id receive prior turns and are inspectable via GET."""
    workspace = _build_workspace(tmp_path / "repo")
    settings = _make_settings()
    registry = ToolRegistry(toolbox=WorkspaceToolbox(workspace))
    store = ConversationStore(max_messages=10)

    scripted = _ScriptedLLMClient(
        [
            AgentTurnResult(
                final_text=json.dumps(
                    {
                        "answer": "First finding: repo uses Python.",
                        "confidence": "high",
                        "key_points": ["Found requirements.txt"],
                        "suggested_next_actions": [],
                    }
                ),
                provider="gemini",
                model="gemini-2.5-flash",
            ),
            AgentTurnResult(
                final_text=json.dumps(
                    {
                        "answer": "Follow-up: src/app.py has compute_total.",
                        "confidence": "high",
                        "key_points": ["Remembered prior Python context."],
                        "suggested_next_actions": [],
                    }
                ),
                provider="gemini",
                model="gemini-2.5-flash",
            ),
        ]
    )

    agent = InvestigationAgent(scripted, registry, store, settings)
    app.dependency_overrides[get_investigation_agent] = lambda: agent
    app.dependency_overrides[get_conversation_store] = lambda: store

    first = client.post("/api/v1/investigate", json={"question": "What stack is this?"})
    assert first.status_code == 200
    cid = first.json()["conversation_id"]

    second = client.post(
        "/api/v1/investigate",
        json={"question": "And what function is in src/app.py?", "conversation_id": cid},
    )
    assert second.status_code == 200
    assert second.json()["conversation_id"] == cid

    # Verify the model received the prior user + assistant turns plus the new question
    second_turn_messages = scripted.received_messages[1]
    assert [m.role for m in second_turn_messages] == ["user", "assistant", "user"]
    assert second_turn_messages[0].content == "What stack is this?"
    assert second_turn_messages[1].content == "First finding: repo uses Python."

    # Inspect via GET /api/v1/conversations/{id}
    history = client.get(f"/api/v1/conversations/{cid}")
    assert history.status_code == 200
    history_body = history.json()
    assert history_body["conversation_id"] == cid
    assert len(history_body["messages"]) == 4

    # Unknown conversation ID returns 404
    missing = client.get("/api/v1/conversations/does-not-exist")
    assert missing.status_code == 404


def test_openapi_schema_includes_day4_agent_routes(client: TestClient) -> None:
    """OpenAPI schema exposes /api/v1/investigate and /api/v1/conversations/{conversation_id}."""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]
    assert "/api/v1/investigate" in paths
    assert "/api/v1/conversations/{conversation_id}" in paths
