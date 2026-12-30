"""Tests for runtime settings overrides, SSE investigation streaming, and read-only git_diff."""

from collections.abc import Generator, Sequence
import json
from pathlib import Path
import subprocess

import pytest
from fastapi.testclient import TestClient

from app.agents import ConversationStore, InvestigationAgent, ToolRegistry, get_investigation_agent
from app.api.schemas import AskRequest, AskResponse
from app.core.config import Settings
from app.core.runtime_settings import get_runtime_settings_store
from app.main import app
from app.mcp.tools import WorkspaceToolbox
from app.services import (
    AgentMessage,
    AgentTurnResult,
    OpenAICompatibleLLMClient,
    ToolCall,
    ToolDefinition,
    get_llm_client,
)
from app.core.config import get_settings


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient and always clean up overrides and runtime settings."""
    store = get_runtime_settings_store()
    store.reset()
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    store.reset()


def test_runtime_settings_update_takes_effect_and_never_leaks_raw_key(client: TestClient) -> None:
    """PUT /api/v1/settings updates /health and get_llm_client without echoing raw API key."""
    secret_key = "sk-live-very-secret-test-key-9999"

    put_resp = client.put(
        "/api/v1/settings",
        json={
            "llm_provider": "openai-compatible",
            "llm_model": "qwen2.5-coder:7b",
            "llm_base_url": "http://localhost:11434/v1",
            "llm_api_key": secret_key,
            "agent_max_steps": 7,
        },
    )
    assert put_resp.status_code == 200
    assert secret_key not in put_resp.text
    put_body = put_resp.json()
    assert put_body["llm_provider"] == "openai-compatible"
    assert put_body["llm_model"] == "qwen2.5-coder:7b"
    assert put_body["has_api_key"] is True
    assert put_body["api_key_masked"] == "sk-l...9999"
    assert put_body["agent_max_steps"] == 7

    get_resp = client.get("/api/v1/settings")
    assert get_resp.status_code == 200
    assert secret_key not in get_resp.text
    assert get_resp.json()["api_key_masked"] == "sk-l...9999"

    # /health and get_llm_client reflect the updated provider/model immediately
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["provider"] == "openai-compatible"
    assert health.json()["model"] == "qwen2.5-coder:7b"
    assert isinstance(get_llm_client(get_settings()), OpenAICompatibleLLMClient)

    # Blank llm_api_key preserves existing key; clear_api_key=True clears it
    keep_resp = client.put("/api/v1/settings", json={"llm_model": "llama3.2", "llm_api_key": ""})
    assert keep_resp.status_code == 200
    assert keep_resp.json()["has_api_key"] is True
    assert keep_resp.json()["llm_model"] == "llama3.2"

    clear_resp = client.put("/api/v1/settings", json={"clear_api_key": True})
    assert clear_resp.status_code == 200
    assert clear_resp.json()["has_api_key"] is False
    assert clear_resp.json()["api_key_masked"] is None


def test_investigate_stream_emits_step_tool_and_final_sse_events(
    client: TestClient,
    tmp_path: Path,
) -> None:
    """POST /api/v1/investigate/stream emits step_start, tool_result, and final SSE frames."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("VALUE = 1\n", encoding="utf-8")

    class _StreamScriptedLLM:
        def __init__(self) -> None:
            self._turns = [
                AgentTurnResult(
                    tool_calls=[ToolCall(id="s1", name="project_overview", arguments={})],
                    provider="gemini",
                    model="gemini-2.5-flash",
                ),
                AgentTurnResult(
                    final_text=json.dumps(
                        {
                            "answer": "Streamed answer complete.",
                            "confidence": "high",
                            "key_points": ["Streamed step_start and tool_result live."],
                            "suggested_next_actions": [],
                        }
                    ),
                    provider="gemini",
                    model="gemini-2.5-flash",
                ),
            ]

        async def ask(self, request: AskRequest) -> AskResponse:
            raise AssertionError("ask not expected")

        async def run_tool_turn(
            self,
            messages: Sequence[AgentMessage],
            tools: Sequence[ToolDefinition],
            system_prompt: str,
        ) -> AgentTurnResult:
            return self._turns.pop(0)

    settings = Settings(_env_file=None, llm_api_key="test-key")  # type: ignore[call-arg]
    agent = InvestigationAgent(
        llm_client=_StreamScriptedLLM(),
        tool_registry=ToolRegistry(toolbox=WorkspaceToolbox(repo)),
        conversation_store=ConversationStore(),
        settings=settings,
    )
    app.dependency_overrides[get_investigation_agent] = lambda: agent

    resp = client.post(
        "/api/v1/investigate/stream",
        json={"question": "Stream a quick overview", "max_steps": 4},
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]

    events = [
        json.loads(line.removeprefix("data:").strip())
        for line in resp.text.splitlines()
        if line.startswith("data:")
    ]
    event_types = [e["type"] for e in events]
    assert event_types == ["step_start", "tool_result", "step_start", "final"]
    assert events[1]["tool_name"] == "project_overview"
    assert events[1]["ok"] is True
    assert events[-1]["response"]["answer"] == "Streamed answer complete."


def test_git_status_and_diff_on_git_repo_and_non_git_dir(tmp_path: Path) -> None:
    """git_status_and_diff reports real uncommitted changes safely and handles non-git folders."""
    non_git = tmp_path / "plain"
    non_git.mkdir()
    plain_result = WorkspaceToolbox(non_git).git_status_and_diff()
    assert plain_result.is_git_repo is False
    assert plain_result.note is not None

    git_repo = tmp_path / "git_proj"
    git_repo.mkdir()
    subprocess.run(["git", "init"], cwd=git_repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=git_repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=git_repo, check=True)
    target = git_repo / "hello.py"
    target.write_text("print('v1')\n", encoding="utf-8")
    subprocess.run(["git", "add", "hello.py"], cwd=git_repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=git_repo, check=True, capture_output=True)

    # Modify tracked file to produce a real diff
    target.write_text("print('v2')\n", encoding="utf-8")
    diff_result = WorkspaceToolbox(git_repo).git_status_and_diff()
    assert diff_result.is_git_repo is True
    assert "hello.py" in diff_result.status_short
    assert "v2" in diff_result.diff_patch
