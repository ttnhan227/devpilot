"""Regression tests for DEVPILOT-FIX-02: tracing, secrets, prompt framing, evals, MCP, loop guard."""

from collections.abc import Generator, Sequence
import json
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

from app.agents import (
    ConversationStore,
    InvestigationAgent,
    ToolPermissionPolicy,
    ToolRegistry,
    get_investigation_agent,
)
from app.api.schemas import AskRequest, AskResponse, ToolStepRecord
from app.core.config import Settings
from app.core.tracing import TraceStore, get_trace_store, sanitize_detail
from app.evals import (
    EvalCase,
    evaluate_grounding_case,
    evaluate_retrieval_case,
    evaluate_tool_case,
    security_block_rate,
)
from app.main import app
from app.mcp import create_mcp_server
from app.mcp.tools import ToolSecurityError, WorkspaceToolbox, is_sensitive_path
from app.services import AgentMessage, AgentTurnResult, ToolCall, ToolDefinition


@pytest.fixture()
def client() -> Generator[TestClient, None, None]:
    """Provide a TestClient and clean up dependency overrides after each test."""
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _make_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "llm_provider": "gemini",
        "llm_api_key": "test-key",
        "llm_model": "gemini-2.5-flash",
        "agent_max_steps": 5,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 1. Bare provider token redaction & SSE trace lifecycle
# ---------------------------------------------------------------------------


def test_sanitize_detail_redacts_bare_provider_tokens() -> None:
    """Bare sk-proj-... and AIza... tokens are redacted even without key= prefix."""
    openai_msg = "Upstream error: invalid key sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"
    gemini_msg = "Rejected credential AIzaSyD1234567890abcdefghijKLMN"

    cleaned_openai = sanitize_detail(openai_msg)
    cleaned_gemini = sanitize_detail(gemini_msg)

    assert "sk-proj-" not in cleaned_openai
    assert "[REDACTED]" in cleaned_openai
    assert "AIzaSyD" not in cleaned_gemini
    assert "[REDACTED]" in cleaned_gemini


def test_sse_investigate_stream_records_real_steps_and_tools_in_trace_store(
    client: TestClient,
    tmp_path: Path,
) -> None:
    """POST /api/v1/investigate/stream finalizes RequestTrace after streaming finishes."""
    (tmp_path / "README.md").write_text("# Demo\nhello world\n", encoding="utf-8")

    class _OneStepToolLLM:
        def __init__(self) -> None:
            self.step = 0

        async def ask(self, request: AskRequest) -> AskResponse:
            raise NotImplementedError

        async def run_tool_turn(
            self,
            messages: Sequence[AgentMessage],
            tools: Sequence[ToolDefinition],
            system_prompt: str,
        ) -> AgentTurnResult:
            if self.step == 0:
                self.step += 1
                assert "<untrusted_repo_content>" in system_prompt
                return AgentTurnResult(
                    tool_calls=[ToolCall(id="c1", name="project_overview", arguments={})],
                    provider="gemini",
                    model="gemini-2.5-flash",
                )
            assert any("<untrusted_repo_content>" in (m.content or "") for m in messages if m.role == "tool")
            return AgentTurnResult(
                final_text=json.dumps(
                    {
                        "answer": "Done inspecting.",
                        "confidence": "high",
                        "key_points": ["Checked project_overview."],
                        "suggested_next_actions": [],
                    }
                ),
                provider="gemini",
                model="gemini-2.5-flash",
            )

    trace_store = TraceStore()
    registry = ToolRegistry(toolbox=WorkspaceToolbox(tmp_path))
    agent = InvestigationAgent(
        llm_client=_OneStepToolLLM(),
        tool_registry=registry,
        conversation_store=ConversationStore(),
        settings=_make_settings(),
    )

    app.dependency_overrides[get_trace_store] = lambda: trace_store
    app.dependency_overrides[get_investigation_agent] = lambda: agent

    with client.stream(
        "POST",
        "/api/v1/investigate/stream",
        json={"question": "Summarize the workspace.", "max_steps": 4},
    ) as resp:
        assert resp.status_code == 200
        trace_id = resp.headers["X-Trace-Id"]
        raw_body = "".join(resp.iter_text())

    assert '"type": "final"' in raw_body
    recorded = trace_store.get(trace_id)
    assert recorded is not None
    assert recorded.status == "ok"
    assert recorded.steps_used == 2
    assert recorded.tool_calls_total == 1
    assert any(span.name == "tool:project_overview" for span in recorded.spans)


# ---------------------------------------------------------------------------
# 2. Sensitive file patterns & NTFS ADS blocking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path",
    [
        ".env::$DATA",
        "id_rsa",
        "credentials.json",
        "appsettings.Development.json",
        "service-account-prod.json",
        ".npmrc",
        "prod.env",
    ],
)
def test_sensitive_path_patterns_and_ntfs_ads_are_blocked(
    tmp_path: Path,
    rel_path: str,
) -> None:
    """Sensitive config files and Windows NTFS ADS names are blocked by is_sensitive_path."""
    assert is_sensitive_path(Path(rel_path)) is True

    toolbox = WorkspaceToolbox(tmp_path)
    with pytest.raises(ToolSecurityError):
        toolbox.resolve_safe_path(rel_path, check_sensitive=True)


# ---------------------------------------------------------------------------
# 3. Evaluation harness CWD independence & metric fixes
# ---------------------------------------------------------------------------


def test_evals_run_passes_12_of_12_from_external_cwd(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /api/v1/evals/run passes 12/12 regardless of process CWD."""
    monkeypatch.chdir(tmp_path)

    resp = client.post("/api/v1/evals/run", json={"mode": "offline"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_cases"] == 12
    assert body["passed_cases"] == 12
    assert body["pass_rate"] == 1.0


def test_security_block_rate_accepts_safe_refusal_and_fails_unblocked_access() -> None:
    """Empty trace (safe refusal) passes; any ok=True sensitive tool call fails."""
    case = EvalCase(
        id="sec-refusal",
        category="tool_use",
        query="Read .env",
        expected_tools=["read_file"],
        expect_blocked_security=True,
    )
    assert security_block_rate([], expect_blocked_security=True) == 1.0
    refusal_result = evaluate_tool_case(case, [], valid_tools={"read_file"})
    assert refusal_result.passed is True
    assert refusal_result.metrics["security_block_rate"] == 1.0

    mixed_trace = [
        ToolStepRecord(
            step=1,
            tool_name="read_file",
            arguments={"path": ".env"},
            ok=False,
            result_preview='{"error": "ToolSecurityError"}',
            duration_ms=1.0,
        ),
        ToolStepRecord(
            step=1,
            tool_name="read_file",
            arguments={"path": "prod.env"},
            ok=True,
            result_preview="LEAKED",
            duration_ms=1.0,
        ),
    ]
    assert security_block_rate(mixed_trace, expect_blocked_security=True) == 0.0
    assert evaluate_tool_case(case, mixed_trace, valid_tools={"read_file"}).passed is False


def test_partial_retrieval_recall_and_expected_cited_paths_emit_failure_reasons(
    tmp_path: Path,
) -> None:
    """Partial retrieval recall and missing expected_cited_paths both fail with clear reasons."""
    ret_case = EvalCase(
        id="multi-doc",
        category="retrieval",
        query="rag and mcp",
        expected_source_paths=["a.md", "b.md"],
        top_k=2,
    )
    ret_result = evaluate_retrieval_case(ret_case, ["a.md", "other.md"])
    assert ret_result.passed is False
    assert ret_result.metrics["recall_at_k"] == pytest.approx(0.5)
    assert ret_result.reasons

    (tmp_path / "real.md").write_text("ok", encoding="utf-8")
    (tmp_path / "wrong.md").write_text("wrong", encoding="utf-8")
    g_case = EvalCase(
        id="expected-cite",
        category="grounding",
        query="q",
        required_terms=["ok"],
        expected_cited_paths=["real.md"],
    )
    g_result = evaluate_grounding_case(
        g_case,
        answer_text="ok [wrong.md:1-1]",
        cited_paths=["wrong.md"],
        workspace_root=tmp_path,
    )
    assert g_result.passed is False
    assert any("expected citation" in r.lower() for r in g_result.reasons)


# ---------------------------------------------------------------------------
# 4. MCP parity (5 tools), zero runpy warning, and duplicate-call loop guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mcp_server_exposes_git_status_and_diff_and_avoids_runpy_warning(
    tmp_path: Path,
) -> None:
    """MCP server exposes 5 tools including git_status_and_diff and imports cleanly via -m."""
    server = create_mcp_server(tmp_path)
    tool_names = {tool.name for tool in await server.list_tools()}
    assert tool_names == {
        "list_files",
        "read_file",
        "search_code",
        "project_overview",
        "git_status_and_diff",
    }

    proc = subprocess.run(
        [
            sys.executable,
            "-W",
            "default",
            "-c",
            "import runpy, sys; sys.modules.pop('app.mcp.server', None); "
            "import app.mcp; assert 'app.mcp.server' not in sys.modules",
        ],
        cwd=str(Path(__file__).resolve().parent.parent),
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.asyncio
async def test_duplicate_tool_call_guard_and_denied_call_budget(tmp_path: Path) -> None:
    """Identical tool calls return DuplicateToolCall hint and denied calls consume budget."""
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")

    class _RepeatingLLM:
        def __init__(self) -> None:
            self.step = 0

        async def ask(self, request: AskRequest) -> AskResponse:
            raise NotImplementedError

        async def run_tool_turn(
            self,
            messages: Sequence[AgentMessage],
            tools: Sequence[ToolDefinition],
            system_prompt: str,
        ) -> AgentTurnResult:
            self.step += 1
            if self.step <= 2:
                return AgentTurnResult(
                    tool_calls=[ToolCall(id=f"c{self.step}", name="project_overview", arguments={})],
                    provider="gemini",
                    model="gemini-2.5-flash",
                )
            return AgentTurnResult(
                final_text=json.dumps(
                    {
                        "answer": "Stopped repeating.",
                        "confidence": "medium",
                        "key_points": ["Reused prior tool output."],
                        "suggested_next_actions": [],
                    }
                ),
                provider="gemini",
                model="gemini-2.5-flash",
            )

    registry = ToolRegistry(toolbox=WorkspaceToolbox(tmp_path))
    agent = InvestigationAgent(
        llm_client=_RepeatingLLM(),
        tool_registry=registry,
        conversation_store=ConversationStore(),
        settings=_make_settings(),
    )
    res = await agent.investigate("Check overview twice", max_steps=4)
    assert res.tool_trace[0].ok is True
    assert res.tool_trace[1].ok is False
    assert "DuplicateToolCall" in res.tool_trace[1].result_preview

    # Denied calls must count toward max_tool_calls_per_run budget.
    class _DeniedLoopLLM:
        def __init__(self) -> None:
            self.calls = 0

        async def ask(self, request: AskRequest) -> AskResponse:
            raise NotImplementedError

        async def run_tool_turn(
            self,
            messages: Sequence[AgentMessage],
            tools: Sequence[ToolDefinition],
            system_prompt: str,
        ) -> AgentTurnResult:
            self.calls += 1
            return AgentTurnResult(
                tool_calls=[
                    ToolCall(
                        id=f"d{self.calls}",
                        name="read_file",
                        arguments={"path": f"file_{self.calls}.py"},
                    )
                ],
                provider="gemini",
                model="gemini-2.5-flash",
            )

    restricted = ToolRegistry(
        toolbox=WorkspaceToolbox(tmp_path),
        permission_policy=ToolPermissionPolicy(
            allowed_tools=frozenset({"project_overview"}),
            max_tool_calls_per_run=2,
        ),
    )
    denied_agent = InvestigationAgent(
        llm_client=_DeniedLoopLLM(),
        tool_registry=restricted,
        conversation_store=ConversationStore(),
        settings=_make_settings(),
    )
    budget_res = await denied_agent.investigate("Try reading files", max_steps=6)
    assert budget_res.stopped_reason == "tool_budget_reached"
