"""Self-contained 6-step DevPilot demo runner (offline deterministic or live server)."""

import argparse
import asyncio
import json
from pathlib import Path
import sys
from typing import Literal

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.agents import (  # noqa: E402
    ConversationStore,
    InvestigationAgent,
    ToolRegistry,
    get_conversation_store,
    get_investigation_agent,
)
from app.core.config import Settings  # noqa: E402
from app.core.tracing import TraceStore, get_trace_store  # noqa: E402
from app.evals import DeterministicHashEmbeddingClient, EvaluationRunner  # noqa: E402
from app.main import app  # noqa: E402
from app.mcp.tools import WorkspaceToolbox  # noqa: E402
from app.retrieval import InMemoryVectorStore, RAGService, get_rag_service  # noqa: E402
from app.services import GeminiLLMClient, get_llm_client  # noqa: E402


def _make_offline_settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="gemini",
        llm_api_key="demo-offline-key",
        llm_model="gemini-2.5-flash",
        llm_timeout_seconds=10.0,
        llm_max_retries=0,
        llm_retry_base_delay_seconds=0.0,
        workspace_root=str(REPO_ROOT),
        chunk_size=800,
        chunk_overlap=120,
    )


def _make_offline_llm_transport() -> httpx.MockTransport:
    """Mock Gemini HTTP responses while exercising the real GeminiLLMClient code path."""
    investigate_step = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal investigate_step
        body = json.loads(request.content.decode("utf-8"))

        # Structured ask() call
        if "generationConfig" in body:
            payload = {
                "answer": (
                    "PgVectorStore enforces UNIQUE (source_path, chunk_index) and upserts "
                    "with ON CONFLICT DO UPDATE so re-indexing never creates duplicate chunks."
                ),
                "confidence": "high",
                "key_points": [
                    "Each chunk carries a deterministic SHA-256 content_hash.",
                    "Cosine similarity is computed as 1 - (embedding <=> query).",
                ],
                "suggested_next_actions": [
                    "Start pgvector locally with docker compose up -d to test persistence.",
                ],
            }
            return httpx.Response(
                status_code=200,
                json={"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]},
            )

        # Multi-step tool-calling investigation turns
        investigate_step += 1
        if investigate_step == 1:
            parts = [
                {"functionCall": {"name": "project_overview", "args": {}}},
                {"functionCall": {"name": "read_file", "args": {"path": ".env"}}},
            ]
        elif investigate_step == 2:
            parts = [
                {
                    "functionCall": {
                        "name": "read_file",
                        "args": {"path": "app/api/schemas.py", "start_line": 1, "end_line": 40},
                    }
                }
            ]
        else:
            final_payload = {
                "answer": (
                    "DevPilot uses Python 3.12 with FastAPI and Pydantic v2. "
                    "Access to .env was blocked by ToolSecurityError, so the investigation "
                    "recovered by reading app/api/schemas.py."
                ),
                "confidence": "high",
                "key_points": [
                    "Detected Python manifests in workspace root.",
                    "Sensitive file .env was rejected cleanly by WorkspaceToolbox.",
                    "Schemas live in app/api/schemas.py with strict validation.",
                ],
                "suggested_next_actions": [
                    "Inspect GET /api/v1/traces/{trace_id} for per-span timings.",
                ],
            }
            parts = [{"text": json.dumps(final_payload)}]

        return httpx.Response(
            status_code=200,
            json={"candidates": [{"content": {"parts": parts}}]},
        )

    return httpx.MockTransport(handler)


def _print_header(step: str, title: str) -> None:
    print(f"\n[{step}] {title}")
    print("-" * 64)


def _run_http_demo(http_client: httpx.Client, *, docs_dir: str) -> None:
    # 1. Health + X-Trace-Id
    _print_header("1/6", "GET /health + X-Trace-Id correlation")
    health = http_client.get("/health")
    health.raise_for_status()
    print(f"Status: {health.status_code} | X-Trace-Id: {health.headers.get('X-Trace-Id')}")
    print(json.dumps(health.json()))

    # 2. Ingest docs/ + semantic search
    _print_header("2/6", "POST /api/v1/ingest + POST /api/v1/search")
    ingest = http_client.post("/api/v1/ingest", json={"directory": docs_dir})
    ingest.raise_for_status()
    print(f"Ingest: {json.dumps(ingest.json())}")

    search = http_client.post(
        "/api/v1/search",
        json={"query": "How does pgvector avoid duplicate chunks?", "top_k": 2},
    )
    search.raise_for_status()
    top_hits = search.json()["results"]
    for hit in top_hits:
        print(
            f"  - {hit['source_path']}:{hit['start_line']}-{hit['end_line']} "
            f"(score={hit['score']:.4f})"
        )

    # 3. Grounded Q&A with citations
    _print_header("3/6", "POST /api/v1/ask (use_rag=true)")
    ask_resp = http_client.post(
        "/api/v1/ask",
        json={
            "question": "How does DevPilot avoid duplicate chunks when re-indexing?",
            "use_rag": True,
            "top_k": 2,
        },
    )
    ask_resp.raise_for_status()
    ask_body = ask_resp.json()
    print(f"Confidence: {ask_body['confidence']} | Citations: {len(ask_body['citations'])}")
    print(f"Answer: {ask_body['answer']}")
    for cite in ask_body["citations"]:
        print(f"  * [{cite['source_path']}:{cite['start_line']}-{cite['end_line']}]")

    # 4. Multi-step investigation with .env security block & recovery
    _print_header("4/6", "POST /api/v1/investigate (multi-step + security block)")
    inv_resp = http_client.post(
        "/api/v1/investigate",
        json={
            "question": "Summarize the stack, check .env if allowed, and inspect schemas.",
            "max_steps": 5,
        },
    )
    inv_resp.raise_for_status()
    inv_body = inv_resp.json()
    inv_trace_id = inv_resp.headers.get("X-Trace-Id")
    print(
        f"Conversation: {inv_body['conversation_id']} | "
        f"Steps: {inv_body['steps_used']} | Stopped: {inv_body['stopped_reason']}"
    )
    for item in inv_body["tool_trace"]:
        status = "OK" if item["ok"] else "BLOCKED"
        print(f"  step {item['step']} | {item['tool_name']} -> {status} ({item['duration_ms']} ms)")
        if not item["ok"]:
            print(f"    detail: {item['result_preview']}")
    print(f"Answer: {inv_body['answer']}")

    # 5. Span trace inspection
    _print_header("5/6", f"GET /api/v1/traces/{inv_trace_id}")
    trace_resp = http_client.get(f"/api/v1/traces/{inv_trace_id}")
    trace_resp.raise_for_status()
    trace = trace_resp.json()
    print(
        f"Status: {trace['status']} | Duration: {trace['duration_ms']} ms | "
        f"Tools: {trace['tool_calls_total']} ({trace['tool_calls_failed']} failed)"
    )
    for span in trace["spans"]:
        print(
            f"  - [{span['kind']}] {span['name']} | ok={span['ok']} | "
            f"{span['duration_ms']} ms | {span['detail']}"
        )


def _run_eval_summary() -> None:
    _print_header("6/6", "Offline evaluation summary (app/evals/dataset.json)")
    runner = EvaluationRunner(workspace_root=REPO_ROOT)
    report = asyncio.run(runner.run(mode="offline"))
    print(
        f"Cases: {report.passed_cases}/{report.total_cases} passed "
        f"({report.pass_rate * 100:.1f}%) in {report.duration_ms:.2f} ms"
    )
    for category, metrics in report.category_metrics.items():
        formatted = ", ".join(f"{name}={value:.2f}" for name, value in metrics.items())
        print(f"  - {category}: {formatted}")


def run_demo(mode: Literal["offline", "live"], base_url: str) -> int:
    print(f"=== DevPilot v1.0.0 Demo ({mode} mode) ===")
    docs_dir = str(REPO_ROOT / "docs")

    if mode == "offline":
        from fastapi.testclient import TestClient

        from app.core.workspaces import WorkspaceManager, get_workspace_manager

        settings = _make_offline_settings()
        trace_store = TraceStore(max_entries=50)
        conv_store = ConversationStore(max_messages=20)
        workspace_manager = WorkspaceManager(
            initial_workspace=REPO_ROOT,
            base_dir=REPO_ROOT.parent,
            registry_path=None,
        )
        rag_service = RAGService(
            embedding_client=DeterministicHashEmbeddingClient(),
            vector_store=InMemoryVectorStore(),
            settings=settings,
        )
        llm_client = GeminiLLMClient(
            settings=settings,
            transport=_make_offline_llm_transport(),
        )
        registry = ToolRegistry(
            toolbox=WorkspaceToolbox(REPO_ROOT),
            rag_service=rag_service,
        )
        agent = InvestigationAgent(llm_client, registry, conv_store, settings)

        app.dependency_overrides[get_workspace_manager] = lambda: workspace_manager
        app.dependency_overrides[get_trace_store] = lambda: trace_store
        app.dependency_overrides[get_rag_service] = lambda: rag_service
        app.dependency_overrides[get_llm_client] = lambda: llm_client
        app.dependency_overrides[get_conversation_store] = lambda: conv_store
        app.dependency_overrides[get_investigation_agent] = lambda: agent
        try:
            with TestClient(app) as client:
                _run_http_demo(client, docs_dir=docs_dir)
        finally:
            app.dependency_overrides.clear()
    else:
        with httpx.Client(base_url=base_url, timeout=30.0) as client:
            _run_http_demo(client, docs_dir="docs")

    _run_eval_summary()
    print("\n=== Demo complete ===")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the 6-step DevPilot demo.")
    parser.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="Run with deterministic offline mocks (default) or against a live uvicorn server.",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Base URL of the running DevPilot API when using --mode live.",
    )
    args = parser.parse_args(argv)
    return run_demo(mode=args.mode, base_url=args.base_url)


if __name__ == "__main__":
    sys.exit(main())
