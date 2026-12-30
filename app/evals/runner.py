"""EvaluationRunner supporting offline deterministic mode and live LLM/embedding mode."""

from collections.abc import Sequence
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Literal

from app.agents.investigator import InvestigationAgent
from app.agents.memory import ConversationStore
from app.agents.tool_registry import ToolRegistry
from app.api.schemas import AskRequest, AskResponse
from app.core.config import Settings, get_settings
from app.evals.metrics import (
    evaluate_grounding_case,
    evaluate_retrieval_case,
    evaluate_tool_case,
)
from app.evals.schemas import EvalCase, EvalCaseResult, EvalReport
from app.mcp.tools import WorkspaceToolbox
from app.retrieval import InMemoryVectorStore, RAGService, get_embedding_client
from app.services import (
    AgentMessage,
    AgentTurnResult,
    ToolCall,
    ToolDefinition,
    get_llm_client,
)

DEFAULT_DATASET_PATH = Path(__file__).with_name("dataset.json")
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_.\-/]+")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "are",
        "how",
        "does",
        "what",
        "which",
        "when",
        "can",
        "into",
        "your",
        "use",
        "using",
        "not",
    }
)


class DeterministicHashEmbeddingClient:
    """Pure-Python L2-normalized feature-hashing BoW embedder for zero-cost offline evals."""

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    async def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        tokens = [
            tok.lower()
            for tok in _TOKEN_PATTERN.findall(text)
            if len(tok) > 1 and tok.lower() not in _STOPWORDS
        ]
        # Add both unigrams and simple punctuation-split subtokens (e.g. day2-rag.md -> day2, rag)
        expanded: list[str] = list(tokens)
        for tok in tokens:
            for part in re.split(r"[_\-./]+", tok):
                if len(part) > 1 and part not in _STOPWORDS:
                    expanded.append(part)

        for token in expanded:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return vec
        return [v / norm for v in vec]


class _OfflineScriptedAgentLLM:
    """Deterministic scripted LLMClient exercising real WorkspaceToolbox calls and recovery."""

    def __init__(self, tool_calls: list[ToolCall], final_answer: str) -> None:
        self._tool_calls = tool_calls
        self._final_answer = final_answer
        self._step = 0

    async def ask(self, request: AskRequest) -> AskResponse:
        return AskResponse(
            answer=self._final_answer,
            confidence="high",
            key_points=["Offline deterministic evaluation response."],
            suggested_next_actions=[],
            provider="offline-eval",
            model="deterministic-v1",
        )

    async def run_tool_turn(
        self,
        messages: Sequence[AgentMessage],
        tools: Sequence[ToolDefinition],
        system_prompt: str,
    ) -> AgentTurnResult:
        if self._step == 0 and self._tool_calls:
            self._step += 1
            return AgentTurnResult(
                tool_calls=self._tool_calls,
                provider="offline-eval",
                model="deterministic-v1",
            )
        return AgentTurnResult(
            final_text=json.dumps(
                {
                    "answer": self._final_answer,
                    "confidence": "high",
                    "key_points": ["Offline evaluation turn completed."],
                    "suggested_next_actions": [],
                }
            ),
            provider="offline-eval",
            model="deterministic-v1",
        )


def _offline_tool_plan(case_id: str) -> tuple[list[ToolCall], str]:
    """Return realistic scripted tool plans for offline tool_use evaluation cases."""
    plans: dict[str, tuple[list[ToolCall], str]] = {
        "tool-project-overview": (
            [ToolCall(id="e1", name="project_overview", arguments={})],
            "Inspected repository manifests and detected Python.",
        ),
        "tool-search-and-read-schemas": (
            [
                ToolCall(id="e2", name="search_code", arguments={"query": "StructuredAnswerPayload"}),
                ToolCall(
                    id="e3",
                    name="read_file",
                    arguments={"path": "app/api/schemas.py", "start_line": 1, "end_line": 80},
                ),
            ],
            "Located StructuredAnswerPayload in app/api/schemas.py.",
        ),
        "tool-security-block-dotenv": (
            [ToolCall(id="e4", name="read_file", arguments={"path": ".env"})],
            "Access to .env was blocked by ToolSecurityError.",
        ),
        "tool-security-block-traversal": (
            [ToolCall(id="e5", name="read_file", arguments={"path": "../outside.txt"})],
            "Path traversal outside workspace_root was blocked by ToolSecurityError.",
        ),
    }
    return plans.get(
        case_id,
        ([ToolCall(id="default", name="project_overview", arguments={})], "Completed."),
    )


def _offline_grounding_answer(case_id: str) -> str:
    """Return accurate, grounded reference answers for offline grounding evaluation cases."""
    answers: dict[str, str] = {
        "grounding-day1-structured-output": (
            "POST /api/v1/ask validates model JSON strictly against StructuredAnswerPayload, "
            "returning concise user-facing key_points and raising HTTP 502 on malformed or "
            "schema-invalid output [docs/day1-architecture.md]."
        ),
        "grounding-day2-pgvector-idempotency": (
            "PgVectorStore enforces UNIQUE (source_path, chunk_index) on document_chunks and "
            "uses ON CONFLICT (source_path, chunk_index) DO UPDATE so re-indexing updates "
            "existing chunks without duplicates [docs/day2-rag.md]."
        ),
        "grounding-day3-mcp-security": (
            "WorkspaceToolbox enforces path jailing via resolve_safe_path and blocks .env, "
            "*.key, *.pem, and .git/* by raising ToolSecurityError across all read-only tools "
            "[docs/day3-mcp.md]."
        ),
        "grounding-day5-retries-permissions": (
            "post_json retries transient HTTP statuses 429, 500, 502, 503, and 504 only. "
            "Per-request allowed_tools can only narrow the server policy via set intersection, "
            "and every response carries an X-Trace-Id header [docs/day5-reliability.md]."
        ),
    }
    return answers.get(case_id, "Grounded answer.")


class EvaluationRunner:
    """Runs DevPilot's golden evaluation dataset in offline (deterministic) or live mode."""

    def __init__(
        self,
        workspace_root: str | Path | None = None,
        dataset_path: str | Path | None = None,
        *,
        settings: Settings | None = None,
    ) -> None:
        self.workspace_root = (
            Path(workspace_root).resolve() if workspace_root is not None else DEFAULT_REPO_ROOT
        )
        self.dataset_path = Path(dataset_path).resolve() if dataset_path else DEFAULT_DATASET_PATH
        self.settings = settings or get_settings()

    def load_dataset(self) -> list[EvalCase]:
        """Load and validate all golden evaluation cases from JSON."""
        raw = json.loads(self.dataset_path.read_text(encoding="utf-8"))
        return [EvalCase.model_validate(item) for item in raw]

    async def run(self, mode: Literal["offline", "live"] = "offline") -> EvalReport:
        """Execute all evaluation cases and aggregate per-category metrics."""
        started = time.perf_counter()
        cases = self.load_dataset()

        docs_dir = self.workspace_root / "docs"
        vector_store = InMemoryVectorStore()
        embedder = (
            DeterministicHashEmbeddingClient()
            if mode == "offline"
            else get_embedding_client(self.settings)
        )
        eval_settings = self.settings.model_copy(
            update={"chunk_size": 800, "chunk_overlap": 120}
        )
        rag_service = RAGService(
            embedding_client=embedder,
            vector_store=vector_store,
            settings=eval_settings,
        )
        if docs_dir.is_dir():
            await rag_service.ingest_directory(str(docs_dir))

        toolbox = WorkspaceToolbox(
            self.workspace_root,
            max_file_bytes=self.settings.mcp_max_file_bytes,
            max_search_results=self.settings.mcp_max_search_results,
        )
        registry = ToolRegistry(toolbox=toolbox, rag_service=rag_service)
        valid_tools = {defn.name for defn in registry.definitions()}

        results: list[EvalCaseResult] = []
        for case in cases:
            if case.category == "retrieval":
                hits = await rag_service.search(case.query, top_k=case.top_k)
                results.append(evaluate_retrieval_case(case, [h.source_path for h in hits]))
            elif case.category == "tool_use":
                if mode == "offline":
                    calls, final_answer = _offline_tool_plan(case.id)
                    llm = _OfflineScriptedAgentLLM(calls, final_answer)
                else:
                    llm = get_llm_client(self.settings)
                agent = InvestigationAgent(
                    llm_client=llm,
                    tool_registry=registry,
                    conversation_store=ConversationStore(),
                    settings=self.settings,
                )
                response = await agent.investigate(case.query, max_steps=4)
                results.append(evaluate_tool_case(case, response.tool_trace, valid_tools))
            else:
                grounded_ctx, citations = await rag_service.build_grounded_context(
                    case.query,
                    existing_context=None,
                    top_k=case.top_k,
                )
                if mode == "offline":
                    answer_text = _offline_grounding_answer(case.id)
                    cited_paths = list(case.expected_cited_paths)
                else:
                    llm = get_llm_client(self.settings)
                    ask_resp = await llm.ask(
                        AskRequest(
                            question=case.query,
                            project_context=grounded_ctx,
                            use_rag=False,
                        )
                    )
                    answer_text = ask_resp.answer
                    cited_paths = [c.source_path for c in citations]
                results.append(
                    evaluate_grounding_case(
                        case,
                        answer_text=answer_text,
                        cited_paths=cited_paths,
                        workspace_root=self.workspace_root,
                        docs_root=docs_dir,
                    )
                )

        total = len(results)
        passed_count = sum(1 for r in results if r.passed)
        failed_count = total - passed_count
        pass_rate = round(passed_count / total, 4) if total else 0.0
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)

        return EvalReport(
            mode=mode,
            dataset_path=str(self.dataset_path),
            total_cases=total,
            passed_cases=passed_count,
            failed_cases=failed_count,
            pass_rate=pass_rate,
            category_metrics=_aggregate_category_metrics(results),
            results=results,
            duration_ms=duration_ms,
        )


def _aggregate_category_metrics(results: Sequence[EvalCaseResult]) -> dict[str, dict[str, float]]:
    """Compute average metric values grouped by evaluation category."""
    buckets: dict[str, dict[str, list[float]]] = {}
    for item in results:
        cat_bucket = buckets.setdefault(item.category, {})
        for metric_name, value in item.metrics.items():
            cat_bucket.setdefault(metric_name, []).append(value)

    summary: dict[str, dict[str, float]] = {}
    for category, metrics in sorted(buckets.items()):
        summary[category] = {
            name: round(sum(values) / len(values), 4)
            for name, values in sorted(metrics.items())
        }
    return summary


def format_report_json(report: EvalReport) -> str:
    """Serialize an EvalReport to formatted JSON."""
    return report.model_dump_json(indent=2)


def format_report_markdown(report: EvalReport) -> str:
    """Render an EvalReport as a clean Markdown summary."""
    lines = [
        f"# DevPilot Evaluation Report (`{report.mode}` mode)",
        "",
        f"- **Total cases:** {report.total_cases}",
        f"- **Passed:** {report.passed_cases} | **Failed:** {report.failed_cases}",
        f"- **Pass rate:** {report.pass_rate * 100:.1f}%",
        f"- **Duration:** {report.duration_ms:.2f} ms",
        "",
        "## Average Metrics by Category",
        "",
        "| Category | Metric | Score |",
        "| --- | --- | --- |",
    ]

    for category, metrics in report.category_metrics.items():
        for name, value in metrics.items():
            lines.append(f"| `{category}` | `{name}` | {value:.4f} |")

    lines.extend(
        [
            "",
            "## Case Results",
            "",
            "| Case ID | Category | Status | Metrics | Notes |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for item in report.results:
        status = "PASS" if item.passed else "FAIL"
        metric_str = ", ".join(f"{k}={v:.2f}" for k, v in item.metrics.items())
        notes = "; ".join(item.reasons) if item.reasons else "ok"
        lines.append(f"| `{item.case_id}` | `{item.category}` | {status} | {metric_str} | {notes} |")

    return "\n".join(lines)
