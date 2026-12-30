"""Day 2 pytest suite: chunker, embeddings, vector stores, and end-to-end RAG API."""

import json
import os
from collections.abc import Generator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api.schemas import AskRequest, AskResponse
from app.core.config import Settings
from app.core.workspaces import WorkspaceManager, get_workspace_manager
from app.main import app
from app.retrieval import (
    DocumentChunk,
    EmbeddedChunk,
    GeminiEmbeddingClient,
    InMemoryVectorStore,
    OpenAICompatibleEmbeddingClient,
    PgVectorStore,
    RAGService,
    chunk_text,
    compute_content_hash,
    cosine_similarity,
    format_pgvector,
    get_embedding_client,
    get_rag_service,
    load_and_chunk_directory,
)
from app.services import LLMConfigurationError, LLMResponseFormatError, get_llm_client


def _make_settings(**overrides: object) -> Settings:
    """Create isolated Settings without reading any local .env file."""
    defaults: dict[str, object] = {
        "llm_provider": "gemini",
        "llm_api_key": "test-api-key",
        "llm_model": "gemini-2.5-flash",
        "llm_timeout_seconds": 10.0,
        "embedding_dimensions": 3,
        "chunk_size": 120,
        "chunk_overlap": 30,
        "rag_top_k": 4,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)  # type: ignore[arg-type]


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient and always clear dependency overrides."""
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# 1. Chunker tests
# ---------------------------------------------------------------------------


def test_chunk_text_preserves_line_numbers_overlap_and_hash() -> None:
    """Chunking tracks 1-based line spans, overlaps trailing lines, and hashes deterministically."""
    lines = [f"Line {i}: concise sample content" for i in range(1, 13)]
    text = "\n".join(lines)

    first = chunk_text("docs/sample.md", text, chunk_size=90, chunk_overlap=35)
    second = chunk_text("docs/sample.md", text, chunk_size=90, chunk_overlap=35)

    assert len(first) >= 3
    assert first == second
    assert first[0].start_line == 1
    assert first[-1].end_line == 12

    for idx, chunk in enumerate(first):
        assert chunk.source_path == "docs/sample.md"
        assert chunk.chunk_index == idx
        expected_lines = lines[chunk.start_line - 1 : chunk.end_line]
        assert chunk.content == "\n".join(expected_lines)
        assert chunk.content_hash == compute_content_hash(chunk.content)

    # Confirm adjacent chunks share overlapping lines and advance strictly forward.
    for prev_chunk, next_chunk in zip(first, first[1:]):
        assert next_chunk.start_line > prev_chunk.start_line
        assert next_chunk.start_line <= prev_chunk.end_line


def test_load_and_chunk_directory_ignores_vcs_venv_and_binary(tmp_path: Path) -> None:
    """Directory loader skips .git/.venv/binary/unsupported files and keeps POSIX paths."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "guide.md").write_text("# Guide\nUse pgvector cosine distance.", encoding="utf-8")
    (tmp_path / "app.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    (tmp_path / "corrupt.md").write_bytes(b"\x00binary-bytes")

    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    (git_dir / "config.txt").write_text("ignored git metadata", encoding="utf-8")

    venv_dir = tmp_path / ".venv"
    venv_dir.mkdir()
    (venv_dir / "ignored.py").write_text("x = 1\n", encoding="utf-8")

    result = load_and_chunk_directory(tmp_path, chunk_size=200, chunk_overlap=20)

    assert result.files_indexed == 2
    assert result.skipped_files == 1  # corrupt.md has supported extension but NUL bytes
    paths = {chunk.source_path for chunk in result.chunks}
    assert paths == {"app.py", "docs/guide.md"}


def test_load_and_chunk_directory_filters_extensions_and_rejects_missing(tmp_path: Path) -> None:
    """Extension filtering restricts indexed files and missing directories raise ValueError."""
    (tmp_path / "notes.md").write_text("markdown note", encoding="utf-8")
    (tmp_path / "script.py").write_text("print('ok')", encoding="utf-8")

    result = load_and_chunk_directory(tmp_path, extensions=["md"])
    assert result.files_indexed == 1
    assert [c.source_path for c in result.chunks] == ["notes.md"]

    with pytest.raises(ValueError, match="does not exist"):
        load_and_chunk_directory(tmp_path / "missing-dir")


# ---------------------------------------------------------------------------
# 2. Embeddings client tests
# ---------------------------------------------------------------------------


def test_get_embedding_client_selects_expected_provider() -> None:
    """get_embedding_client resolves Gemini and OpenAI-compatible implementations."""
    assert isinstance(get_embedding_client(_make_settings(llm_provider="gemini")), GeminiEmbeddingClient)
    assert isinstance(
        get_embedding_client(_make_settings(llm_provider="openai")),
        OpenAICompatibleEmbeddingClient,
    )
    assert isinstance(
        get_embedding_client(_make_settings(llm_provider="openai-compatible")),
        OpenAICompatibleEmbeddingClient,
    )


@pytest.mark.asyncio
async def test_gemini_embedding_client_happy_path_and_errors() -> None:
    """GeminiEmbeddingClient calls :embedContent with outputDimensionality and validates output."""
    captured: dict[str, Any] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(status_code=200, json={"embedding": {"values": [0.1, 0.2, 0.3]}})

    settings = _make_settings(
        llm_provider="gemini",
        llm_api_key="gem-embed-key",
        embedding_dimensions=3,
    )
    embedder = GeminiEmbeddingClient(settings=settings, transport=httpx.MockTransport(handler))
    vector = await embedder.embed("pgvector cosine search")

    assert vector == [0.1, 0.2, 0.3]
    assert captured["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-embedding-001:embedContent"
    )
    assert captured["headers"]["x-goog-api-key"] == "gem-embed-key"
    assert captured["body"]["outputDimensionality"] == 3

    missing_key_client = GeminiEmbeddingClient(
        settings=_make_settings(llm_api_key=None),
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(LLMConfigurationError):
        await missing_key_client.embed("hello")

    async def bad_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=200, json={"embedding": {"values": ["not-a-float"]}})

    bad_client = GeminiEmbeddingClient(
        settings=settings,
        transport=httpx.MockTransport(bad_handler),
    )
    with pytest.raises(LLMResponseFormatError):
        await bad_client.embed("hello")


@pytest.mark.asyncio
async def test_openai_compatible_embedding_client_happy_path_and_malformed() -> None:
    """OpenAICompatibleEmbeddingClient calls /embeddings and rejects malformed payloads."""
    captured: dict[str, Any] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(status_code=200, json={"data": [{"embedding": [1.0, 0.0, -1.0]}]})

    settings = _make_settings(
        llm_provider="openai-compatible",
        llm_api_key="oa-embed-key",
        embedding_dimensions=3,
    )
    embedder = OpenAICompatibleEmbeddingClient(
        settings=settings,
        transport=httpx.MockTransport(handler),
    )
    vector = await embedder.embed("chunk text")

    assert vector == [1.0, 0.0, -1.0]
    assert captured["url"] == "https://api.openai.com/v1/embeddings"
    assert captured["headers"]["authorization"] == "Bearer oa-embed-key"
    assert captured["body"]["model"] == "text-embedding-3-small"
    assert captured["body"]["dimensions"] == 3

    async def missing_data_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=200, json={"data": []})

    bad_client = OpenAICompatibleEmbeddingClient(
        settings=settings,
        transport=httpx.MockTransport(missing_data_handler),
    )
    with pytest.raises(LLMResponseFormatError):
        await bad_client.embed("chunk text")


# ---------------------------------------------------------------------------
# 3. InMemoryVectorStore tests
# ---------------------------------------------------------------------------


def test_in_memory_vector_store_idempotent_upsert_and_cosine_ranking() -> None:
    """Upserts replace matching (source_path, chunk_index) and search ranks by cosine similarity."""
    store = InMemoryVectorStore()
    store.ensure_schema()

    chunk_a = DocumentChunk("a.md", 0, 1, 2, "old content", compute_content_hash("old content"))
    chunk_a_updated = DocumentChunk("a.md", 0, 1, 3, "new content", compute_content_hash("new content"))
    chunk_b = DocumentChunk("b.md", 0, 1, 4, "orthogonal", compute_content_hash("orthogonal"))
    chunk_c = DocumentChunk("c.md", 0, 5, 8, "diagonal", compute_content_hash("diagonal"))

    store.upsert_chunks(
        [
            EmbeddedChunk(chunk=chunk_a, embedding=[1.0, 0.0, 0.0]),
            EmbeddedChunk(chunk=chunk_b, embedding=[0.0, 1.0, 0.0]),
            EmbeddedChunk(chunk=chunk_c, embedding=[0.7, 0.7, 0.0]),
        ]
    )
    # Re-upsert a.md chunk 0 with updated text and same vector.
    store.upsert_chunks([EmbeddedChunk(chunk=chunk_a_updated, embedding=[1.0, 0.0, 0.0])])

    results = store.search([1.0, 0.0, 0.0], top_k=2)

    assert len(results) == 2
    assert results[0].source_path == "a.md"
    assert results[0].content == "new content"
    assert results[0].end_line == 3
    assert results[0].score == pytest.approx(1.0)
    assert results[1].source_path == "c.md"
    assert results[1].score == pytest.approx(cosine_similarity([1.0, 0.0, 0.0], [0.7, 0.7, 0.0]))


# ---------------------------------------------------------------------------
# 4. PgVectorStore tests (mocked unit + optional live Postgres)
# ---------------------------------------------------------------------------


class _FakeCursor:
    def __init__(self, executed: list[tuple[str, Any]], rows: list[tuple[Any, ...]]) -> None:
        self._executed = executed
        self._rows = rows

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self._executed.append((sql, params))

    def executemany(self, sql: str, seq_of_params: list[tuple[Any, ...]]) -> None:
        self._executed.append((sql, list(seq_of_params)))

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows


class _FakeConnection:
    def __init__(self, executed: list[tuple[str, Any]], rows: list[tuple[Any, ...]]) -> None:
        self._executed = executed
        self._rows = rows
        self.committed = False

    def __enter__(self) -> "_FakeConnection":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self._executed, self._rows)

    def commit(self) -> None:
        self.committed = True


def test_pgvector_store_sql_upsert_and_search_mocked() -> None:
    """PgVectorStore emits valid pgvector extension, ON CONFLICT upsert, and <=> search SQL."""
    executed: list[tuple[str, Any]] = []
    rows = [("docs/rag.md", 0, 1, 5, "cosine distance", 0.95)]

    def fake_connect(_dsn: str) -> _FakeConnection:
        return _FakeConnection(executed, rows)

    store = PgVectorStore(
        database_url="postgresql://devpilot:devpilot@localhost:5433/devpilot",
        dimensions=3,
        connection_factory=fake_connect,
    )
    store.ensure_schema()

    chunk = DocumentChunk("docs/rag.md", 0, 1, 5, "cosine distance", compute_content_hash("cosine distance"))
    count = store.upsert_chunks([EmbeddedChunk(chunk=chunk, embedding=[0.2, 0.4, 0.6])])
    results = store.search([0.2, 0.4, 0.6], top_k=3)

    assert count == 1
    assert format_pgvector([0.2, 0.4, 0.6]) == "[0.2,0.4,0.6]"

    # ensure_schema statements
    assert "CREATE EXTENSION IF NOT EXISTS vector" in executed[0][0]
    assert "embedding vector(3) NOT NULL" in executed[1][0]
    assert "UNIQUE (workspace_id, source_path, chunk_index)" in executed[1][0]
    assert "ADD COLUMN IF NOT EXISTS workspace_id" in executed[2][0]

    # upsert statement
    upsert_sql, upsert_params = executed[3]
    assert "ON CONFLICT (workspace_id, source_path, chunk_index) DO UPDATE" in upsert_sql
    assert upsert_params[0][0] == "default"
    assert upsert_params[0][-1] == "[0.2,0.4,0.6]"

    # search statement
    search_sql, search_params = executed[4]
    assert "1 - (embedding <=> %s::vector) AS score" in search_sql
    assert "WHERE workspace_id = %s" in search_sql
    assert "ORDER BY embedding <=> %s::vector" in search_sql
    assert search_params == ("[0.2,0.4,0.6]", "default", "[0.2,0.4,0.6]", 3)

    assert len(results) == 1
    assert results[0].source_path == "docs/rag.md"
    assert results[0].score == pytest.approx(0.95)


@pytest.mark.skipif(
    not os.getenv("DEVPILOT_TEST_DATABASE_URL"),
    reason="DEVPILOT_TEST_DATABASE_URL not set",
)
def test_pgvector_store_live_postgres_integration() -> None:
    """Optional live PostgreSQL pgvector round-trip test."""
    dsn = os.environ["DEVPILOT_TEST_DATABASE_URL"]
    store = PgVectorStore(database_url=dsn, dimensions=3)
    store.ensure_schema()

    chunk = DocumentChunk("live.md", 0, 1, 2, "live pgvector check", compute_content_hash("live pgvector check"))
    store.upsert_chunks([EmbeddedChunk(chunk=chunk, embedding=[1.0, 0.0, 0.0])])
    hits = store.search([1.0, 0.0, 0.0], top_k=1)

    assert hits
    assert hits[0].source_path == "live.md"
    assert hits[0].score == pytest.approx(1.0, abs=1e-4)


# ---------------------------------------------------------------------------
# 5. End-to-end FastAPI RAG endpoint tests
# ---------------------------------------------------------------------------


class _DeterministicFakeEmbedder:
    """Tiny keyword-based embedder so RAG ranking tests are 100% deterministic."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def embed(self, text: str) -> list[float]:
        self.calls.append(text)
        lower = text.lower()
        return [
            1.0 if ("pgvector" in lower or "cosine" in lower) else 0.01,
            1.0 if ("fastapi" in lower or "pydantic" in lower) else 0.01,
            1.0 if ("docker" in lower or "port" in lower) else 0.01,
        ]


class _CapturingLLMClient:
    """Captures the enriched AskRequest sent to LLMClient.ask()."""

    def __init__(self) -> None:
        self.requests: list[AskRequest] = []

    async def ask(self, request: AskRequest) -> AskResponse:
        self.requests.append(request)
        return AskResponse(
            answer="pgvector computes cosine distance with <=>.",
            confidence="high",
            key_points=["1 - (embedding <=> query) yields cosine similarity."],
            suggested_next_actions=["Run docker compose up -d to test locally."],
            provider="gemini",
            model="gemini-2.5-flash",
        )


def test_rag_ingest_search_and_grounded_ask_end_to_end(
    client: TestClient,
    tmp_path: Path,
) -> None:
    """End-to-end /ingest -> /search -> /ask (use_rag=True & use_rag=False)."""
    (tmp_path / "rag.md").write_text(
        "# RAG Notes\npgvector uses the <=> operator for cosine distance.\n",
        encoding="utf-8",
    )
    (tmp_path / "api.py").write_text(
        "# FastAPI uses Pydantic v2 schemas for validation.\n",
        encoding="utf-8",
    )
    (tmp_path / "binary.md").write_bytes(b"\x00\x01\x02")
    ignored = tmp_path / ".git"
    ignored.mkdir()
    (ignored / "ignored.md").write_text("pgvector ignored file", encoding="utf-8")

    embedder = _DeterministicFakeEmbedder()
    store = InMemoryVectorStore()
    settings = _make_settings()
    rag_service = RAGService(embedding_client=embedder, vector_store=store, settings=settings)
    llm_client = _CapturingLLMClient()

    workspace_manager = WorkspaceManager(initial_workspace=tmp_path, base_dir=tmp_path.parent)
    app.dependency_overrides[get_workspace_manager] = lambda: workspace_manager
    app.dependency_overrides[get_rag_service] = lambda: rag_service
    app.dependency_overrides[get_llm_client] = lambda: llm_client

    # Ingest directory
    ingest_resp = client.post("/api/v1/ingest", json={"directory": "."})
    assert ingest_resp.status_code == 200
    assert ingest_resp.json() == {
        "files_indexed": 2,
        "chunks_indexed": 2,
        "skipped_files": 1,
    }

    # Missing directory -> 400
    bad_ingest = client.post("/api/v1/ingest", json={"directory": str(tmp_path / "nope")})
    assert bad_ingest.status_code == 400

    # Semantic search
    search_resp = client.post(
        "/api/v1/search",
        json={"query": "How does pgvector cosine search work?", "top_k": 1},
    )
    assert search_resp.status_code == 200
    search_body = search_resp.json()
    assert len(search_body["results"]) == 1
    top_hit = search_body["results"][0]
    assert top_hit["source_path"] == "rag.md"
    assert top_hit["start_line"] == 1
    assert top_hit["end_line"] == 2
    assert "pgvector" in top_hit["content"]

    # Grounded ask with use_rag=True
    ask_rag_resp = client.post(
        "/api/v1/ask",
        json={
            "question": "Explain pgvector cosine distance.",
            "project_context": "DevPilot Day 2",
            "use_rag": True,
            "top_k": 1,
        },
    )
    assert ask_rag_resp.status_code == 200
    ask_rag_body = ask_rag_resp.json()
    assert len(ask_rag_body["citations"]) == 1
    assert ask_rag_body["citations"][0]["source_path"] == "rag.md"
    assert ask_rag_body["citations"][0]["start_line"] == 1
    assert ask_rag_body["citations"][0]["end_line"] == 2
    injected_context = llm_client.requests[-1].project_context or ""
    assert "DevPilot Day 2" in injected_context
    assert "[rag.md:1-2]" in injected_context

    # Backwards-compatible Day 1 ask with use_rag=False skips embeddings & returns [] citations
    calls_before = len(embedder.calls)
    ask_plain_resp = client.post(
        "/api/v1/ask",
        json={"question": "Plain Day 1 question.", "use_rag": False},
    )
    assert ask_plain_resp.status_code == 200
    assert ask_plain_resp.json()["citations"] == []
    assert len(embedder.calls) == calls_before


def test_openapi_schema_includes_day2_rag_routes(client: TestClient) -> None:
    """OpenAPI schema exposes /health, /api/v1/ask, /api/v1/ingest, and /api/v1/search."""
    response = client.get("/openapi.json")

    assert response.status_code == 200
    paths = response.json()["paths"]
    assert "/health" in paths
    assert "/api/v1/ask" in paths
    assert "/api/v1/ingest" in paths
    assert "/api/v1/search" in paths
