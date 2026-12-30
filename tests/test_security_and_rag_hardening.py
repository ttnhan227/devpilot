"""Regression tests for DEVPILOT-FIX-01: P0 security and RAG isolation hardening."""

from collections.abc import Generator
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings, get_settings
from app.core.runtime_settings import RuntimeSettingsStore, get_runtime_settings_store
from app.core.workspaces import WorkspaceManager, get_workspace_manager
from app.main import app
from app.retrieval import InMemoryVectorStore, RAGService, get_rag_service
from app.retrieval.chunker import load_and_chunk_directory


@pytest.fixture()
def client() -> Generator[TestClient, None, None]:
    """Provide a TestClient and clean up dependency overrides after each test."""
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


class _CountingEmbedder:
    """Deterministic embedder that counts embed() calls for incremental-skip assertions."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def embed(self, text: str) -> list[float]:
        self.calls.append(text)
        lower = text.lower()
        return [
            1.0 if "alpha" in lower else 0.05,
            1.0 if "beta" in lower else 0.05,
            1.0 if "workspace_b" in lower else 0.05,
        ]


def _make_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "llm_provider": "gemini",
        "llm_api_key": "super-secret-env-key-9999",
        "llm_model": "gemini-2.5-flash",
        "chunk_size": 400,
        "chunk_overlap": 40,
        "rag_top_k": 4,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 1. SEC-01: Ingest path-jail, UNC block, forbidden extensions, size cap
# ---------------------------------------------------------------------------


def test_ingest_rejects_traversal_external_unc_and_forbidden_extensions(
    client: TestClient,
    tmp_path: Path,
) -> None:
    """POST /api/v1/ingest rejects traversal, external paths, UNC paths, and secret extensions."""
    workspace = tmp_path / "repo_a"
    workspace.mkdir()
    (workspace / "notes.md").write_text("# Safe doc\nhello\n", encoding="utf-8")
    (workspace / ".env").write_text("SECRET=should-never-be-ingested\n", encoding="utf-8")

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("outside secret", encoding="utf-8")

    manager = WorkspaceManager(initial_workspace=workspace, base_dir=tmp_path)
    embedder = _CountingEmbedder()
    store = InMemoryVectorStore()
    rag = RAGService(embedding_client=embedder, vector_store=store, settings=_make_settings())

    app.dependency_overrides[get_workspace_manager] = lambda: manager
    app.dependency_overrides[get_rag_service] = lambda: rag

    # Traversal outside workspace
    traversal = client.post("/api/v1/ingest", json={"directory": "../outside"})
    assert traversal.status_code == 403
    assert traversal.json()["error"] == "workspace_not_allowed"

    # External absolute path
    external = client.post("/api/v1/ingest", json={"directory": str(outside)})
    assert external.status_code == 403
    assert external.json()["error"] == "workspace_not_allowed"

    # UNC network path
    unc = client.post("/api/v1/ingest", json={"directory": r"\\fileserver\share\docs"})
    assert unc.status_code == 403
    assert unc.json()["error"] == "workspace_not_allowed"

    # Forbidden sensitive extensions even when explicitly requested
    for ext in [".env", ".pem", ".key"]:
        resp = client.post("/api/v1/ingest", json={"directory": ".", "extensions": [ext]})
        assert resp.status_code == 400
        assert "not allowed" in resp.json()["detail"].lower()


def test_chunker_skips_oversized_files_lockfiles_and_sensitive_files(tmp_path: Path) -> None:
    """Chunker enforces max_file_bytes cap, ignores lockfiles/build dirs, and skips .env."""
    (tmp_path / "ok.py").write_text("print('ok')\n", encoding="utf-8")
    (tmp_path / "huge.json").write_text("x" * 2048, encoding="utf-8")
    (tmp_path / "package-lock.json").write_text('{"lockfileVersion": 3}', encoding="utf-8")
    (tmp_path / ".env.local").write_text("TOKEN=123\n", encoding="utf-8")
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "bundle.js").write_text("console.log('bundle')\n", encoding="utf-8")

    result = load_and_chunk_directory(tmp_path, max_file_bytes=512)

    assert result.files_indexed == 1
    assert [c.source_path for c in result.chunks] == ["ok.py"]
    assert result.skipped_files >= 1


# ---------------------------------------------------------------------------
# 2. SEC-02: PUT /api/v1/settings SSRF validation & .env key exfiltration guard
# ---------------------------------------------------------------------------


def test_settings_rejects_ssrf_urls_and_clears_inherited_key_on_host_change(
    client: TestClient,
) -> None:
    """PUT /api/v1/settings blocks metadata/file/private URLs and clears inherited key on host swap."""
    base_settings = _make_settings(llm_api_key="live-env-secret-123456")
    runtime_store = RuntimeSettingsStore()

    app.dependency_overrides[get_settings] = lambda: runtime_store.apply_to(base_settings)
    app.dependency_overrides[get_runtime_settings_store] = lambda: runtime_store

    # Cloud metadata IP SSRF -> 400
    meta_resp = client.put(
        "/api/v1/settings",
        json={"llm_base_url": "http://169.254.169.254/latest/meta-data"},
    )
    assert meta_resp.status_code == 400
    assert meta_resp.json()["error"] == "invalid_base_url"

    # file:// scheme -> 400
    file_resp = client.put(
        "/api/v1/settings",
        json={"llm_base_url": "file:///etc/passwd"},
    )
    assert file_resp.status_code == 400
    assert file_resp.json()["error"] == "invalid_base_url"

    # Private RFC1918 IP -> 400
    private_resp = client.put(
        "/api/v1/settings",
        json={"llm_base_url": "https://10.0.0.10/v1"},
    )
    assert private_resp.status_code == 400
    assert private_resp.json()["error"] == "invalid_base_url"

    # Changing llm_base_url to a different public host without supplying a new key clears .env key
    swap_resp = client.put(
        "/api/v1/settings",
        json={"llm_base_url": "https://api.example.com/v1"},
    )
    assert swap_resp.status_code == 200
    body = swap_resp.json()
    assert body["llm_base_url"] == "https://api.example.com/v1"
    assert body["has_api_key"] is False
    assert body["api_key_masked"] is None
    assert "live-env-secret-123456" not in swap_resp.text


# ---------------------------------------------------------------------------
# 3. SEC-03: Origin check on mutating routes & TrustedHostMiddleware
# ---------------------------------------------------------------------------


def test_foreign_origin_blocked_on_mutating_endpoint_and_local_origin_allowed(
    client: TestClient,
) -> None:
    """Mutating /api/v1/* endpoints reject foreign Origin headers with 403."""
    base_settings = _make_settings()
    runtime_store = RuntimeSettingsStore()
    app.dependency_overrides[get_settings] = lambda: runtime_store.apply_to(base_settings)
    app.dependency_overrides[get_runtime_settings_store] = lambda: runtime_store

    evil_resp = client.put(
        "/api/v1/settings",
        json={"agent_max_steps": 4},
        headers={"Origin": "https://evil.example"},
    )
    assert evil_resp.status_code == 403
    assert evil_resp.json()["error"] == "origin_not_allowed"

    local_resp = client.put(
        "/api/v1/settings",
        json={"agent_max_steps": 4},
        headers={"Origin": "http://127.0.0.1:8000"},
    )
    assert local_resp.status_code == 200
    assert local_resp.json()["agent_max_steps"] == 4

    bad_host_resp = client.get("/health", headers={"Host": "evil.example"})
    assert bad_host_resp.status_code == 400


# ---------------------------------------------------------------------------
# 4. RAG-01: Workspace isolation across switched repositories
# ---------------------------------------------------------------------------


def test_rag_workspace_isolation_prevents_cross_repo_leakage(
    client: TestClient,
    tmp_path: Path,
) -> None:
    """Ingesting Workspace A and switching to Workspace B keeps vector search strictly isolated."""
    ws_a = tmp_path / "repo_a"
    ws_b = tmp_path / "repo_b"
    ws_a.mkdir()
    ws_b.mkdir()
    (ws_a / "README.md").write_text("# Repo A\nalpha unique architecture doc\n", encoding="utf-8")
    (ws_b / "README.md").write_text("# Repo B\nworkspace_b isolated notes\n", encoding="utf-8")

    manager = WorkspaceManager(initial_workspace=ws_a, base_dir=tmp_path)
    embedder = _CountingEmbedder()
    store = InMemoryVectorStore()
    rag = RAGService(embedding_client=embedder, vector_store=store, settings=_make_settings())

    app.dependency_overrides[get_workspace_manager] = lambda: manager
    app.dependency_overrides[get_rag_service] = lambda: rag

    # Ingest Repo A
    resp_a = client.post("/api/v1/ingest", json={"directory": "."})
    assert resp_a.status_code == 200

    # Switch to Repo B and search before ingesting Repo B -> 0 results (no Repo A leakage)
    switch_resp = client.post("/api/v1/workspaces/select", json={"workspace": "repo_b"})
    assert switch_resp.status_code == 200

    empty_b = client.post("/api/v1/search", json={"query": "alpha architecture", "top_k": 4})
    assert empty_b.status_code == 200
    assert empty_b.json()["results"] == []

    # Ingest Repo B and verify only Repo B content is returned
    resp_b = client.post("/api/v1/ingest", json={"directory": "."})
    assert resp_b.status_code == 200

    search_b = client.post("/api/v1/search", json={"query": "workspace_b notes", "top_k": 4})
    assert search_b.status_code == 200
    results_b = search_b.json()["results"]
    assert len(results_b) == 1
    assert "workspace_b isolated notes" in results_b[0]["content"]
    assert "alpha unique" not in results_b[0]["content"]


# ---------------------------------------------------------------------------
# 5. RAG-02: Stale-vector pruning & incremental content_hash skip
# ---------------------------------------------------------------------------


def test_rag_stale_vector_pruning_and_incremental_hash_skip(
    client: TestClient,
    tmp_path: Path,
) -> None:
    """Re-ingesting skips unchanged chunks (0 embed calls) and prunes deleted files."""
    workspace = tmp_path / "repo_inc"
    workspace.mkdir()
    alpha = workspace / "alpha.py"
    beta = workspace / "beta.py"
    alpha.write_text("def alpha():\n    return 'alpha stable'\n", encoding="utf-8")
    beta.write_text("def beta():\n    return 'beta temporary'\n", encoding="utf-8")

    manager = WorkspaceManager(initial_workspace=workspace, base_dir=tmp_path)
    embedder = _CountingEmbedder()
    store = InMemoryVectorStore()
    rag = RAGService(embedding_client=embedder, vector_store=store, settings=_make_settings())

    app.dependency_overrides[get_workspace_manager] = lambda: manager
    app.dependency_overrides[get_rag_service] = lambda: rag

    # First ingest embeds both alpha.py and beta.py
    first = client.post("/api/v1/ingest", json={"directory": "."})
    assert first.status_code == 200
    assert len(embedder.calls) == 2

    # Second ingest with no file changes -> 0 embed calls!
    embedder.calls.clear()
    second = client.post("/api/v1/ingest", json={"directory": "."})
    assert second.status_code == 200
    assert len(embedder.calls) == 0

    # Delete beta.py and re-ingest -> alpha.py still skipped (0 embed calls), beta.py pruned!
    beta.unlink()
    third = client.post("/api/v1/ingest", json={"directory": "."})
    assert third.status_code == 200
    assert len(embedder.calls) == 0

    search_after = client.post("/api/v1/search", json={"query": "beta temporary", "top_k": 5})
    assert search_after.status_code == 200
    returned_paths = [item["source_path"] for item in search_after.json()["results"]]
    after_delete_beta_still_in_store = "beta.py" in returned_paths
    assert after_delete_beta_still_in_store is False
    assert "alpha.py" in returned_paths
