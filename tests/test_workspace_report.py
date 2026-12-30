"""Tests for GET /api/v1/workspaces/report and GET /api/v1/workspaces/file."""

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.core.workspaces import WorkspaceManager, get_workspace_manager
from app.main import app


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient and always clear dependency overrides."""
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _build_fixture_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "sample-app"
    (repo / ".git").mkdir(parents=True)
    (repo / ".github" / "workflows").mkdir(parents=True)
    (repo / "src").mkdir()
    (repo / "tests").mkdir()

    (repo / ".git" / "HEAD").write_text("ref: refs/heads/develop\n", encoding="utf-8")
    (repo / "README.md").write_text(
        "# Sample App\n\n![badge](https://example.com/b.svg)\n\n"
        "**Sample App** is a fast API service built for deterministic workspace scanning.\n",
        encoding="utf-8",
    )
    (repo / "requirements.txt").write_text("fastapi>=0.115\npytest>=8.3\nmcp>=1.2\n", encoding="utf-8")
    (repo / "docker-compose.yml").write_text("services:\n  db:\n    image: pgvector/pgvector:pg16\n", encoding="utf-8")
    (repo / ".github" / "workflows" / "ci.yml").write_text("name: CI\n", encoding="utf-8")
    (repo / ".env").write_text("LLM_API_KEY=secret-do-not-expose\n", encoding="utf-8")

    # Large file (> 400 lines) with TODO/FIXME markers
    large_lines = [f"x_{i} = {i}" for i in range(1, 415)]
    large_lines[10] = "# TODO: split this module"
    large_lines[20] = "# FIXME: handle edge case"
    (repo / "src" / "big_module.py").write_text("\n".join(large_lines) + "\n", encoding="utf-8")
    (repo / "tests" / "test_big.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    return repo


def test_workspace_report_detects_stack_findings_and_prompts(
    client: TestClient,
    tmp_path: Path,
) -> None:
    """GET /api/v1/workspaces/report surfaces real stack, README summary, large files, and TODOs."""
    repo = _build_fixture_repo(tmp_path)
    manager = WorkspaceManager(initial_workspace=repo, base_dir=tmp_path)
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        workspace_root=str(repo),
        workspaces_base_dir=str(tmp_path),
        llm_provider="gemini",
        llm_model="gemini-2.5-flash",
        llm_api_key=None,
    )
    app.dependency_overrides[get_workspace_manager] = lambda: manager
    app.dependency_overrides[get_settings] = lambda: settings

    resp = client.get("/api/v1/workspaces/report")
    assert resp.status_code == 200
    body = resp.json()

    assert body["workspace_name"] == "sample-app"
    assert body["git_branch"] == "develop"
    assert "deterministic workspace scanning" in body["summary"]
    assert "Python" in body["technologies"]
    assert "FastAPI" in body["technologies"]
    assert "PostgreSQL / pgvector" in body["technologies"]
    assert "MCP" in body["technologies"]
    assert "GitHub Actions" in body["integrations"]
    assert "Docker" in body["integrations"]
    assert "Pytest" in body["integrations"]

    assert body["stats"]["source_files"] == 1
    assert body["stats"]["test_files"] == 1
    assert body["stats"]["doc_files"] == 1

    titles = [f["title"] for f in body["findings"]]
    assert any("Large source file (414 lines)" in t for t in titles)
    assert any("TODO/FIXME hotspot (2 markers)" in t for t in titles)
    assert len(body["suggested_prompts"]) == 4
    assert any("src/big_module.py" in p for p in body["suggested_prompts"])
    assert any(item["path"] == "README.md" for item in body["key_files"])
    assert body["runtime"]["api_key_configured"] is False


def test_workspace_file_reads_allowed_and_blocks_secrets_and_traversal(
    client: TestClient,
    tmp_path: Path,
) -> None:
    """GET /api/v1/workspaces/file returns numbered lines for safe files and 403 for .env/traversal."""
    (tmp_path / "outside.txt").write_text("external secret", encoding="utf-8")
    repo = _build_fixture_repo(tmp_path)
    manager = WorkspaceManager(initial_workspace=repo, base_dir=tmp_path)
    app.dependency_overrides[get_workspace_manager] = lambda: manager

    ok_resp = client.get(
        "/api/v1/workspaces/file",
        params={"path": "README.md", "start_line": 1, "end_line": 5},
    )
    assert ok_resp.status_code == 200
    data = ok_resp.json()
    assert data["path"] == "README.md"
    assert data["lines"][0]["line_number"] == 1
    assert "# Sample App" in data["content"]

    env_resp = client.get("/api/v1/workspaces/file", params={"path": ".env"})
    assert env_resp.status_code == 403

    escape_resp = client.get("/api/v1/workspaces/file", params={"path": "../outside.txt"})
    assert escape_resp.status_code == 403
