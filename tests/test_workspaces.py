"""Tests for WorkspaceManager, /api/v1/workspaces endpoints, and path-boundary security."""

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agents import get_tool_registry
from app.core.config import Settings, get_settings
from app.core.workspaces import WorkspaceManager, get_workspace_manager
from app.main import app


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient and always clear dependency overrides."""
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _build_projects_root(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create a base_dir with two sibling projects (alpha with .git, beta) and a .hidden dir."""
    base_dir = tmp_path / "projects"
    alpha = base_dir / "alpha"
    beta = base_dir / "beta"
    hidden = base_dir / ".hidden"

    (alpha / ".git").mkdir(parents=True)
    (alpha / "alpha.py").write_text("PROJECT = 'alpha'\n", encoding="utf-8")

    beta.mkdir(parents=True)
    (beta / "beta.py").write_text("PROJECT = 'beta'\n", encoding="utf-8")
    (beta / "package.json").write_text('{"name": "beta"}\n', encoding="utf-8")

    hidden.mkdir(parents=True)
    (hidden / "secret.txt").write_text("ignored\n", encoding="utf-8")
    return base_dir, alpha, beta


def test_list_workspaces_returns_sibling_projects_and_health_reports_active(
    client: TestClient,
    tmp_path: Path,
) -> None:
    """GET /api/v1/workspaces lists non-hidden sibling directories and GET /health shows active."""
    base_dir, alpha, _beta = _build_projects_root(tmp_path)
    manager = WorkspaceManager(initial_workspace=alpha, base_dir=base_dir)
    app.dependency_overrides[get_workspace_manager] = lambda: manager

    resp = client.get("/api/v1/workspaces")
    assert resp.status_code == 200
    body = resp.json()
    assert body["base_dir"] == str(base_dir.resolve())
    assert body["active_workspace"] == str(alpha.resolve())
    names = [item["name"] for item in body["workspaces"]]
    assert names == ["alpha", "beta"]
    assert body["workspaces"][0]["is_git_repo"] is True
    assert body["workspaces"][0]["active"] is True
    assert body["workspaces"][1]["is_git_repo"] is False
    assert body["workspaces"][1]["active"] is False

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["active_workspace"] == "alpha"


def test_select_workspace_switches_toolbox_dynamically(
    client: TestClient,
    tmp_path: Path,
) -> None:
    """POST /api/v1/workspaces/select switches active root so WorkspaceToolbox inspects new repo."""
    base_dir, alpha, beta = _build_projects_root(tmp_path)
    manager = WorkspaceManager(initial_workspace=alpha, base_dir=base_dir)
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        workspace_root=str(alpha),
        workspaces_base_dir=str(base_dir),
    )
    app.dependency_overrides[get_workspace_manager] = lambda: manager
    app.dependency_overrides[get_settings] = lambda: settings

    select_resp = client.post("/api/v1/workspaces/select", json={"workspace": "beta"})
    assert select_resp.status_code == 200
    body = select_resp.json()
    assert body["active_workspace"] == str(beta.resolve())
    assert any(item["name"] == "beta" and item["active"] for item in body["workspaces"])

    # Verify ToolRegistry / WorkspaceToolbox immediately inspects beta without restart
    registry = get_tool_registry(settings=settings, workspace_manager=manager, rag_service=None)
    overview = registry.toolbox.project_overview()
    listed = registry.toolbox.list_files()
    assert overview.workspace_name == "beta"
    assert "package.json" in overview.detected_manifests
    assert [entry.path for entry in listed.files] == ["beta.py", "package.json"]


def test_select_workspace_blocks_external_and_traversal_paths(
    client: TestClient,
    tmp_path: Path,
) -> None:
    """External paths, traversal, and base_dir itself are rejected with 403 and leave active unchanged."""
    base_dir, alpha, _beta = _build_projects_root(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()

    manager = WorkspaceManager(initial_workspace=alpha, base_dir=base_dir)
    app.dependency_overrides[get_workspace_manager] = lambda: manager

    for forbidden in ("../outside", str(outside), str(base_dir), str(Path(tmp_path.anchor))):
        resp = client.post("/api/v1/workspaces/select", json={"workspace": forbidden})
        assert resp.status_code == 403, f"Expected 403 for {forbidden}, got {resp.status_code}"
        assert resp.json()["error"] == "workspace_not_allowed"
        assert manager.active_workspace == alpha.resolve()

    missing = client.post("/api/v1/workspaces/select", json={"workspace": "nonexistent-project"})
    assert missing.status_code == 400
    assert missing.json()["error"] == "workspace_not_found"
    assert manager.active_workspace == alpha.resolve()
