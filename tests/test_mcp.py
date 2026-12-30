"""Day 3 pytest suite: WorkspaceToolbox, path-jail security, and FastMCP server protocol."""

import json
import os
from pathlib import Path
from typing import Any

import pytest

from app.mcp import ToolSecurityError, WorkspaceToolbox, create_mcp_server


def _build_sample_workspace(root: Path) -> Path:
    """Create a small realistic workspace fixture inside tmp_path."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "src").mkdir()
    (root / "docs").mkdir()
    (root / ".git").mkdir()
    (root / ".venv").mkdir()
    (root / "node_modules").mkdir()

    (root / "requirements.txt").write_text("fastapi>=0.115\n", encoding="utf-8")
    (root / "docker-compose.yml").write_text("services:\n  postgres:\n", encoding="utf-8")
    (root / ".env").write_text("LLM_API_KEY=super-secret-value\n", encoding="utf-8")
    (root / ".env.local").write_text("SECRET_TOKEN=hidden\n", encoding="utf-8")
    (root / ".env.example").write_text("LLM_API_KEY=your-api-key-here\n", encoding="utf-8")
    (root / "private.key").write_text("-----BEGIN PRIVATE KEY-----\n", encoding="utf-8")
    (root / "cert.pem").write_text("-----BEGIN CERTIFICATE-----\n", encoding="utf-8")
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (root / ".git" / "config").write_text("[core]\n\trepositoryformatversion = 0\n", encoding="utf-8")
    (root / ".venv" / "ignored.py").write_text("needle = 'should not match'\n", encoding="utf-8")
    (root / "node_modules" / "pkg.js").write_text("needle = 'should not match'\n", encoding="utf-8")

    (root / "src" / "main.py").write_text(
        "\n".join(
            [
                "def alpha():",
                "    return 'DevPilot needle'",
                "def beta():",
                "    return 'NEEDLE upper'",
                "def gamma():",
                "    return 'needle lower'",
                "def delta():",
                "    return 'done'",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "docs" / "notes.md").write_text(
        "# Notes\nSearch finds needle inside markdown too.\n",
        encoding="utf-8",
    )
    (root / "binary.dat").write_bytes(b"\x00\x01\x02\x03")
    return root


def _extract_tool_json(call_result: Any) -> dict[str, Any]:
    """Normalize FastMCP call_tool return values across MCP SDK minor versions."""
    if isinstance(call_result, tuple):
        # FastMCP >= 1.x may return (list[Content], structured_dict)
        if len(call_result) == 2 and isinstance(call_result[1], dict):
            return call_result[1]
        content_blocks = call_result[0]
    else:
        content_blocks = call_result

    assert content_blocks, "Expected non-empty MCP tool response"
    first = content_blocks[0]
    text = first.text if hasattr(first, "text") else str(first)
    return json.loads(text)


# ---------------------------------------------------------------------------
# 1. Read-only tool tests
# ---------------------------------------------------------------------------


def test_list_files_filters_ignored_sensitive_and_matches_pattern(tmp_path: Path) -> None:
    """list_files hides ignored dirs and secrets while keeping .env.example and matching globs."""
    root = _build_sample_workspace(tmp_path / "repo")
    toolbox = WorkspaceToolbox(root)

    all_files = toolbox.list_files()
    paths = [entry.path for entry in all_files.files]

    assert ".env.example" in paths
    assert "src/main.py" in paths
    assert "docs/notes.md" in paths
    assert ".env" not in paths
    assert ".env.local" not in paths
    assert "private.key" not in paths
    assert "cert.pem" not in paths
    assert ".git/HEAD" not in paths
    assert ".git/config" not in paths
    assert ".venv/ignored.py" not in paths
    assert "node_modules/pkg.js" not in paths
    assert all_files.total_files == len(paths)

    py_only = toolbox.list_files(pattern="*.py")
    assert [entry.path for entry in py_only.files] == ["src/main.py"]


def test_read_file_line_slicing_and_truncation(tmp_path: Path) -> None:
    """read_file returns exact numbered slices and flags line/byte truncation cleanly."""
    root = _build_sample_workspace(tmp_path / "repo")
    toolbox = WorkspaceToolbox(root, max_file_bytes=64)

    sliced = toolbox.read_file("src/main.py", start_line=2, end_line=3)
    assert sliced.path == "src/main.py"
    assert sliced.start_line == 2
    assert sliced.end_line == 3
    assert sliced.truncated is True
    assert [line.line_number for line in sliced.lines] == [2, 3]
    assert "DevPilot needle" in sliced.lines[0].text

    # Reject spans larger than 300 lines and binary files
    with pytest.raises(ValueError, match="maximum of 300"):
        toolbox.read_file("src/main.py", start_line=1, end_line=400)
    with pytest.raises(ValueError, match="binary"):
        toolbox.read_file("binary.dat")

    # Byte truncation test
    (root / "large.txt").write_text("x" * 200, encoding="utf-8")
    large = toolbox.read_file("large.txt", start_line=1, end_line=10)
    assert large.truncated is True


def test_search_code_matches_case_glob_and_truncates(tmp_path: Path) -> None:
    """search_code respects case sensitivity, file_glob, secret exclusion, and result caps."""
    root = _build_sample_workspace(tmp_path / "repo")
    toolbox = WorkspaceToolbox(root, max_search_results=2)

    ci_result = toolbox.search_code("needle")
    assert ci_result.total_matches == 2
    assert ci_result.truncated is True
    assert all(".env" not in m.path and ".venv" not in m.path for m in ci_result.matches)

    cs_result = toolbox.search_code("NEEDLE", case_sensitive=True)
    assert cs_result.total_matches == 1
    assert cs_result.truncated is False
    assert cs_result.matches[0].path == "src/main.py"
    assert cs_result.matches[0].line_number == 4

    md_result = toolbox.search_code("needle", file_glob="*.md")
    assert md_result.total_matches == 1
    assert md_result.matches[0].path == "docs/notes.md"

    secret_check = toolbox.search_code("super-secret-value")
    assert secret_check.total_matches == 0


def test_project_overview_detects_manifests_extensions_and_git_branch(tmp_path: Path) -> None:
    """project_overview reports dirs, extensions, manifests, stacks, and .git/HEAD branch."""
    root = _build_sample_workspace(tmp_path / "repo")
    toolbox = WorkspaceToolbox(root)

    overview = toolbox.project_overview()

    assert overview.workspace_name == "repo"
    assert overview.top_level_directories == ["docs", "src"]
    assert "requirements.txt" in overview.detected_manifests
    assert "docker-compose.yml" in overview.detected_manifests
    assert "Python" in overview.detected_stacks
    assert "Docker Compose" in overview.detected_stacks
    assert overview.file_counts_by_extension[".py"] == 1
    assert overview.file_counts_by_extension[".md"] == 1
    assert overview.git_detected is True
    assert overview.git_branch == "main"


# ---------------------------------------------------------------------------
# 2. Security tests
# ---------------------------------------------------------------------------


def test_security_blocks_traversal_external_path_and_secrets_allows_env_example(
    tmp_path: Path,
) -> None:
    """Path traversal, external absolute paths, and secrets raise ToolSecurityError."""
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("top secret outside repo", encoding="utf-8")

    root = _build_sample_workspace(tmp_path / "repo")
    toolbox = WorkspaceToolbox(root)

    for forbidden in [
        "../outside.txt",
        str(outside_file),
        ".env",
        ".env.local",
        "private.key",
        "cert.pem",
        ".git/config",
    ]:
        with pytest.raises(ToolSecurityError):
            toolbox.read_file(forbidden)

    # .env.example must remain readable
    example = toolbox.read_file(".env.example")
    assert "your-api-key-here" in example.content


def test_security_blocks_symlink_escaping_workspace(tmp_path: Path) -> None:
    """Symlinks resolving outside workspace_root are rejected with ToolSecurityError."""
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("external data", encoding="utf-8")

    root = _build_sample_workspace(tmp_path / "repo")
    escape_link = root / "escape.txt"
    try:
        os.symlink(outside_file, escape_link)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Symlink creation unavailable on this host: {exc}")

    toolbox = WorkspaceToolbox(root)
    with pytest.raises(ToolSecurityError):
        toolbox.read_file("escape.txt")


# ---------------------------------------------------------------------------
# 3. MCP Protocol tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mcp_server_registers_all_four_tools(tmp_path: Path) -> None:
    """create_mcp_server exposes all five read-only WorkspaceToolbox tools via list_tools()."""
    root = _build_sample_workspace(tmp_path / "repo")
    server = create_mcp_server(root)

    tools = await server.list_tools()
    tool_names = {tool.name for tool in tools}

    assert tool_names == {
        "list_files",
        "read_file",
        "search_code",
        "project_overview",
        "git_status_and_diff",
    }


@pytest.mark.asyncio
async def test_mcp_server_call_tool_read_file_and_search_code(tmp_path: Path) -> None:
    """MCP call_tool executes read_file and search_code and returns structured payloads."""
    root = _build_sample_workspace(tmp_path / "repo")
    server = create_mcp_server(root)

    read_raw = await server.call_tool(
        "read_file",
        {"path": "docs/notes.md", "start_line": 1, "end_line": 2},
    )
    read_data = _extract_tool_json(read_raw)
    assert read_data["path"] == "docs/notes.md"
    assert "needle" in read_data["content"]

    search_raw = await server.call_tool(
        "search_code",
        {"query": "needle", "file_glob": "*.md"},
    )
    search_data = _extract_tool_json(search_raw)
    assert search_data["total_matches"] == 1
    assert search_data["matches"][0]["path"] == "docs/notes.md"
