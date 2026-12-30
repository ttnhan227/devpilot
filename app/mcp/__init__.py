"""Day 3 MCP package: sandboxed WorkspaceToolbox and lazy FastMCP stdio server."""

from typing import Any

from app.mcp.tools import (
    DEFAULT_IGNORED_DIRS,
    FileEntry,
    ListFilesResult,
    MAX_READ_LINE_SPAN,
    NumberedLine,
    ProjectOverviewResult,
    ReadFileResult,
    SearchCodeResult,
    SearchMatch,
    ToolSecurityError,
    WorkspaceToolbox,
    is_sensitive_path,
)

__all__ = [
    "DEFAULT_IGNORED_DIRS",
    "FileEntry",
    "ListFilesResult",
    "MAX_READ_LINE_SPAN",
    "NumberedLine",
    "ProjectOverviewResult",
    "ReadFileResult",
    "SearchCodeResult",
    "SearchMatch",
    "ToolSecurityError",
    "WorkspaceToolbox",
    "create_mcp_server",
    "is_sensitive_path",
]


def __getattr__(name: str) -> Any:
    """Lazily load create_mcp_server so `python -m app.mcp.server` avoids runpy warnings."""
    if name == "create_mcp_server":
        from app.mcp.server import create_mcp_server

        return create_mcp_server
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
