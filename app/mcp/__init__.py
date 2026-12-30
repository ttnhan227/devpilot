"""Day 3 MCP package: sandboxed WorkspaceToolbox and FastMCP stdio server."""

from app.mcp.server import create_mcp_server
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
