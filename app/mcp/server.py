"""Official FastMCP stdio server exposing DevPilot's read-only WorkspaceToolbox."""

from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from app.core.config import get_settings
from app.mcp.tools import WorkspaceToolbox


def create_mcp_server(
    workspace_root: str | Path | None = None,
    *,
    max_file_bytes: int | None = None,
    max_search_results: int | None = None,
) -> FastMCP:
    """Build a FastMCP server wired to a sandboxed read-only WorkspaceToolbox."""
    settings = get_settings()
    resolved_root = workspace_root if workspace_root is not None else settings.resolved_workspace_root
    file_limit = max_file_bytes if max_file_bytes is not None else settings.mcp_max_file_bytes
    search_limit = (
        max_search_results if max_search_results is not None else settings.mcp_max_search_results
    )

    toolbox = WorkspaceToolbox(
        resolved_root,
        max_file_bytes=file_limit,
        max_search_results=search_limit,
    )
    server = FastMCP("devpilot")

    @server.tool()
    def list_files(subpath: str = ".", pattern: str = "*") -> dict[str, Any]:
        """List non-ignored, non-sensitive files under subpath matching a glob pattern."""
        return toolbox.list_files(subpath=subpath, pattern=pattern).model_dump()

    @server.tool()
    def read_file(path: str, start_line: int = 1, end_line: int = 200) -> dict[str, Any]:
        """Read a bounded UTF-8 line range (max 300 lines span) from a workspace file."""
        return toolbox.read_file(
            path=path,
            start_line=start_line,
            end_line=end_line,
        ).model_dump()

    @server.tool()
    def search_code(
        query: str,
        subpath: str = ".",
        file_glob: str = "*",
        case_sensitive: bool = False,
    ) -> dict[str, Any]:
        """Search UTF-8 workspace files for matching lines up to the configured cap."""
        return toolbox.search_code(
            query=query,
            subpath=subpath,
            file_glob=file_glob,
            case_sensitive=case_sensitive,
        ).model_dump()

    @server.tool()
    def project_overview() -> dict[str, Any]:
        """Return a read-only overview of directories, extensions, manifests, stacks, and git branch."""
        return toolbox.project_overview().model_dump()

    @server.tool()
    def git_status_and_diff(max_chars: int = 8000) -> dict[str, Any]:
        """Inspect uncommitted git status (--short), diff --stat, and a truncated git diff patch (read-only)."""
        return toolbox.git_status_and_diff(max_chars=max_chars).model_dump()

    return server


def main() -> None:
    """Run the DevPilot MCP server over stdio."""
    create_mcp_server().run(transport="stdio")


if __name__ == "__main__":
    main()
