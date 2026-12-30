# DevPilot — Day 3 MCP Architecture Note

## What MCP Solves

The **Model Context Protocol (MCP)** standardizes how AI applications connect to external tools and data sources through a strict three-role boundary:

```text
+-------------------+        JSON-RPC over stdio        +------------------------+
|    MCP Host       |                                   |      MCP Server        |
| (IDE / Desktop /  |  <---------------------------->  |  FastMCP("devpilot")   |
|  Day 4 Agent App) |     MCP Client inside Host        |  app/mcp/server.py     |
+-------------------+                                   +-----------+------------+
                                                                    |
                                                                    v
                                                        +------------------------+
                                                        |   WorkspaceToolbox     |
                                                        |    app/mcp/tools.py    |
                                                        |  (Path-jailed, RO)     |
                                                        +------------------------+
```

- **Host:** The user-facing app (e.g., an IDE, desktop assistant, or DevPilot's Day 4 agent runtime) that enforces policy and coordinates the LLM.
- **Client:** The protocol connector inside the Host that discovers tools (`list_tools`) and invokes them (`call_tool`).
- **Server:** DevPilot's `FastMCP("devpilot")` process exposing 4 read-only tools over `stdio`.

## Why Separate `WorkspaceToolbox` from `stdio` Transport?

Keeping all filesystem logic inside `app/mcp/tools.py` (`WorkspaceToolbox`) and wrapping it thinly in `app/mcp/server.py` (`FastMCP`) gives three concrete benefits:
1. **Direct reuse in Day 4:** The agent runtime can invoke `WorkspaceToolbox` directly in-process with identical Pydantic schemas, or connect to `app/mcp/server.py` over MCP `stdio`.
2. **Fast deterministic tests:** Tool behavior and security rules are tested directly against `tmp_path` without mocking pipes or subprocesses.
3. **Clean protocol isolation:** `stdout` stays reserved strictly for JSON-RPC messages while tool logic stays pure Python + Pydantic.

## Security Boundaries & Prompt-Injection Defense

Untrusted repository text can contain prompt injections instructing a model to read secrets or escape the project folder. `WorkspaceToolbox` enforces defense-in-depth at the tool boundary (not in the prompt):

1. **Path jail (`resolve_safe_path`):** Resolves both relative and absolute paths with `Path.resolve(strict=False)` and rejects anything where `not resolved.is_relative_to(workspace_root)` (`..` traversal, external absolute paths, or symlinks pointing outside).
2. **Sensitive file blocklist (`is_sensitive_path`):** Blocks `.git/*` (including `.git/config`), `.env`, `.env.*` (allowing `.env.example`), `*.pem`, and `*.key` with `ToolSecurityError` — across `read_file`, `list_files`, `search_code`, and `project_overview`.
3. **Read-only, zero shell execution:** Even `project_overview()` reads `.git/HEAD` directly from disk rather than spawning `git` or any shell command.
4. **Bounded responses:** `read_file` caps line spans (`<= 300` lines) and bytes (`MCP_MAX_FILE_BYTES`, default `65536`), and `search_code` caps matches (`MCP_MAX_SEARCH_RESULTS`, default `50`), always reporting `truncated`.

## Example MCP Client Configuration

```json
{
  "mcpServers": {
    "devpilot": {
      "command": "D:/projects/devpilot/.venv/Scripts/python.exe",
      "args": ["-m", "app.mcp.server"],
      "cwd": "D:/projects/devpilot",
      "env": {
        "WORKSPACE_ROOT": "D:/projects/devpilot"
      }
    }
  }
}
```
