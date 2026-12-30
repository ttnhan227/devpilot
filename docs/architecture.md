# DevPilot Architecture (v1.0.0)

DevPilot separates HTTP routing, LLM provider protocols, RAG storage, sandboxed filesystem tools, agent orchestration, tracing, and evaluations into explicit, framework-free modules.

## Multi-Step Investigation Sequence (`POST /api/v1/investigate`)

The diagram below traces a real multi-step investigation including permission narrowing, transient retry protection, a blocked `.env` read (`ToolSecurityError`), recovery via a safe file read, structured span recording, and `X-Trace-Id` correlation.

```mermaid
sequenceDiagram
    autonumber
    participant Client
    participant MW as "Tracing Middleware (X-Trace-Id)"
    participant Route as "FastAPI /api/v1/investigate"
    participant Agent as "InvestigationAgent"
    participant Policy as "ToolPermissionPolicy"
    participant LLM as "LLMClient (Gemini / OpenAI)"
    participant Reg as "ToolRegistry + Timeout"
    participant Box as "WorkspaceToolbox"
    participant Mem as "ConversationStore"
    participant Traces as "TraceStore"

    Client->>MW: POST /api/v1/investigate (question, allowed_tools, max_steps)
    MW->>Route: start_trace() via contextvars
    Route->>Agent: investigate(question, allowed_tools, max_steps)
    Agent->>Policy: narrow(requested_allowed_tools)
    Policy-->>Agent: effective policy (intersection only)
    Agent->>Mem: get_or_create_history(conversation_id)
    Mem-->>Agent: prior turns

    Agent->>LLM: run_tool_turn(messages, allowed_tools, system_prompt)
    Note over LLM: Bounded retry on 429/500/502/503/504<br/>and TransportError/Timeout (never 401)
    LLM-->>Agent: tool_calls: [read_file(".env"), read_file("app/api/schemas.py")]

    Agent->>Reg: execute("read_file", {path: ".env"})
    Reg->>Policy: check_tool_allowed("read_file", calls_so_far)
    Reg->>Box: resolve_safe_path(".env")
    Box-->>Reg: ToolSecurityError (blocked sensitive file)
    Reg->>Traces: record_span("tool:read_file", ok=false)
    Reg-->>Agent: structured JSON error observation

    Agent->>Reg: execute("read_file", {path: "app/api/schemas.py"})
    Reg->>Box: resolve_safe_path + bounded UTF-8 slice
    Box-->>Reg: ReadFileResult (lines, truncated)
    Reg->>Traces: record_span("tool:read_file", ok=true)
    Reg-->>Agent: structured JSON file excerpt

    Agent->>LLM: run_tool_turn(messages + tool observations)
    LLM-->>Agent: final_text (JSON with key_points)
    Agent->>Agent: validate StructuredAnswerPayload
    Agent->>Mem: append_exchange(conversation_id, question, answer)
    Agent-->>Route: InvestigateResponse (tool_trace, steps_used, stopped_reason)
    Route-->>MW: 200 OK JSON
    MW->>Traces: add(RequestTrace with ordered spans)
    MW-->>Client: 200 OK + X-Trace-Id header
```

## Module Deep Dives

- **Day 1 — Structured Outputs & Provider Abstraction:** [day1-architecture.md](day1-architecture.md)
- **Day 2 — Line-Aware Chunking, Embeddings & `pgvector` RAG:** [day2-rag.md](day2-rag.md)
- **Day 3 — MCP Server (`stdio`) & Path-Jailed Tools:** [day3-mcp.md](day3-mcp.md)
- **Day 4 — Bounded ReAct Tool-Calling Loop & Memory:** [day4-agents.md](day4-agents.md)
- **Day 5 — Permission Narrowing, Retries, Timeouts & Tracing:** [day5-reliability.md](day5-reliability.md)
- **Day 6 — Offline & Live Evaluation Harness:** [day6-evaluation.md](day6-evaluation.md)
