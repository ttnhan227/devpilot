# DevPilot

**DevPilot** is a framework-free, production-minded AI engineering backend built with **Python 3.12**, **FastAPI**, **Pydantic v2**, **async `httpx`**, **PostgreSQL `pgvector`**, and the official **MCP SDK** — zero LangChain, LlamaIndex, AutoGen, or CrewAI. It implements strict schema-validated structured LLM outputs (`key_points`, never hidden chain-of-thought), a line-aware RAG pipeline with idempotent `pgvector` indexing, a path-jailed read-only MCP `stdio` server, a bounded multi-step tool-calling investigation agent with conversation state, least-privilege permission narrowing with retries/timeouts and `contextvars` tracing (`X-Trace-Id`), and a deterministic offline + live evaluation harness.

## System Architecture

```mermaid
flowchart LR
    Client["HTTP Client / CLI"] --> MW["FastAPI + Tracing Middleware (X-Trace-Id)"]
    MCPHost["MCP Host (IDE / Inspector)"] -->|"JSON-RPC stdio"| MCPServer["FastMCP('devpilot') Server"]

    MW --> Routes["Provider-Agnostic Routes (/api/v1/*)"]
    Routes --> RAG["RAGService (Chunker + Embeddings)"]
    Routes --> Agent["InvestigationAgent (Bounded ReAct Loop)"]
    Routes --> LLM["LLMClient Protocol (ask / run_tool_turn)"]
    Routes --> Traces["TraceStore (Ordered Spans + Counters)"]

    RAG --> Store["VectorStore (PgVectorStore / InMemory)"]
    Agent --> Policy["ToolPermissionPolicy (Narrow + Budget)"]
    Agent --> Reg["ToolRegistry (Timeouts + Error Capture)"]
    Agent --> Mem["ConversationStore (In-Memory Sessions)"]
    Agent --> LLM
    Reg --> Box["WorkspaceToolbox (Path-Jailed Read-Only)"]
    Reg --> RAG
    MCPServer --> Box

    LLM --> Gemini["GeminiLLMClient"]
    LLM --> OpenAI["OpenAICompatibleLLMClient"]

    Evals["EvaluationRunner (Offline / Live)"] --> RAG
    Evals --> Agent
    Evals --> LLM
```

For the full multi-step `POST /api/v1/investigate` sequence diagram, see [docs/architecture.md](docs/architecture.md).

## Verified API Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service status, active LLM provider, and configured model |
| `POST` | `/api/v1/ask` | Strictly validated structured Q&A (`key_points`), optional RAG grounding (`use_rag=true`) with `citations` |
| `POST` | `/api/v1/ingest` | Load, chunk (line-aware + SHA-256 hash), embed, and idempotently upsert a local directory |
| `POST` | `/api/v1/search` | Semantic vector search returning ranked chunks and cosine similarity scores |
| `POST` | `/api/v1/investigate` | Bounded multi-step tool-calling investigation with `tool_trace`, `allowed_tools` narrowing, and memory |
| `GET` | `/api/v1/conversations/{conversation_id}` | Retrieve persisted turns for a multi-turn investigation (`404` if missing) |
| `GET` | `/api/v1/traces` | Recent traces and aggregate counters (`total_requests`, `error_count`, tool counts/errors) |
| `GET` | `/api/v1/traces/{trace_id}` | Full ordered `llm` / `tool` / `rag` span breakdown (`404` if missing) |
| `POST` | `/api/v1/evals/run` | Trigger deterministic `offline` or `live` evaluation suite and return `EvalReport` |

## MCP Read-Only Tools (`python -m app.mcp.server`)

- `list_files(subpath=".", pattern="*")` — Non-ignored, non-sensitive workspace files with relative POSIX paths and sizes.
- `read_file(path, start_line=1, end_line=200)` — Bounded UTF-8 slices (`<= 300` line span, `<= MCP_MAX_FILE_BYTES`) with line numbers.
- `search_code(query, subpath=".", file_glob="*", case_sensitive=False)` — Text search capped at `MCP_MAX_SEARCH_RESULTS`.
- `project_overview()` — Top-level directories, extension counts, detected manifests/stacks, and `.git/HEAD` branch (zero shell execution).

All tools enforce `resolve_safe_path()` and block `.git/*`, `.env`, `.env.*` (except `.env.example`), `*.pem`, and `*.key`.

## Quickstart

### 1. Install & Configure

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` to set `LLM_API_KEY` (leave `DATABASE_URL` commented to use `InMemoryVectorStore`, or start `pgvector` below).

### 2. Optional: Start Local PostgreSQL `pgvector` (Host Port `5433`)

```powershell
docker compose up -d
```

Then uncomment `DATABASE_URL=postgresql://devpilot:devpilot@localhost:5433/devpilot` in `.env`.

### 3. Run the FastAPI Server & Built-In Workbench UI

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

- **DevPilot Workbench UI (dark mode, zero build step):** `http://127.0.0.1:8000/` (Investigate, Ask + RAG, Traces, and Offline/Live Evaluations)
- **Interactive OpenAPI / Swagger UI:** `http://127.0.0.1:8000/docs`

### 4. Run the Runnable 6-Step Demo

```powershell
# Zero-API-key offline demo (exercises real FastAPI, RAG, Toolbox security, tracing, and evals)
.\.venv\Scripts\python.exe scripts/demo.py --mode offline

# Live demo against a running uvicorn server with .env keys
.\.venv\Scripts\python.exe scripts/demo.py --mode live --base-url http://127.0.0.1:8000
```

### 5. Run the MCP `stdio` Server

```powershell
.\.venv\Scripts\python.exe -m app.mcp.server
```

### 6. Run Tests & Evaluations

```powershell
# Full pytest suite (Day 1–7)
.\.venv\Scripts\python.exe -m pytest -v

# Offline deterministic AI evaluation (zero API cost, exits non-zero on failure)
.\.venv\Scripts\python.exe -m app.evals --mode offline --format markdown

# Live evaluation against configured provider in .env
.\.venv\Scripts\python.exe -m app.evals --mode live --format markdown
```

To also run the live PostgreSQL `pgvector` integration test locally:

```powershell
$env:DEVPILOT_TEST_DATABASE_URL="postgresql://devpilot:devpilot@localhost:5433/devpilot"
.\.venv\Scripts\python.exe -m pytest -v
```

## Project Structure

```text
devpilot/
├── .github/workflows/ci.yml   # GitHub Actions CI (pgvector service + pytest + offline eval)
├── app/
│   ├── __init__.py
│   ├── main.py                # FastAPI app factory, X-Trace-Id middleware, LLMError handler
│   ├── api/
│   │   ├── routes.py          # Provider-agnostic route handlers (8 endpoints)
│   │   └── schemas.py         # Pydantic v2 request, response, RAG, agent & error schemas
│   ├── core/
│   │   ├── config.py          # pydantic-settings configuration (v1.0.0)
│   │   ├── logging.py         # Standard library logging setup
│   │   └── tracing.py         # contextvars tracing, secret redaction & TraceStore
│   ├── services/
│   │   ├── llm_client.py      # LLMClient Protocol, tool-turn models, retries & helpers
│   │   ├── gemini_client.py   # GeminiLLMClient (structured output + functionCall)
│   │   └── openai_client.py   # OpenAICompatibleLLMClient (json_schema + tool_calls)
│   ├── retrieval/
│   │   ├── chunker.py         # Line-aware directory loader & SHA-256 overlapping chunker
│   │   ├── embeddings.py      # EmbeddingClient Protocol + Gemini/OpenAI-compatible clients
│   │   ├── vector_store.py    # VectorStore Protocol + PgVectorStore & InMemoryVectorStore
│   │   └── rag_service.py     # Ingest, search, and grounded prompt construction
│   ├── mcp/
│   │   ├── tools.py           # Path-jailed read-only WorkspaceToolbox (4 tools)
│   │   └── server.py          # Official FastMCP("devpilot") stdio server
│   ├── agents/
│   │   ├── permissions.py     # ToolPermissionPolicy (narrowing + call budget)
│   │   ├── tool_registry.py   # Canonical schemas, timeouts & safe execution
│   │   ├── memory.py          # Bounded in-memory ConversationStore
│   │   └── investigator.py    # Bounded multi-step InvestigationAgent loop
│   ├── evals/
│   │   ├── schemas.py         # EvalCase, EvalCaseResult, EvalReport models
│   │   ├── dataset.json       # 12 golden cases (retrieval, tool_use, grounding)
│   │   ├── metrics.py         # Recall@K, MRR, tool accuracy & grounding checks
│   │   ├── runner.py          # Offline deterministic + live EvaluationRunner
│   │   └── __main__.py        # CLI entry point (python -m app.evals)
│   └── web/
│       ├── index.html         # Dark-mode DevPilot Workbench UI (served at /)
│       ├── styles.css         # Restrained dark workbench styles (/static/styles.css)
│       └── app.js             # XSS-safe vanilla ES2022 client (/static/app.js)
├── docs/
│   ├── architecture.md        # System overview & Mermaid sequence diagram
│   ├── day1-architecture.md   # Day 1 structured output note
│   ├── day2-rag.md            # Day 2 RAG & pgvector note
│   ├── day3-mcp.md            # Day 3 MCP & security note
│   ├── day4-agents.md         # Day 4 tool-calling loop note
│   ├── day5-reliability.md    # Day 5 retries, permissions & tracing note
│   └── day6-evaluation.md     # Day 6 evaluation metrics & CLI note
├── scripts/
│   └── demo.py                # Self-contained 6-step offline/live demo
├── tests/
│   ├── test_api.py            # Day 1 API & LLMClient tests
│   ├── test_rag.py            # Day 2 chunker, embeddings, vector store & RAG API tests
│   ├── test_mcp.py            # Day 3 WorkspaceToolbox, security & MCP protocol tests
│   ├── test_agent.py          # Day 4 tool-calling loop, recovery & memory tests
│   ├── test_reliability.py    # Day 5 retries, permissions, budgets, timeouts & tracing tests
│   ├── test_evals.py          # Day 6 metric math, failure detection & offline runner tests
│   ├── test_demo.py           # Day 7 demo script smoke test
│   └── test_web_ui.py         # Built-in Workbench UI, /api/v1/evals/run & XSS-sink tests
├── docker-compose.yml         # Local pgvector/pgvector:pg16 (host port 5433)
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## 7-Day Roadmap Status

| Day | Focus | Status |
| --- | --- | --- |
| Day 1 | FastAPI + Structured LLM Outputs (`key_points`) + Provider-Independent `LLMClient` | **Done** |
| Day 2 | RAG: Line-Aware Chunking, Provider-Independent Embeddings & `pgvector` | **Done** |
| Day 3 | MCP Architecture & Path-Jailed Read-Only Developer Tools Server | **Done** |
| Day 4 | Bounded Multi-Step Tool-Calling Agent & Conversation State | **Done** |
| Day 5 | Reliability: Permission Narrowing, Retries, Per-Tool Timeouts & `X-Trace-Id` Tracing | **Done** |
| Day 6 | AI Evaluation Harness: Retrieval, Tool-Use & Hallucination Checks | **Done** |
| Day 7 | Mermaid Architecture Docs, GitHub Actions CI, Demo Script & Final Polish | **Done** |
