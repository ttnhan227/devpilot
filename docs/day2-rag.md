# DevPilot — Day 2 RAG Architecture Note

## Overview

Day 2 adds a completely framework-free Retrieval-Augmented Generation (RAG) pipeline so every building block—chunking, embeddings, vector similarity, PostgreSQL `pgvector` SQL, and grounded citations—is explicit and inspectable.

## Pipeline Stages

### 1. Line-Aware Chunking (`app/retrieval/chunker.py`)
- Scans a local directory for UTF-8 text/code files (`.md`, `.txt`, `.py`, `.ts`, `.tsx`, `.cs`, `.dart`, `.json`, `.yaml`, `.yml`).
- Automatically ignores build/VCS/cache folders (`.git`, `.venv`, `node_modules`, `__pycache__`, `bin`, `obj`) and skips binary files (NUL byte detection or UTF-8 decode errors).
- Splits files on line boundaries into overlapping windows (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=120`) so code/docs never cut mid-line and surrounding context is preserved across chunk borders.
- Records exact metadata for every chunk:
  - `source_path` (relative POSIX path)
  - `chunk_index` (0-based sequence within the file)
  - `start_line`, `end_line` (1-based inclusive line span)
  - `content_hash` (deterministic SHA-256 hex digest for idempotent re-indexing)

### 2. Provider-Independent Embeddings (`app/retrieval/embeddings.py`)
Mirrors Day 1's `LLMClient(Protocol)` design:
- `EmbeddingClient(Protocol)` exposes `async def embed(self, text: str) -> list[float]`.
- `GeminiEmbeddingClient` calls `:embedContent` with `x-goog-api-key` and `outputDimensionality`.
- `OpenAICompatibleEmbeddingClient` calls `/embeddings` with `Authorization: Bearer ...` and `dimensions`.
- Both reuse Day 1's `require_api_key` and `post_json` helpers so missing keys (`503`), malformed payloads (`502`), upstream errors (`502`), and timeouts (`504`) behave consistently.

### 3. Vector Storage: Cosine Similarity vs. `pgvector`'s `<=>` Operator (`app/retrieval/vector_store.py`)
Both `InMemoryVectorStore` (zero-DB local default / tests) and `PgVectorStore` (PostgreSQL `pgvector` via `psycopg` v3) implement `VectorStore(Protocol)`:

- **Cosine similarity** measures the angle between two vectors:
  $$\text{similarity}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\| \, \|\mathbf{b}\|} \in [-1, 1]$$
  Higher is closer (`1.0` means identical direction).
- **`pgvector` cosine distance (`<=>`)** equals $1 - \text{similarity}(\mathbf{a}, \mathbf{b}) \in [0, 2]$. Lower is closer (`0.0` means identical direction).
- Therefore, `PgVectorStore.search()` sorts ascending by distance (`ORDER BY embedding <=> %s::vector`) and returns similarity score as `1 - (embedding <=> %s::vector) AS score`.

`PgVectorStore` enforces idempotency with:
- `UNIQUE (source_path, chunk_index)` on `document_chunks`
- `ON CONFLICT (source_path, chunk_index) DO UPDATE SET ...`

Re-ingesting the same directory updates chunks in place instead of creating duplicate rows.

### 4. Grounding & Citations (`app/retrieval/rag_service.py`)
When `POST /api/v1/ask` receives `use_rag=true`:
1. The question is embedded and matched against the top-`K` chunks (`top_k`, default `4`).
2. Retrieved chunks are injected into `project_context` with explicit markers:
   ```text
   [source_path:start_line-end_line]
   <chunk content>
   ```
3. The prompt instructs the LLM to rely on those excerpts as primary evidence.
4. `AskResponse.citations` returns structured `{ source_path, start_line, end_line, score }` entries so callers can verify exactly which lines supported the answer.

Because the LLM receives concrete local evidence instead of guessing from pretraining memory alone, hallucinations drop and answers become auditable. When `use_rag=false` (the default), Day 1 behavior is untouched and `citations` is `[]`.
