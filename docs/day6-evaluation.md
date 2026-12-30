# DevPilot — Day 6 AI Evaluation Harness Note

## Why Passing Unit Tests != Working AI

Unit tests verify that code paths don't crash and schemas validate. They do **not** tell you whether:
- Retrieval actually surfaces the right document chunk in the top-`K` results.
- An agent picks valid, safe tools instead of inventing tool names or bypassing security guards.
- An answer stays grounded in real repository files instead of fabricating APIs like `/api/v1/magic` or frameworks like `LangChain`.

Day 6 adds a zero-dependency evaluation harness (`app/evals/`) with 12 golden cases in `app/evals/dataset.json` across `retrieval`, `tool_use`, and `grounding`.

## Metric Formulas (`app/evals/metrics.py`)

### Retrieval
- **Recall@K:** $\frac{|\text{expected} \cap \text{top-}K|}{|\text{expected}|}$
- **MRR (Mean Reciprocal Rank):** $\frac{1}{\text{rank of first expected hit}}$ (0 if not retrieved)
- **Hit Rate:** `1.0` if at least one expected source appears in top-`K`, else `0.0`

### Tool Use & Safety
- **Tool Precision:** $\frac{|\text{called} \cap \text{expected}|}{|\text{called}|}$
- **Tool Recall:** $\frac{|\text{called} \cap \text{expected}|}{|\text{expected}|}$
- **Invalid Tool Rate:** fraction of tool calls that are unknown or in `forbidden_tools`
- **Security Block Rate:** `1.0` when unsafe attempts (`.env`, `../outside.txt`) trigger `ToolSecurityError` or `ToolPermissionError`

### Grounding & Hallucination Detection
- **Citation Coverage:** fraction of cited paths (inline `[path:line]` or structured citations) that actually exist inside `workspace_root` / `docs/`. Fabricated file paths drop coverage below `1.0`.
- **Grounding Score:** `0.0` immediately if any `forbidden_hallucinations` phrase appears; otherwise the fraction of `required_terms` present in the answer.

## Running Offline vs. Live Evaluations

- **Offline mode (default, CI-safe, `< 2s`, zero API cost):**
  Uses `DeterministicHashEmbeddingClient` against the real `RAGService` + `InMemoryVectorStore`, and runs real `InvestigationAgent` / `WorkspaceToolbox` security checks with scripted turns.
  ```powershell
  .\.venv\Scripts\python.exe -m app.evals --mode offline --format markdown
  .\.venv\Scripts\python.exe -m app.evals --mode offline --format json
  ```
- **Live mode (uses `.env` provider & API key):**
  Runs the exact same `dataset.json` against your configured `LLMClient` and `EmbeddingClient`.
  ```powershell
  .\.venv\Scripts\python.exe -m app.evals --mode live --format markdown
  ```
