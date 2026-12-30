# DevPilot — Day 1 Architecture Note

## Scope

Day 1 establishes the minimal FastAPI + Pydantic v2 + async `httpx` foundation with zero heavy orchestration frameworks. No RAG, vector database, MCP, or agent runtime is implemented yet.

## Provider-Independent Request Flow

```text
Client
  -> POST /api/v1/ask (validated as AskRequest)
  -> app/api/routes.py (depends only on LLMClient Protocol)
  -> get_llm_client(settings) selects concrete provider:
       - GeminiLLMClient (generationConfig.responseMimeType = "application/json" + responseSchema)
       - OpenAICompatibleLLMClient (response_format = { type: "json_schema", strict: true, ... })
  -> Shared helpers in app/services/llm_client.py:
       1. require_api_key() -> verify LLM_API_KEY is configured (else 503)
       2. post_json() -> async httpx POST with explicit timeout (else 502 / 504)
       3. parse_structured_answer() -> StructuredAnswerPayload.model_validate_json() (else 502)
  -> AskResponse (answer, confidence, key_points, suggested_next_actions, provider, model)
```

## Design Choices

1. **User-facing `key_points` (not chain-of-thought):** The API asks for concise, readable `key_points` summarizing the explanation instead of requesting hidden reasoning traces.
2. **Provider-independent `LLMClient` interface:** `app/api/routes.py` depends exclusively on the `LLMClient` `Protocol` (`async def ask(self, request: AskRequest) -> AskResponse`) injected via FastAPI `Depends(get_llm_client)`. Route handlers contain zero provider-specific branching.
3. **Two-layer structured output guarantee:** Provider-level JSON schema constraints reduce formatting drift, while `StructuredAnswerPayload` (`extra="forbid"`, `Literal["high", "medium", "low"]`, non-empty `answer` and `key_points`) strictly rejects malformed or unexpected output with HTTP `502`.

## Error Mapping

| Condition | HTTP Status | Error Code |
| --- | --- | --- |
| Invalid request body / blank question | `422` | FastAPI validation error |
| Missing or blank `LLM_API_KEY` | `503` | `llm_not_configured` |
| Non-2xx provider response or connection failure | `502` | `llm_upstream_error` |
| Malformed JSON or schema mismatch from provider | `502` | `llm_malformed_response` |
| Request exceeds `LLM_TIMEOUT_SECONDS` | `504` | `llm_timeout` |

## Reserved Future Modules

- `app/retrieval/` — Day 2 RAG and pgvector retrieval
- `app/mcp/` — Day 3 MCP tool server/client integration
- `app/agents/` — Day 4 multi-step agent orchestration
