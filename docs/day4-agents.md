# DevPilot — Day 4 Agentic Tool Calling Architecture Note

## The Bounded ReAct / Tool-Calling Loop

DevPilot implements its agent loop directly in `app/agents/investigator.py` with zero orchestration frameworks:

```text
POST /api/v1/investigate
  -> Load prior turns from ConversationStore (optional conversation_id)
  -> Loop step = 1 .. min(max_steps, HARD_MAX_STEPS=10):
       1. LLMClient.run_tool_turn(messages, tools, AGENT_SYSTEM_PROMPT)
       2. If model returns tool_calls:
            - Append assistant message with tool_calls
            - For each call:
                ToolRegistry.execute(name, arguments)
                  -> validates args, invokes WorkspaceToolbox or RAGService.search
                  -> catches ToolSecurityError / ValueError / ValidationError / LLMError
                  -> records ToolStepRecord(step, tool_name, arguments, ok, result_preview, duration_ms)
                  -> appends AgentMessage(role="tool", content=output_json, ...)
            - Continue loop
       3. If model returns final_text:
            - Validate StructuredAnswerPayload (graceful fallback if plain prose)
            - Append exchange to ConversationStore
            - Return InvestigateResponse(..., stopped_reason="completed")
  -> If budget exhausted:
       - Save & return partial summary with stopped_reason="max_steps_reached"
```

## Why `max_steps` & Structured Tool Error Feedback Matter

1. **`max_steps` prevents runaway loops and cost spikes:** Default `5`, hard cap `10`. If a model repeatedly invokes tools without synthesizing an answer, the agent halts cleanly and returns `tool_trace` plus `stopped_reason="max_steps_reached"`.
2. **Structured error observations enable self-recovery:** When a model tries to read `.env` or passes bad arguments, `ToolRegistry.execute()` never crashes the request. Instead it returns `{"error": "ToolSecurityError", "detail": "..."}` as a tool result (`ok=False`) so the model sees why it was blocked and continues investigating safe files.

## Gemini vs. OpenAI-Compatible Tool-Call Formats

`AgentMessage` and `ToolDefinition` keep `InvestigationAgent` 100% provider-independent. Each adapter translates at the HTTP boundary:

| Concept | Gemini (`gemini_client.py`) | OpenAI-compatible (`openai_client.py`) |
| --- | --- | --- |
| Tool declaration | `tools: [{"functionDeclarations": [...]}]` (uppercase types) | `tools: [{"type": "function", "function": {...}}]` |
| Model tool request | `candidates[0].content.parts[].functionCall` (`name`, `args`) | `choices[0].message.tool_calls[]` (`id`, `function.name`, JSON string `arguments`) |
| Tool result message | `role: "user"`, `parts: [{"functionResponse": {"name", "response": {"result": ...}}}]` | `role: "tool"`, `tool_call_id`, `content` |

## Conversation State

`ConversationStore` (`app/agents/memory.py`) stores bounded in-memory sessions (`AGENT_MAX_HISTORY_MESSAGES`, default `20`). Passing `conversation_id` on a follow-up `POST /api/v1/investigate` replays prior user/assistant turns into the next turn, and `GET /api/v1/conversations/{conversation_id}` exposes the saved history (`404` if missing).
