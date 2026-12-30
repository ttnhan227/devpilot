"""OpenAI-compatible concrete implementation of the LLMClient interface."""

from collections.abc import Sequence
import json
from typing import Any

import httpx

from app.api.schemas import AskRequest, AskResponse
from app.core.config import Settings
from app.core.logging import get_logger
from app.core.tracing import record_model_metadata
from app.services.llm_client import (
    AgentMessage,
    AgentTurnResult,
    LLMResponseFormatError,
    SYSTEM_PROMPT,
    ToolCall,
    ToolDefinition,
    build_user_prompt,
    parse_structured_answer,
    post_json,
    require_api_key,
)

logger = get_logger(__name__)


def _openai_response_format() -> dict[str, Any]:
    """Return the strict json_schema response_format payload for OpenAI-compatible APIs."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "devpilot_structured_answer",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string"},
                    "confidence": {
                        "type": "string",
                        "enum": ["high", "medium", "low"],
                    },
                    "key_points": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "suggested_next_actions": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": [
                    "answer",
                    "confidence",
                    "key_points",
                    "suggested_next_actions",
                ],
                "additionalProperties": False,
            },
        },
    }


def _to_openai_tools(tools: Sequence[ToolDefinition]) -> list[dict[str, Any]]:
    """Serialize canonical ToolDefinitions into OpenAI function tool specs."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
        for tool in tools
    ]


def _to_openai_messages(
    messages: Sequence[AgentMessage],
    system_prompt: str,
) -> list[dict[str, Any]]:
    """Convert canonical AgentMessages into OpenAI /chat/completions message dicts."""
    payload: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for message in messages:
        if message.role == "user":
            payload.append({"role": "user", "content": message.content or ""})
        elif message.role == "assistant":
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": message.content or "",
            }
            if message.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.arguments),
                        },
                    }
                    for call in message.tool_calls
                ]
            payload.append(entry)
        else:
            payload.append(
                {
                    "role": "tool",
                    "tool_call_id": message.tool_call_id or "",
                    "content": message.content or "",
                }
            )
    return payload


class OpenAICompatibleLLMClient:
    """LLMClient implementation backed by an OpenAI-compatible /chat/completions API."""

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.transport = transport

    async def ask(self, request: AskRequest) -> AskResponse:
        """Call /chat/completions with strict json_schema format and validate the output."""
        api_key = require_api_key(self.settings)
        url = f"{self.settings.resolved_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(request)},
            ],
            "response_format": _openai_response_format(),
        }

        logger.info(
            "Calling LLM provider=%s model=%s timeout=%ss",
            self.settings.llm_provider,
            self.settings.llm_model,
            self.settings.llm_timeout_seconds,
        )
        record_model_metadata(self.settings.llm_provider, self.settings.llm_model)
        payload = await post_json(
            url,
            headers=headers,
            body=body,
            timeout_seconds=self.settings.llm_timeout_seconds,
            provider=self.settings.llm_provider,
            transport=self.transport,
            max_retries=self.settings.llm_max_retries,
            retry_base_delay_seconds=self.settings.llm_retry_base_delay_seconds,
            span_kind="llm",
            span_name=f"llm:ask:{self.settings.llm_provider}",
        )

        try:
            text = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMResponseFormatError(
                "OpenAI-compatible response envelope did not contain text content at "
                "choices[0].message.content."
            ) from exc

        if not isinstance(text, str) or not text.strip():
            raise LLMResponseFormatError(
                "OpenAI-compatible provider returned empty or non-string content."
            )

        return parse_structured_answer(
            text,
            provider=self.settings.llm_provider,
            model=self.settings.llm_model,
        )

    async def run_tool_turn(
        self,
        messages: Sequence[AgentMessage],
        tools: Sequence[ToolDefinition],
        system_prompt: str,
    ) -> AgentTurnResult:
        """Execute one OpenAI-compatible tool-calling turn using tools/tool_calls."""
        api_key = require_api_key(self.settings)
        url = f"{self.settings.resolved_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": _to_openai_messages(messages, system_prompt),
        }
        if tools:
            body["tools"] = _to_openai_tools(tools)
            body["tool_choice"] = "auto"

        logger.info(
            "Calling OpenAI-compatible tool turn model=%s messages=%d tools=%d",
            self.settings.llm_model,
            len(messages),
            len(tools),
        )
        record_model_metadata(self.settings.llm_provider, self.settings.llm_model)
        payload = await post_json(
            url,
            headers=headers,
            body=body,
            timeout_seconds=self.settings.llm_timeout_seconds,
            provider=self.settings.llm_provider,
            transport=self.transport,
            max_retries=self.settings.llm_max_retries,
            retry_base_delay_seconds=self.settings.llm_retry_base_delay_seconds,
            span_kind="llm",
            span_name=f"llm:tool_turn:{self.settings.llm_provider}",
        )

        try:
            message = payload["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMResponseFormatError(
                "OpenAI-compatible tool response did not contain choices[0].message."
            ) from exc

        raw_tool_calls = message.get("tool_calls") if isinstance(message, dict) else None
        if raw_tool_calls:
            parsed_calls: list[ToolCall] = []
            for idx, item in enumerate(raw_tool_calls):
                try:
                    call_id = str(item.get("id") or f"call_{idx}")
                    fn = item["function"]
                    name = fn["name"]
                    raw_args = fn.get("arguments", "{}")
                except (AttributeError, KeyError, TypeError) as exc:
                    raise LLMResponseFormatError(
                        "OpenAI-compatible tool_calls item was malformed."
                    ) from exc

                if isinstance(raw_args, dict):
                    arguments = raw_args
                elif isinstance(raw_args, str):
                    try:
                        decoded = json.loads(raw_args) if raw_args.strip() else {}
                    except ValueError as exc:
                        raise LLMResponseFormatError(
                            f"OpenAI-compatible tool_call '{name}' contained invalid JSON arguments."
                        ) from exc
                    if not isinstance(decoded, dict):
                        raise LLMResponseFormatError(
                            f"OpenAI-compatible tool_call '{name}' arguments must be a JSON object."
                        )
                    arguments = decoded
                else:
                    raise LLMResponseFormatError(
                        f"OpenAI-compatible tool_call '{name}' contained unsupported arguments type."
                    )

                parsed_calls.append(ToolCall(id=call_id, name=str(name), arguments=arguments))

            return AgentTurnResult(
                tool_calls=parsed_calls,
                final_text=None,
                provider=self.settings.llm_provider,
                model=self.settings.llm_model,
            )

        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseFormatError(
                "OpenAI-compatible tool turn returned neither tool_calls nor non-empty content."
            )

        return AgentTurnResult(
            tool_calls=[],
            final_text=content.strip(),
            provider=self.settings.llm_provider,
            model=self.settings.llm_model,
        )
