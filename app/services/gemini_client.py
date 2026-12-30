"""Gemini concrete implementation of the LLMClient interface."""

from collections.abc import Sequence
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

_GEMINI_TYPE_MAP: dict[str, str] = {
    "object": "OBJECT",
    "string": "STRING",
    "integer": "INTEGER",
    "number": "NUMBER",
    "boolean": "BOOLEAN",
    "array": "ARRAY",
}


def _gemini_response_schema() -> dict[str, Any]:
    """Return the OpenAPI-subset JSON schema expected by Gemini generateContent."""
    return {
        "type": "OBJECT",
        "properties": {
            "answer": {"type": "STRING"},
            "confidence": {"type": "STRING", "enum": ["high", "medium", "low"]},
            "key_points": {
                "type": "ARRAY",
                "items": {"type": "STRING"},
            },
            "suggested_next_actions": {
                "type": "ARRAY",
                "items": {"type": "STRING"},
            },
        },
        "required": [
            "answer",
            "confidence",
            "key_points",
            "suggested_next_actions",
        ],
    }


def _convert_schema_to_gemini(schema: dict[str, Any]) -> dict[str, Any]:
    """Convert standard JSON Schema tool parameters into Gemini's uppercase OpenAPI subset."""
    converted: dict[str, Any] = {}
    for key, value in schema.items():
        if key in {"additionalProperties", "default", "title"}:
            continue
        if key == "type" and isinstance(value, str):
            converted["type"] = _GEMINI_TYPE_MAP.get(value.lower(), value.upper())
        elif key == "properties" and isinstance(value, dict):
            converted["properties"] = {
                prop_name: _convert_schema_to_gemini(prop_schema)
                for prop_name, prop_schema in value.items()
                if isinstance(prop_schema, dict)
            }
        elif key == "items" and isinstance(value, dict):
            converted["items"] = _convert_schema_to_gemini(value)
        else:
            converted[key] = value
    return converted


def _to_gemini_function_declarations(
    tools: Sequence[ToolDefinition],
) -> list[dict[str, Any]]:
    """Serialize canonical ToolDefinitions into Gemini functionDeclarations."""
    return [
        {
            "name": tool.name,
            "description": tool.description,
            "parameters": _convert_schema_to_gemini(tool.parameters),
        }
        for tool in tools
    ]


def _to_gemini_contents(messages: Sequence[AgentMessage]) -> list[dict[str, Any]]:
    """Convert canonical AgentMessages into Gemini contents (grouping tool responses)."""
    contents: list[dict[str, Any]] = []
    idx = 0
    total = len(messages)

    while idx < total:
        message = messages[idx]
        if message.role == "user":
            contents.append(
                {
                    "role": "user",
                    "parts": [{"text": message.content or ""}],
                }
            )
            idx += 1
        elif message.role == "assistant":
            parts: list[dict[str, Any]] = []
            if message.content:
                parts.append({"text": message.content})
            for call in message.tool_calls:
                fn_part: dict[str, Any] = {
                    "functionCall": {
                        "name": call.name,
                        "args": call.arguments,
                    }
                }
                if call.thought_signature:
                    fn_part["thoughtSignature"] = call.thought_signature
                parts.append(fn_part)
            contents.append({"role": "model", "parts": parts or [{"text": ""}]})
            idx += 1
        else:
            # Group consecutive tool results into a single user functionResponse turn.
            response_parts: list[dict[str, Any]] = []
            while idx < total and messages[idx].role == "tool":
                tool_msg = messages[idx]
                response_parts.append(
                    {
                        "functionResponse": {
                            "name": tool_msg.tool_name or "unknown_tool",
                            "response": {"result": tool_msg.content or ""},
                        }
                    }
                )
                idx += 1
            contents.append({"role": "user", "parts": response_parts})

    return contents


class GeminiLLMClient:
    """LLMClient implementation backed by Google Gemini generateContent."""

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.transport = transport

    async def ask(self, request: AskRequest) -> AskResponse:
        """Call Gemini with responseMimeType/responseSchema and validate the output."""
        api_key = require_api_key(self.settings)
        url = (
            f"{self.settings.resolved_base_url}/models/"
            f"{self.settings.llm_model}:generateContent"
        )
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "systemInstruction": {
                "parts": [{"text": SYSTEM_PROMPT}],
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": build_user_prompt(request)}],
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": _gemini_response_schema(),
            },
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
            parts = payload["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMResponseFormatError(
                "Gemini response envelope did not contain text content at "
                "candidates[0].content.parts."
            ) from exc

        if not isinstance(parts, list) or not parts:
            raise LLMResponseFormatError("Gemini returned empty content parts.")

        non_thought_texts = [
            part["text"]
            for part in parts
            if isinstance(part, dict)
            and not part.get("thought")
            and isinstance(part.get("text"), str)
            and part["text"].strip()
        ]
        if non_thought_texts:
            text = "\n".join(non_thought_texts)
        else:
            fallback_texts = [
                part["text"]
                for part in parts
                if isinstance(part, dict)
                and isinstance(part.get("text"), str)
                and part["text"].strip()
            ]
            text = "\n".join(fallback_texts) if fallback_texts else ""

        if not text.strip():
            raise LLMResponseFormatError("Gemini returned empty or non-string content.")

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
        """Execute one Gemini tool-calling turn using functionDeclarations/functionCall."""
        api_key = require_api_key(self.settings)
        url = (
            f"{self.settings.resolved_base_url}/models/"
            f"{self.settings.llm_model}:generateContent"
        )
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "systemInstruction": {
                "parts": [{"text": system_prompt}],
            },
            "contents": _to_gemini_contents(messages),
        }
        if tools:
            body["tools"] = [
                {"functionDeclarations": _to_gemini_function_declarations(tools)}
            ]

        logger.info(
            "Calling Gemini tool turn model=%s messages=%d tools=%d",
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
            parts = payload["candidates"][0]["content"]["parts"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMResponseFormatError(
                "Gemini tool response envelope did not contain candidates[0].content.parts."
            ) from exc

        if not isinstance(parts, list) or not parts:
            raise LLMResponseFormatError("Gemini tool response contained empty parts.")

        tool_calls: list[ToolCall] = []
        text_parts: list[str] = []

        for idx, part in enumerate(parts):
            if not isinstance(part, dict):
                continue
            if "functionCall" in part:
                fn_call = part["functionCall"]
                if not isinstance(fn_call, dict) or not isinstance(fn_call.get("name"), str):
                    raise LLMResponseFormatError("Gemini returned an invalid functionCall object.")
                raw_args = fn_call.get("args", {})
                if raw_args is None:
                    raw_args = {}
                if not isinstance(raw_args, dict):
                    raise LLMResponseFormatError("Gemini functionCall.args must be an object.")
                name = fn_call["name"]
                raw_sig = part.get("thoughtSignature") or part.get("thought_signature")
                thought_sig = raw_sig if isinstance(raw_sig, str) and raw_sig else None
                tool_calls.append(
                    ToolCall(
                        id=f"gemini_call_{idx}_{name}",
                        name=name,
                        arguments=raw_args,
                        thought_signature=thought_sig,
                    )
                )
            elif not part.get("thought") and isinstance(part.get("text"), str):
                text_parts.append(part["text"])

        if tool_calls:
            return AgentTurnResult(
                tool_calls=tool_calls,
                final_text=None,
                provider=self.settings.llm_provider,
                model=self.settings.llm_model,
            )

        final_text = "\n".join(text_parts).strip()
        if not final_text:
            raise LLMResponseFormatError(
                "Gemini tool turn returned neither functionCall nor non-empty text."
            )

        return AgentTurnResult(
            tool_calls=[],
            final_text=final_text,
            provider=self.settings.llm_provider,
            model=self.settings.llm_model,
        )
