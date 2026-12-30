"""Service layer exports and FastAPI dependency provider for LLMClient."""

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.services.gemini_client import GeminiLLMClient
from app.services.llm_client import (
    AgentMessage,
    AgentTurnResult,
    LLMClient,
    LLMConfigurationError,
    LLMError,
    LLMResponseFormatError,
    LLMTimeoutError,
    LLMUpstreamError,
    ToolCall,
    ToolDefinition,
)
from app.services.openai_client import OpenAICompatibleLLMClient


def get_llm_client(settings: Settings = Depends(get_settings)) -> LLMClient:
    """Resolve the configured provider into a provider-independent LLMClient."""
    if settings.llm_provider == "gemini":
        return GeminiLLMClient(settings=settings)
    return OpenAICompatibleLLMClient(settings=settings)


__all__ = [
    "AgentMessage",
    "AgentTurnResult",
    "GeminiLLMClient",
    "LLMClient",
    "LLMConfigurationError",
    "LLMError",
    "LLMResponseFormatError",
    "LLMTimeoutError",
    "LLMUpstreamError",
    "OpenAICompatibleLLMClient",
    "ToolCall",
    "ToolDefinition",
    "get_llm_client",
]
