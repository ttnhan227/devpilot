"""Provider-independent EmbeddingClient interface and HTTP implementations."""

from typing import Any, Protocol

import httpx

from app.core.config import Settings
from app.core.logging import get_logger
from app.services.llm_client import (
    LLMResponseFormatError,
    post_json,
    require_api_key,
)

logger = get_logger(__name__)


class EmbeddingClient(Protocol):
    """Provider-independent interface for generating dense text embeddings."""

    async def embed(self, text: str) -> list[float]:
        """Generate an embedding vector for the given text."""
        ...


def _validate_embedding_vector(values: Any, *, provider: str) -> list[float]:
    """Validate that an embedding payload is a non-empty list of real numbers."""
    if not isinstance(values, list) or not values:
        raise LLMResponseFormatError(
            f"{provider} embedding response returned an empty or non-list vector."
        )

    vector: list[float] = []
    for item in values:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            raise LLMResponseFormatError(
                f"{provider} embedding response contained a non-numeric value."
            )
        vector.append(float(item))
    return vector


class GeminiEmbeddingClient:
    """EmbeddingClient backed by Gemini's :embedContent endpoint."""

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.transport = transport

    async def embed(self, text: str) -> list[float]:
        """Embed text using Gemini :embedContent with outputDimensionality."""
        api_key = require_api_key(self.settings)
        model = self.settings.resolved_embedding_model
        url = f"{self.settings.resolved_base_url}/models/{model}:embedContent"
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": f"models/{model}",
            "content": {"parts": [{"text": text}]},
            "outputDimensionality": self.settings.embedding_dimensions,
        }

        logger.info(
            "Embedding text via provider=%s model=%s dimensions=%d",
            self.settings.llm_provider,
            model,
            self.settings.embedding_dimensions,
        )
        payload = await post_json(
            url,
            headers=headers,
            body=body,
            timeout_seconds=self.settings.llm_timeout_seconds,
            provider=self.settings.llm_provider,
            transport=self.transport,
            max_retries=self.settings.llm_max_retries,
            retry_base_delay_seconds=self.settings.llm_retry_base_delay_seconds,
            span_kind="rag",
            span_name=f"embed:{self.settings.llm_provider}",
        )

        try:
            values = payload["embedding"]["values"]
        except (KeyError, TypeError) as exc:
            raise LLMResponseFormatError(
                "Gemini embedding response did not contain embedding.values."
            ) from exc

        return _validate_embedding_vector(values, provider=self.settings.llm_provider)


class OpenAICompatibleEmbeddingClient:
    """EmbeddingClient backed by an OpenAI-compatible /embeddings endpoint."""

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.transport = transport

    async def embed(self, text: str) -> list[float]:
        """Embed text using an OpenAI-compatible /embeddings API."""
        api_key = require_api_key(self.settings)
        model = self.settings.resolved_embedding_model
        url = f"{self.settings.resolved_base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": model,
            "input": text,
            "dimensions": self.settings.embedding_dimensions,
        }

        logger.info(
            "Embedding text via provider=%s model=%s dimensions=%d",
            self.settings.llm_provider,
            model,
            self.settings.embedding_dimensions,
        )
        payload = await post_json(
            url,
            headers=headers,
            body=body,
            timeout_seconds=self.settings.llm_timeout_seconds,
            provider=self.settings.llm_provider,
            transport=self.transport,
            max_retries=self.settings.llm_max_retries,
            retry_base_delay_seconds=self.settings.llm_retry_base_delay_seconds,
            span_kind="rag",
            span_name=f"embed:{self.settings.llm_provider}",
        )

        try:
            values = payload["data"][0]["embedding"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMResponseFormatError(
                "OpenAI-compatible embedding response did not contain data[0].embedding."
            ) from exc

        return _validate_embedding_vector(values, provider=self.settings.llm_provider)
