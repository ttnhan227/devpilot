"""Unit and API tests for DevPilot Day 1 endpoints and provider-independent LLMClient."""

import json
from collections.abc import Generator

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import app
from app.services import (
    GeminiLLMClient,
    OpenAICompatibleLLMClient,
    get_llm_client,
)


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient and always clear dependency overrides."""
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _make_settings(**overrides: object) -> Settings:
    """Create isolated Settings without reading any local .env file."""
    defaults: dict[str, object] = {
        "llm_provider": "gemini",
        "llm_api_key": "test-api-key",
        "llm_model": "gemini-2.5-flash",
        "llm_timeout_seconds": 10.0,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)  # type: ignore[arg-type]


def test_health_endpoint(client: TestClient) -> None:
    """GET /health returns ok status along with configured provider and model."""
    settings = _make_settings(llm_provider="gemini", llm_model="gemini-2.5-flash")
    app.dependency_overrides[get_settings] = lambda: settings

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["provider"] == "gemini"
    assert body["model"] == "gemini-2.5-flash"
    assert isinstance(body["active_workspace"], str) and body["active_workspace"]


def test_get_llm_client_selects_expected_provider_implementation() -> None:
    """get_llm_client resolves the configured provider to its concrete LLMClient."""
    gemini_client = get_llm_client(_make_settings(llm_provider="gemini"))
    openai_client = get_llm_client(_make_settings(llm_provider="openai"))
    compat_client = get_llm_client(_make_settings(llm_provider="openai-compatible"))

    assert isinstance(gemini_client, GeminiLLMClient)
    assert isinstance(openai_client, OpenAICompatibleLLMClient)
    assert isinstance(compat_client, OpenAICompatibleLLMClient)


def test_ask_gemini_happy_path(client: TestClient) -> None:
    """POST /api/v1/ask sends Gemini JSON schema with key_points and validates output."""
    captured: dict[str, object] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))

        model_payload = {
            "answer": "Use dependency overrides in FastAPI tests to isolate external calls.",
            "confidence": "high",
            "key_points": [
                "FastAPI resolves route dependencies through app.dependency_overrides.",
                "Replacing the HTTP transport avoids real network requests during pytest.",
            ],
            "suggested_next_actions": [
                "Clear app.dependency_overrides after each test.",
            ],
        }
        return httpx.Response(
            status_code=200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": json.dumps(model_payload)}],
                        }
                    }
                ]
            },
        )

    settings = _make_settings(
        llm_provider="gemini",
        llm_model="gemini-2.5-flash",
        llm_api_key="gem-secret-key",
    )
    mock_client = GeminiLLMClient(settings=settings, transport=httpx.MockTransport(handler))
    app.dependency_overrides[get_llm_client] = lambda: mock_client

    response = client.post(
        "/api/v1/ask",
        json={
            "question": "How should I mock an LLM client in FastAPI tests?",
            "project_context": "Python 3.12, FastAPI, httpx, pytest",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Use dependency overrides in FastAPI tests to isolate external calls.",
        "confidence": "high",
        "key_points": [
            "FastAPI resolves route dependencies through app.dependency_overrides.",
            "Replacing the HTTP transport avoids real network requests during pytest.",
        ],
        "suggested_next_actions": [
            "Clear app.dependency_overrides after each test.",
        ],
        "provider": "gemini",
        "model": "gemini-2.5-flash",
        "citations": [],
    }

    assert captured["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.5-flash:generateContent"
    )
    headers = captured["headers"]
    assert isinstance(headers, dict)
    assert headers["x-goog-api-key"] == "gem-secret-key"

    body = captured["body"]
    assert isinstance(body, dict)
    assert "systemInstruction" in body
    generation_config = body["generationConfig"]
    assert generation_config["responseMimeType"] == "application/json"
    schema = generation_config["responseSchema"]
    assert schema["type"] == "OBJECT"
    assert "key_points" in schema["properties"]
    assert "reasoning_steps" not in schema["properties"]


def test_ask_openai_compatible_happy_path(client: TestClient) -> None:
    """POST /api/v1/ask supports OpenAI-compatible APIs with strict json_schema format."""
    captured: dict[str, object] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))

        model_payload = {
            "answer": "Set an explicit httpx.Timeout so stalled upstream calls fail fast.",
            "confidence": "medium",
            "key_points": [
                "Unbounded network calls can exhaust worker concurrency.",
                "Explicit timeouts turn hangs into predictable 504 responses.",
            ],
            "suggested_next_actions": [
                "Tune LLM_TIMEOUT_SECONDS per deployment environment.",
            ],
        }
        return httpx.Response(
            status_code=200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(model_payload),
                        }
                    }
                ]
            },
        )

    settings = _make_settings(
        llm_provider="openai-compatible",
        llm_model="gpt-4o-mini",
        llm_api_key="oa-secret-key",
    )
    mock_client = OpenAICompatibleLLMClient(
        settings=settings,
        transport=httpx.MockTransport(handler),
    )
    app.dependency_overrides[get_llm_client] = lambda: mock_client

    response = client.post(
        "/api/v1/ask",
        json={"question": "Why configure an explicit HTTP timeout for LLM calls?"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "openai-compatible"
    assert data["model"] == "gpt-4o-mini"
    assert data["confidence"] == "medium"
    assert len(data["key_points"]) == 2

    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    headers = captured["headers"]
    assert isinstance(headers, dict)
    assert headers["authorization"] == "Bearer oa-secret-key"

    body = captured["body"]
    assert isinstance(body, dict)
    response_format = body["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    schema = response_format["json_schema"]["schema"]
    assert "key_points" in schema["properties"]
    assert "reasoning_steps" not in schema["properties"]


def test_ask_malformed_llm_json_returns_502(client: TestClient) -> None:
    """Malformed non-JSON model output produces a clear 502 error response."""

    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "Sure! Here is the answer: {not-json"}],
                        }
                    }
                ]
            },
        )

    settings = _make_settings()
    mock_client = GeminiLLMClient(settings=settings, transport=httpx.MockTransport(handler))
    app.dependency_overrides[get_llm_client] = lambda: mock_client

    response = client.post("/api/v1/ask", json={"question": "Explain Pydantic."})

    assert response.status_code == 502
    assert response.json()["error"] == "llm_malformed_response"


def test_ask_schema_mismatch_returns_502(client: TestClient) -> None:
    """Valid JSON violating the schema (including legacy reasoning_steps) returns 502."""

    async def handler(_request: httpx.Request) -> httpx.Response:
        bad_payload = {
            "answer": "Some answer",
            "confidence": "definitely",
            "reasoning_steps": ["Step 1"],
            "suggested_next_actions": [],
        }
        return httpx.Response(
            status_code=200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": json.dumps(bad_payload)}],
                        }
                    }
                ]
            },
        )

    settings = _make_settings()
    mock_client = GeminiLLMClient(settings=settings, transport=httpx.MockTransport(handler))
    app.dependency_overrides[get_llm_client] = lambda: mock_client

    response = client.post("/api/v1/ask", json={"question": "Explain Literal types."})

    assert response.status_code == 502
    assert response.json()["error"] == "llm_malformed_response"


def test_ask_missing_api_key_returns_503(client: TestClient) -> None:
    """Missing LLM_API_KEY fails fast with 503 without calling the provider."""
    called = False

    async def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(status_code=200, json={})

    settings = _make_settings(llm_api_key=None)
    mock_client = GeminiLLMClient(settings=settings, transport=httpx.MockTransport(handler))
    app.dependency_overrides[get_llm_client] = lambda: mock_client

    response = client.post("/api/v1/ask", json={"question": "Are you configured?"})

    assert response.status_code == 503
    assert response.json()["error"] == "llm_not_configured"
    assert called is False


def test_ask_upstream_http_error_returns_502(client: TestClient) -> None:
    """Non-2xx upstream HTTP errors map cleanly to HTTP 502 llm_upstream_error."""

    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=500, text="internal upstream error")

    settings = _make_settings()
    mock_client = GeminiLLMClient(settings=settings, transport=httpx.MockTransport(handler))
    app.dependency_overrides[get_llm_client] = lambda: mock_client

    response = client.post("/api/v1/ask", json={"question": "Trigger 500."})

    assert response.status_code == 502
    assert response.json()["error"] == "llm_upstream_error"


def test_ask_timeout_returns_504(client: TestClient) -> None:
    """Upstream timeouts map cleanly to HTTP 504 llm_timeout."""

    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    settings = _make_settings(llm_timeout_seconds=1.5)
    mock_client = GeminiLLMClient(settings=settings, transport=httpx.MockTransport(handler))
    app.dependency_overrides[get_llm_client] = lambda: mock_client

    response = client.post("/api/v1/ask", json={"question": "Trigger timeout."})

    assert response.status_code == 504
    assert response.json()["error"] == "llm_timeout"


def test_ask_blank_question_returns_422(client: TestClient) -> None:
    """Whitespace-only questions are rejected by AskRequest validation with HTTP 422."""
    response = client.post("/api/v1/ask", json={"question": "   "})

    assert response.status_code == 422


def test_openapi_schema_renders(client: TestClient) -> None:
    """OpenAPI schema exposes Day 1 routes and uses key_points instead of reasoning_steps."""
    response = client.get("/openapi.json")

    assert response.status_code == 200
    spec = response.json()
    assert "/health" in spec["paths"]
    assert "/api/v1/ask" in spec["paths"]
    schemas = spec["components"]["schemas"]
    assert "AskRequest" in schemas
    assert "AskResponse" in schemas
    ask_props = schemas["AskResponse"]["properties"]
    assert "key_points" in ask_props
    assert "reasoning_steps" not in ask_props
