import asyncio
import json

import httpx
import pytest

from app.core.config import settings
from app.services import openrouter, rate_limit

RUN_URL = "/api/v1/ai-requests/run"


def test_completion_sends_tool_call_fields(mock_openrouter):
    install, _ = mock_openrouter
    seen = {}
    tools = [
        {
            "type": "function",
            "function": {
                "name": "mcp_tool_0",
                "description": "Search the catalog.",
                "parameters": {"type": "object"},
            },
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.read())
        return httpx.Response(200, json={"choices": [{"message": {"content": "Found it."}}]})

    install(handler)

    result = asyncio.run(
        openrouter.create_completion(
            messages=[{"role": "user", "content": "Find Dune"}],
            tools=tools,
            tool_choice="auto",
            parallel_tool_calls=False,
        )
    )

    assert result.answer == "Found it."
    assert seen["body"]["tools"] == tools
    assert seen["body"]["tool_choice"] == "auto"
    assert seen["body"]["parallel_tool_calls"] is False


def test_parse_completion_supports_tool_calls():
    result = openrouter.parse_completion(
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": "mcp_tool_0",
                                    "arguments": '{"query":"Dune"}',
                                },
                            }
                        ],
                    }
                }
            ]
        },
        "model/test",
    )

    assert result.answer == ""
    assert result.tool_calls == [openrouter.ToolCall("call-1", "mcp_tool_0", {"query": "Dune"})]


def test_web_search_sends_only_approved_query_and_extracts_citations(mock_openrouter):
    install, _ = mock_openrouter
    seen = []

    def handler(request):
        seen.append(json.loads(request.read()))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "Found it.",
                            "annotations": [
                                {
                                    "type": "url_citation",
                                    "url_citation": {"url": "https://example.com/mod"},
                                },
                                {
                                    "type": "url_citation",
                                    "url_citation": {"url": "javascript:alert(1)"},
                                },
                            ],
                        }
                    }
                ],
            },
        )

    install(handler)
    messages = [{"role": "user", "content": "GTA V bike trainer mod"}]
    result = asyncio.run(openrouter.create_completion(messages=messages, web_search=True))
    assert seen[0]["messages"] == messages
    assert seen[0]["plugins"] == [{"id": "web", "engine": "exa", "max_results": 5}]
    assert result.citations == ("https://example.com/mod",)


def test_web_search_does_not_retry_billable_request(mock_openrouter):
    install, _ = mock_openrouter
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(503)

    install(handler)
    with pytest.raises(openrouter.OpenRouterProviderError):
        asyncio.run(openrouter.create_completion(prompt="query", web_search=True))
    assert len(seen) == 1


def test_online_model_variant_cannot_bypass_search_approval(mock_openrouter):
    with pytest.raises(openrouter.OpenRouterConfigError):
        asyncio.run(openrouter.create_completion(prompt="query", model="model/test:online"))


def test_parse_completion_rejects_invalid_tool_arguments():
    with pytest.raises(openrouter.OpenRouterProviderError, match="invalid tool calls"):
        openrouter.parse_completion(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "function": {
                                        "name": "mcp_tool_0",
                                        "arguments": '["not", "an", "object"]',
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            "model/test",
        )


@pytest.fixture
def mock_openrouter(monkeypatch):
    monkeypatch.setattr(settings, "openrouter_api_key", "test-key")
    monkeypatch.setattr(settings, "openrouter_retry_backoff_seconds", 0)
    captured = {}

    def install(handler):
        real_client = httpx.AsyncClient

        def factory(**kwargs):
            return real_client(transport=httpx.MockTransport(handler), **kwargs)

        monkeypatch.setattr(openrouter.httpx, "AsyncClient", factory)

    return install, captured


def test_run_sends_location_context(client, mock_openrouter):
    install, _ = mock_openrouter
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.read())
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    install(handler)
    client.post(RUN_URL, json={"prompt": "Hi"})

    system, user = seen["body"]["messages"]
    assert system["role"] == "system"
    assert "Kraków, Poland" in system["content"]
    assert "Europe/Warsaw" in system["content"]
    assert user == {"role": "user", "content": "Hi"}


def test_run_success_saves_result(client, mock_openrouter):
    install, _ = mock_openrouter
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["body"] = request.read()
        return httpx.Response(
            200,
            json={
                "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
                "choices": [{"message": {"content": "Hello!"}}],
                "usage": {"total_tokens": 12, "cost": 0},
            },
        )

    install(handler)

    response = client.post(RUN_URL, json={"prompt": "Hi", "temperature": 0.2, "max_tokens": 50})

    assert response.status_code == 201
    data = response.json()
    assert data["answer"] == "Hello!"
    assert data["model"] == "nvidia/nemotron-3-ultra-550b-a55b:free"
    assert data["total_tokens"] == 12
    assert float(data["cost"]) == 0
    assert "test-key" not in response.text
    assert seen["auth"] == "Bearer test-key"
    assert b'"max_tokens":50' in seen["body"]

    saved = client.get(f"/api/v1/ai-requests/{data['id']}").json()
    assert saved["prompt"] == "Hi"
    assert saved["answer"] == "Hello!"


def test_run_without_usage_stores_none(client, mock_openrouter):
    install, _ = mock_openrouter
    install(lambda request: httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}))

    response = client.post(RUN_URL, json={"prompt": "Hi", "model": "custom/model"})

    assert response.status_code == 201
    data = response.json()
    assert data["model"] == "custom/model"
    assert data["cost"] is None
    assert data["total_tokens"] is None


def test_run_retries_temporary_errors(client, mock_openrouter):
    install, _ = mock_openrouter
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(503)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    install(handler)

    assert client.post(RUN_URL, json={"prompt": "Hi"}).status_code == 201
    assert len(calls) == 3


def test_run_gives_up_after_max_retries(client, mock_openrouter):
    install, _ = mock_openrouter
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(429)

    install(handler)

    assert client.post(RUN_URL, json={"prompt": "Hi"}).status_code == 502
    assert len(calls) == settings.openrouter_max_retries + 1


def test_run_does_not_retry_client_errors(client, mock_openrouter):
    install, _ = mock_openrouter
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(401)

    install(handler)

    assert client.post(RUN_URL, json={"prompt": "Hi"}).status_code == 502
    assert len(calls) == 1


def test_run_rate_limited_returns_429(client, mock_openrouter, monkeypatch):
    install, _ = mock_openrouter
    install(lambda request: httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}))
    monkeypatch.setattr(rate_limit.completion_limiter, "limit", 1)

    assert client.post(RUN_URL, json={"prompt": "Hi"}).status_code == 201
    response = client.post(RUN_URL, json={"prompt": "Hi"})

    assert response.status_code == 429
    assert int(response.headers["retry-after"]) >= 1


def test_run_provider_error_returns_502_and_saves_nothing(client, mock_openrouter):
    install, _ = mock_openrouter
    install(lambda request: httpx.Response(429, json={"error": {"message": "rate limited"}}))

    response = client.post(RUN_URL, json={"prompt": "Hi"})

    assert response.status_code == 502
    assert client.get("/api/v1/ai-requests").json() == []


def test_run_timeout_returns_504(client, mock_openrouter):
    install, _ = mock_openrouter

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=request)

    install(handler)

    assert client.post(RUN_URL, json={"prompt": "Hi"}).status_code == 504


def test_run_invalid_response_returns_502(client, mock_openrouter):
    install, _ = mock_openrouter
    install(lambda request: httpx.Response(200, json={"unexpected": True}))

    assert client.post(RUN_URL, json={"prompt": "Hi"}).status_code == 502


def test_run_without_api_key_returns_503(client, monkeypatch):
    monkeypatch.setattr(settings, "openrouter_api_key", "")

    assert client.post(RUN_URL, json={"prompt": "Hi"}).status_code == 503
