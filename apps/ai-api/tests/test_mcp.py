import json
from contextlib import AsyncExitStack

import pytest
from mcp import Client
from mcp.server import MCPServer
from pydantic import ValidationError

from app.core.config import MCPStdioServer, MCPStreamableHTTPServer, Settings
from app.services import mcp as mcp_service

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_settings_parse_mcp_servers_from_environment(monkeypatch):
    monkeypatch.setenv(
        "MCP_SERVERS",
        json.dumps(
            [
                {
                    "transport": "streamable-http",
                    "name": "catalog",
                    "url": "https://mcp.example.com/mcp",
                    "headers": {"Authorization": "Bearer test-secret"},
                }
            ]
        ),
    )

    settings = Settings(database_url="sqlite:///:memory:", _env_file=None)

    assert len(settings.mcp_servers) == 1
    assert settings.mcp_servers[0].name == "catalog"
    assert str(settings.mcp_servers[0].url) == "https://mcp.example.com/mcp"


def test_http_server_rejects_credentials_in_url():
    with pytest.raises(ValidationError, match="credentials"):
        MCPStreamableHTTPServer(
            transport="streamable-http",
            name="catalog",
            url="https://user:password@mcp.example.com/mcp",
        )


def test_settings_reject_duplicate_mcp_server_names():
    server = {
        "transport": "stdio",
        "name": "local",
        "command": "python",
    }

    with pytest.raises(ValidationError, match="unique"):
        Settings(
            database_url="sqlite:///:memory:",
            _env_file=None,
            mcp_servers=[server, server],
        )


async def test_manager_discovers_tools_and_calls_them(monkeypatch):
    mcp_server = MCPServer("calculator")

    @mcp_server.tool()
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    config = MCPStdioServer(transport="stdio", name="calc", command="not-run")
    manager = mcp_service.MCPConnectionManager()
    monkeypatch.setattr(mcp_service.settings, "mcp_servers", [config])
    monkeypatch.setattr(mcp_service.settings, "mcp_auto_tools", ["calc/add"])

    async def open_in_memory(_config):
        stack = AsyncExitStack()
        await stack.__aenter__()
        client = await stack.enter_async_context(Client(mcp_server))
        return stack, client

    monkeypatch.setattr(manager, "_open", open_in_memory)

    await manager.start()

    servers = manager.list_servers()
    assert len(servers) == 1
    assert servers[0].connected is True
    assert servers[0].tools[0].name == "calc/add"
    assert servers[0].tools[0].auto_approved is True
    assert servers[0].tools[0].input_schema["required"] == ["a", "b"]

    result = await manager.call_tool("calc/add", {"a": 2, "b": 3})
    assert result.structured_content == {"result": 5}

    with pytest.raises(mcp_service.MCPToolUnavailableError):
        await manager.call_tool("calc/missing", {})

    await manager.stop()
    assert manager.list_servers() == []


async def test_unavailable_server_is_reported_without_leaking_error_details(monkeypatch, caplog):
    config = MCPStdioServer(transport="stdio", name="local", command="not-run")
    manager = mcp_service.MCPConnectionManager()
    monkeypatch.setattr(mcp_service.settings, "mcp_servers", [config])

    async def fail_to_open(_config):
        raise ConnectionError("contains-secret")

    monkeypatch.setattr(manager, "_open", fail_to_open)

    await manager.start()

    server = manager.list_servers()[0]
    assert server.connected is False
    assert server.error == "ConnectionError"
    assert "contains-secret" not in caplog.text


async def test_server_status_endpoint_is_empty_without_configuration(client):
    response = client.get("/api/v1/mcp/servers")

    assert response.status_code == 200
    assert response.json() == []
