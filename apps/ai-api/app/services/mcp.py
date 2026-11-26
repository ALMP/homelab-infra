import asyncio
import logging
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

from app.core.config import MCPServerConfig, MCPStdioServer, settings
from app.schemas.mcp import MCPServerRead, MCPToolRead

logger = logging.getLogger(__name__)


@dataclass
class _Connection:
    client: Any
    stack: AsyncExitStack
    tool_names: dict[str, str]


class MCPToolUnavailableError(Exception):
    """Raised when a requested MCP tool is not connected or not available."""


class MCPConnectionManager:
    def __init__(self) -> None:
        self._connections: dict[str, _Connection] = {}
        self._servers: dict[str, MCPServerRead] = {}

    async def start(self) -> None:
        if self._connections or self._servers:
            await self.stop()

        for config in settings.mcp_servers:
            stack: AsyncExitStack | None = None
            try:
                async with asyncio.timeout(settings.mcp_connect_timeout_seconds):
                    stack, client = await self._open(config)
                    result = await client.list_tools()
            except Exception as exc:  # noqa: BLE001
                if stack is not None:
                    try:
                        await stack.aclose()
                    except Exception as close_exc:  # noqa: BLE001
                        logger.warning(
                            "MCP server '%s' cleanup failed: %s",
                            config.name,
                            type(close_exc).__name__,
                        )
                logger.warning("MCP server '%s' unavailable: %s", config.name, type(exc).__name__)
                self._servers[config.name] = MCPServerRead(
                    name=config.name,
                    transport=config.transport,
                    connected=False,
                    error=type(exc).__name__,
                )
                continue

            tools = [
                MCPToolRead(
                    name=f"{config.name}/{tool.name}",
                    server_name=config.name,
                    tool_name=tool.name,
                    title=tool.title,
                    description=tool.description,
                    input_schema=tool.input_schema,
                    auto_approved=f"{config.name}/{tool.name}" in settings.mcp_auto_tools,
                )
                for tool in result.tools
            ]
            self._connections[config.name] = _Connection(
                client=client,
                stack=stack,
                tool_names={tool.name: tool.tool_name for tool in tools},
            )
            self._servers[config.name] = MCPServerRead(
                name=config.name,
                transport=config.transport,
                connected=True,
                tools=tools,
            )
            logger.info("MCP server '%s' connected with %s tools", config.name, len(tools))

    async def _open(self, config: MCPServerConfig) -> tuple[AsyncExitStack, Any]:
        from mcp import Client

        stack = AsyncExitStack()
        await stack.__aenter__()
        try:
            if isinstance(config, MCPStdioServer):
                from mcp import StdioServerParameters

                client = await stack.enter_async_context(
                    Client(
                        StdioServerParameters(
                            command=config.command,
                            args=config.args,
                            env=config.env or None,
                        )
                    )
                )
            else:
                import httpx2
                from mcp.client.streamable_http import streamable_http_client

                http_client = await stack.enter_async_context(
                    httpx2.AsyncClient(
                        headers=config.headers,
                        timeout=httpx2.Timeout(
                            settings.mcp_connect_timeout_seconds,
                            read=settings.mcp_tool_timeout_seconds,
                        ),
                    )
                )
                transport = streamable_http_client(str(config.url), http_client=http_client)
                client = await stack.enter_async_context(Client(transport))
        except BaseException:
            await stack.aclose()
            raise
        return stack, client

    def list_servers(self) -> list[MCPServerRead]:
        return list(self._servers.values())

    def list_tools(self) -> list[MCPToolRead]:
        return [tool for server in self._servers.values() for tool in server.tools]

    async def call_tool(self, qualified_name: str, arguments: dict[str, Any]) -> Any:
        server_name = qualified_name.partition("/")[0]
        connection = self._connections.get(server_name)
        if connection is None or qualified_name not in connection.tool_names:
            raise MCPToolUnavailableError(f"MCP tool '{qualified_name}' is not available")

        async with asyncio.timeout(settings.mcp_tool_timeout_seconds):
            return await connection.client.call_tool(
                connection.tool_names[qualified_name],
                arguments,
            )

    async def stop(self) -> None:
        for name, connection in self._connections.items():
            try:
                await connection.stack.aclose()
            except Exception as exc:  # noqa: BLE001
                logger.warning("MCP server '%s' shutdown failed: %s", name, type(exc).__name__)
        self._connections.clear()
        self._servers.clear()


mcp_manager = MCPConnectionManager()
