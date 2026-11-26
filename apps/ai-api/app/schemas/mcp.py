from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class MCPToolRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    server_name: str
    tool_name: str
    title: str | None = None
    description: str | None = None
    input_schema: dict[str, Any]
    auto_approved: bool = False


class MCPServerRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    transport: Literal["stdio", "streamable-http"]
    connected: bool
    error: str | None = None
    tools: list[MCPToolRead] = Field(default_factory=list)
