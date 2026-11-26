from typing import Annotated, Literal

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class MCPServerBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}$")


class MCPStdioServer(MCPServerBase):
    transport: Literal["stdio"]
    command: str = Field(min_length=1)
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)

    @field_validator("command")
    @classmethod
    def command_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("MCP stdio command must not be blank")
        return value


class MCPStreamableHTTPServer(MCPServerBase):
    transport: Literal["streamable-http"]
    url: AnyHttpUrl
    headers: dict[str, str] = Field(default_factory=dict)

    @field_validator("url")
    @classmethod
    def url_must_not_contain_credentials(cls, value: AnyHttpUrl) -> AnyHttpUrl:
        if value.username or value.password:
            raise ValueError("MCP credentials must be provided in headers, not in the URL")
        return value


MCPServerConfig = Annotated[
    MCPStdioServer | MCPStreamableHTTPServer,
    Field(discriminator="transport"),
]


class Settings(BaseSettings):
    app_name: str = "AI Lab API"
    app_version: str = "0.1.0"
    database_url: str

    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    default_ai_model: str = "deepseek/deepseek-v4-flash"
    openrouter_timeout_seconds: float = 60.0
    openrouter_max_retries: int = 2
    openrouter_retry_backoff_seconds: float = 1.0

    # Requests per minute; 0 disables the limit
    rate_limit_per_minute: int = 10

    # Messages (user + assistant) of a Telegram topic sent to the model as context; 0 disables
    conversation_history_messages: int = 20

    # TODO: fetch the user's location dynamically instead of a fixed setting.
    user_location: str = "Kraków, Poland"
    user_timezone: str = "Europe/Warsaw"

    telegram_bot_token: str = ""
    telegram_allowed_user_id: int | None = None

    mcp_servers: list[MCPServerConfig] = Field(default_factory=list, max_length=8)
    mcp_auto_tools: list[str] = Field(default_factory=list, max_length=32)
    mcp_connect_timeout_seconds: float = Field(default=10.0, gt=0, le=60)
    mcp_tool_timeout_seconds: float = Field(default=30.0, gt=0, le=300)

    @model_validator(mode="after")
    def mcp_server_names_must_be_unique(self) -> "Settings":
        names = [server.name for server in self.mcp_servers]
        if len(names) != len(set(names)):
            raise ValueError("MCP server names must be unique")
        if len(self.mcp_auto_tools) != len(set(self.mcp_auto_tools)):
            raise ValueError("MCP automatic tool names must be unique")
        return self

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
