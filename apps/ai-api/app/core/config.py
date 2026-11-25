from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "AI Lab API"
    app_version: str = "0.1.0"
    database_url: str

    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    default_ai_model: str = "nvidia/nemotron-3-ultra-550b-a55b:free"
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

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
