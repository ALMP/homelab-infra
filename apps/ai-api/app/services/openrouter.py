import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)


class OpenRouterError(Exception):
    """Base error for OpenRouter failures."""


class OpenRouterConfigError(OpenRouterError):
    pass


class OpenRouterTimeoutError(OpenRouterError):
    pass


class OpenRouterProviderError(OpenRouterError):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class CompletionResult:
    answer: str
    model: str
    cost: Decimal | None
    total_tokens: int | None


def _parse_cost(usage: dict[str, Any]) -> Decimal | None:
    raw = usage.get("cost")
    if raw is None:
        return None
    try:
        return Decimal(str(raw))
    except InvalidOperation:
        return None


def _parse_tokens(usage: dict[str, Any]) -> int | None:
    raw = usage.get("total_tokens")
    return raw if isinstance(raw, int) and not isinstance(raw, bool) else None


def parse_completion(payload: Any, requested_model: str) -> CompletionResult:
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise OpenRouterProviderError("Unexpected response format from provider") from exc

    if not isinstance(content, str):
        raise OpenRouterProviderError("Provider returned an empty or non-text answer")

    usage = payload.get("usage")
    if not isinstance(usage, dict):
        usage = {}

    model = payload.get("model")
    return CompletionResult(
        answer=content,
        model=model if isinstance(model, str) and model else requested_model,
        cost=_parse_cost(usage),
        total_tokens=_parse_tokens(usage),
    )


def build_context_message() -> str | None:
    parts = []
    if settings.user_location:
        parts.append(f"The user is located in {settings.user_location}.")
    if settings.user_timezone:
        try:
            now = datetime.now(ZoneInfo(settings.user_timezone))
        except ZoneInfoNotFoundError:
            logger.warning("Unknown timezone configured")
        else:
            parts.append(
                f"Local date and time: {now:%A, %Y-%m-%d %H:%M} ({settings.user_timezone})."
            )
    if not parts:
        return None
    return (
        " ".join(parts)
        + " Use this for dates, units, currency and local context. Reply in the language of the user's message."
    )


RETRYABLE_STATUSES = {429, 502, 503, 504}
MAX_RETRY_DELAY_SECONDS = 10.0


def _retry_delay(response: httpx.Response | None, attempt: int) -> float:
    delay = settings.openrouter_retry_backoff_seconds * 2**attempt
    if response is not None:
        try:
            delay = max(delay, float(response.headers["retry-after"]))
        except (KeyError, ValueError):
            pass
    return min(delay, MAX_RETRY_DELAY_SECONDS)


async def _post_with_retries(body: dict[str, Any], headers: dict[str, str]) -> httpx.Response:
    """Retries temporary failures (429, 5xx gateway errors, connection errors) with backoff.

    Timeouts are not retried because each attempt can already take a long time.
    """
    attempt = 0
    async with httpx.AsyncClient(
        base_url=settings.openrouter_base_url,
        timeout=settings.openrouter_timeout_seconds,
    ) as client:
        while True:
            response: httpx.Response | None = None
            try:
                response = await client.post("/chat/completions", json=body, headers=headers)
            except httpx.TimeoutException as exc:
                raise OpenRouterTimeoutError("OpenRouter request timed out") from exc
            except httpx.HTTPError as exc:
                logger.warning("OpenRouter request failed: %s", type(exc).__name__)
                if attempt >= settings.openrouter_max_retries:
                    raise OpenRouterProviderError("Could not reach OpenRouter") from exc
            else:
                if (
                    response.status_code not in RETRYABLE_STATUSES
                    or attempt >= settings.openrouter_max_retries
                ):
                    return response
                logger.warning("OpenRouter returned HTTP %s, retrying", response.status_code)

            await asyncio.sleep(_retry_delay(response, attempt))
            attempt += 1


async def create_completion(
    prompt: str,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    history: list[dict[str, str]] | None = None,
) -> CompletionResult:
    if not settings.openrouter_api_key:
        raise OpenRouterConfigError("OpenRouter API key is not configured")

    selected_model = model or settings.default_ai_model
    messages = [*(history or []), {"role": "user", "content": prompt}]
    context = build_context_message()
    if context:
        messages.insert(0, {"role": "system", "content": context})
    body: dict[str, Any] = {"model": selected_model, "messages": messages}
    if temperature is not None:
        body["temperature"] = temperature
    if max_tokens is not None:
        body["max_tokens"] = max_tokens

    headers = {"Authorization": f"Bearer {settings.openrouter_api_key}"}

    response = await _post_with_retries(body, headers)

    if response.status_code >= 400:
        logger.warning("OpenRouter returned HTTP %s", response.status_code)
        raise OpenRouterProviderError(
            f"OpenRouter returned HTTP {response.status_code}",
            status_code=response.status_code,
        )

    try:
        payload = response.json()
    except ValueError as exc:
        raise OpenRouterProviderError("Provider returned invalid JSON") from exc

    return parse_completion(payload, selected_model)
