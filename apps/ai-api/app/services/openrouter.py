import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import urlsplit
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
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class CompletionResult:
    answer: str
    model: str
    cost: Decimal | None
    total_tokens: int | None
    tool_calls: list[ToolCall] | None = None
    citations: tuple[str, ...] = ()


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
        message = payload["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise OpenRouterProviderError("Unexpected response format from provider") from exc
    if not isinstance(message, dict):
        raise OpenRouterProviderError("Unexpected response format from provider")

    raw_tool_calls = message.get("tool_calls", [])
    if not isinstance(raw_tool_calls, list):
        raise OpenRouterProviderError("Provider returned invalid tool calls")

    tool_calls = []
    for raw_tool_call in raw_tool_calls:
        try:
            call_id = raw_tool_call["id"]
            function = raw_tool_call["function"]
            name = function["name"]
            raw_arguments = function.get("arguments", "{}")
            arguments = (
                json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise OpenRouterProviderError("Provider returned invalid tool calls") from exc
        if (
            not isinstance(call_id, str)
            or not call_id
            or not isinstance(name, str)
            or not name
            or not isinstance(arguments, dict)
        ):
            raise OpenRouterProviderError("Provider returned invalid tool calls")
        tool_calls.append(ToolCall(id=call_id, name=name, arguments=arguments))

    content = message.get("content")
    if content is None and tool_calls:
        answer = ""
    elif isinstance(content, str):
        answer = content
    else:
        raise OpenRouterProviderError("Provider returned an empty or non-text answer")

    usage = payload.get("usage")
    if not isinstance(usage, dict):
        usage = {}

    citations = []
    annotations = message.get("annotations", [])
    if isinstance(annotations, list):
        for annotation in annotations:
            if isinstance(annotation, dict) and annotation.get("type") == "url_citation":
                citation = annotation.get("url_citation")
                if isinstance(citation, dict):
                    url = citation.get("url")
                    if isinstance(url, str) and not any(char.isspace() for char in url):
                        try:
                            parsed = urlsplit(url)
                        except ValueError:
                            continue
                        if (
                            parsed.scheme in {"http", "https"}
                            and parsed.netloc
                            and url not in citations
                        ):
                            citations.append(url)

    model = payload.get("model")
    return CompletionResult(
        answer=answer,
        model=model if isinstance(model, str) and model else requested_model,
        cost=_parse_cost(usage),
        total_tokens=_parse_tokens(usage),
        tool_calls=tool_calls or None,
        citations=tuple(citations),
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


async def _post_with_retries(
    body: dict[str, Any], headers: dict[str, str], max_retries: int | None = None
) -> httpx.Response:
    """Retries temporary failures (429, 5xx gateway errors, connection errors) with backoff.

    Timeouts are not retried because each attempt can already take a long time.
    """
    attempt = 0
    retry_limit = settings.openrouter_max_retries if max_retries is None else max_retries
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
                if attempt >= retry_limit:
                    raise OpenRouterProviderError("Could not reach OpenRouter") from exc
            else:
                if response.status_code not in RETRYABLE_STATUSES or attempt >= retry_limit:
                    return response
                logger.warning("OpenRouter returned HTTP %s, retrying", response.status_code)

            await asyncio.sleep(_retry_delay(response, attempt))
            attempt += 1


async def create_completion(
    prompt: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    history: list[dict[str, Any]] | None = None,
    messages: list[dict[str, Any]] | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    parallel_tool_calls: bool | None = None,
    web_search: bool = False,
) -> CompletionResult:
    if not settings.openrouter_api_key:
        raise OpenRouterConfigError("OpenRouter API key is not configured")

    selected_model = model or settings.default_ai_model
    if ":online" in selected_model.lower():
        raise OpenRouterConfigError("Online model variants bypass web-search approval")
    if messages is None:
        if prompt is None:
            raise OpenRouterProviderError("A prompt or message list is required")
        request_messages = [*(history or []), {"role": "user", "content": prompt}]
    else:
        request_messages = [dict(message) for message in messages]
    context = None if web_search else build_context_message()
    if context:
        if request_messages and request_messages[0].get("role") == "system":
            system_content = request_messages[0].get("content")
            request_messages[0] = {
                "role": "system",
                "content": f"{context}\n\n{system_content}" if system_content else context,
            }
        else:
            request_messages.insert(0, {"role": "system", "content": context})
    body: dict[str, Any] = {"model": selected_model, "messages": request_messages}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = tool_choice or "auto"
        if parallel_tool_calls is not None:
            body["parallel_tool_calls"] = parallel_tool_calls
    if temperature is not None:
        body["temperature"] = temperature
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if web_search:
        body["plugins"] = [{"id": "web", "engine": "exa", "max_results": 5}]

    headers = {"Authorization": f"Bearer {settings.openrouter_api_key}"}

    if web_search:
        response = await _post_with_retries(body, headers, max_retries=0)
    else:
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
