import asyncio
import logging
import math
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from typing import Any

import httpx

from app.core.config import settings
from app.db.models import AIRequest
from app.db.session import SessionLocal
from app.services import chat_settings, conversation
from app.services.openrouter import (
    OpenRouterConfigError,
    OpenRouterError,
    OpenRouterTimeoutError,
    create_completion,
)
from app.services.rate_limit import completion_limiter

logger = logging.getLogger(__name__)

# httpx logs full request URLs at INFO level, which would leak the bot token
logging.getLogger("httpx").setLevel(logging.WARNING)

TELEGRAM_API = "https://api.telegram.org"
MAX_MESSAGE_LENGTH = 4096
POLL_TIMEOUT_SECONDS = 30

START_TEXT = "Online. Send me a message and I will pass it to the model."
ERROR_TEXT = "Sorry, the model request failed. Try again later."
TIMEOUT_TEXT = "The model took too long to respond."
RATE_LIMIT_TEXT = "Too many requests. Try again in {seconds} s."
RESET_TEXT = "Context of this topic cleared."

SendFunc = Callable[[int, str, int | None], Awaitable[None]]
TypingFunc = Callable[[int, int | None], Awaitable[None]]
TYPING_REFRESH_SECONDS = 4.0


@asynccontextmanager
async def keep_typing(typing: TypingFunc | None, chat_id: int, thread_id: int | None = None):
    # Telegram shows the "typing" status for ~5 seconds, so it has to be refreshed
    if typing is None:
        yield
        return

    async def loop() -> None:
        while True:
            try:
                await typing(chat_id, thread_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Telegram typing action failed: %s", type(exc).__name__)
            await asyncio.sleep(TYPING_REFRESH_SECONDS)

    task = asyncio.create_task(loop())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def save_request(prompt: str, answer: str, model: str, cost, total_tokens) -> None:
    with SessionLocal() as db:
        db.add(
            AIRequest(
                prompt=prompt,
                answer=answer,
                model=model,
                cost=cost,
                total_tokens=total_tokens,
            )
        )
        db.commit()


MODEL_PRESETS = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "google/gemma-4-31b-it:free",
    "deepseek/deepseek-v4-flash",
    "qwen/qwen3.7-flash",
    "anthropic/claude-haiku-5.5",
    "mistralai/mistral-small-3.2-24b-instruct",
    "openai/gpt-5-nano",
]


# The model is stored per topic; topics without a stored model use the default
def handle_model_command(argument: str, chat_id: int, thread_id: int | None) -> str:
    if argument in ("reset", "default"):
        chat_settings.set_model(chat_id, thread_id, None)
    elif argument:
        if argument.isdigit() and 1 <= int(argument) <= len(MODEL_PRESETS):
            chat_settings.set_model(chat_id, thread_id, MODEL_PRESETS[int(argument) - 1])
        elif "/" in argument and " " not in argument and len(argument) <= 100:
            chat_settings.set_model(chat_id, thread_id, argument)
        else:
            return "Unknown model. Send /model to see the list."

    current = chat_settings.get_model(chat_id, thread_id) or settings.default_ai_model
    lines = [f"Current model: {current}", "", "Presets:"]
    lines += [f"{i}. {model}" for i, model in enumerate(MODEL_PRESETS, start=1)]
    lines += [
        "",
        "/model <number> or /model <provider/model-id> to switch, /model reset for default.",
    ]
    return "\n".join(lines)


def split_message(text: str, limit: int = MAX_MESSAGE_LENGTH) -> list[str]:
    """Splits text into chunks within Telegram's limit, preferring paragraph/line/word breaks."""
    parts = []
    rest = text
    while len(rest) > limit:
        window = rest[:limit]
        cut = max(window.rfind("\n\n"), window.rfind("\n"), window.rfind(" "))
        if cut < limit // 2:
            cut = limit
        parts.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip("\n ")
    parts.append(rest)
    return [part for part in parts if part]


def with_thread(payload: dict[str, Any], thread_id: int | None) -> dict[str, Any]:
    # replies must carry the topic id, otherwise they land in the general topic
    if thread_id is not None:
        payload["message_thread_id"] = thread_id
    return payload


async def handle_update(
    update: dict[str, Any],
    send: SendFunc,
    allowed_user_id: int,
    typing: TypingFunc | None = None,
) -> None:
    message = update.get("message")
    if not isinstance(message, dict):
        return

    sender = message.get("from") or {}
    chat = message.get("chat") or {}
    text = message.get("text")
    chat_id = chat.get("id")
    thread_id = message.get("message_thread_id")
    if not isinstance(thread_id, int):
        thread_id = None

    if sender.get("id") != allowed_user_id:
        logger.warning("Ignored Telegram message from unauthorized user id=%s", sender.get("id"))
        return

    if not isinstance(text, str) or not text.strip() or not isinstance(chat_id, int):
        return

    if text.strip() == "/start":
        await send(chat_id, START_TEXT, thread_id)
        return

    command, _, argument = text.strip().partition(" ")
    if command == "/model" or command.startswith("/model@"):
        reply = await asyncio.to_thread(handle_model_command, argument.strip(), chat_id, thread_id)
        await send(chat_id, reply, thread_id)
        return

    if command in ("/reset", "/new") or command.startswith(("/reset@", "/new@")):
        await asyncio.to_thread(conversation.clear_history, chat_id, thread_id)
        await send(chat_id, RESET_TEXT, thread_id)
        return

    wait = completion_limiter.check("telegram")
    if wait > 0:
        await send(chat_id, RATE_LIMIT_TEXT.format(seconds=math.ceil(wait)), thread_id)
        return

    try:
        async with keep_typing(typing, chat_id, thread_id):
            history = await asyncio.to_thread(conversation.get_history, chat_id, thread_id)
            model = await asyncio.to_thread(chat_settings.get_model, chat_id, thread_id)
            result = await create_completion(prompt=text, model=model, history=history)
    except OpenRouterTimeoutError:
        await send(chat_id, TIMEOUT_TEXT, thread_id)
        return
    except OpenRouterConfigError:
        logger.error("OpenRouter is not configured")
        await send(chat_id, ERROR_TEXT, thread_id)
        return
    except OpenRouterError:
        await send(chat_id, ERROR_TEXT, thread_id)
        return

    await asyncio.to_thread(
        save_request, text, result.answer, result.model, result.cost, result.total_tokens
    )
    if result.answer:
        await asyncio.to_thread(conversation.add_turn, chat_id, thread_id, text, result.answer)
    await send(chat_id, result.answer or "(empty answer)", thread_id)


async def poll_forever() -> None:
    token = settings.telegram_bot_token
    allowed_user_id = settings.telegram_allowed_user_id
    base_url = f"{TELEGRAM_API}/bot{token}"
    offset: int | None = None
    backoff = 1.0

    async with httpx.AsyncClient(timeout=POLL_TIMEOUT_SECONDS + 10) as client:

        async def send(chat_id: int, text: str, thread_id: int | None) -> None:
            for part in split_message(text):
                await client.post(
                    f"{base_url}/sendMessage",
                    json=with_thread({"chat_id": chat_id, "text": part}, thread_id),
                )

        async def typing(chat_id: int, thread_id: int | None) -> None:
            await client.post(
                f"{base_url}/sendChatAction",
                json=with_thread({"chat_id": chat_id, "action": "typing"}, thread_id),
            )

        logger.info("Telegram polling started")
        while True:
            try:
                params: dict[str, Any] = {"timeout": POLL_TIMEOUT_SECONDS}
                if offset is not None:
                    params["offset"] = offset
                response = await client.get(f"{base_url}/getUpdates", params=params)
                response.raise_for_status()
                updates = response.json().get("result", [])
                backoff = 1.0
            except Exception as exc:  # noqa: BLE001
                # exception text can contain the URL with the token, so log only the type
                logger.warning("Telegram polling error: %s", type(exc).__name__)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60.0)
                continue

            for update in updates:
                offset = update["update_id"] + 1
                try:
                    await handle_update(update, send, allowed_user_id, typing)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Telegram update handling failed: %s", type(exc).__name__)


def telegram_enabled() -> bool:
    return bool(settings.telegram_bot_token) and settings.telegram_allowed_user_id is not None
