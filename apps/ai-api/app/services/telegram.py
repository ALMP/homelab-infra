import asyncio
import html
import json
import logging
import math
import re
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from html.parser import HTMLParser
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from markdown_it import MarkdownIt
from sqlalchemy import update

from app.core.config import settings
from app.db.models import AIRequest
from app.db.session import SessionLocal
from app.services import chat_settings, conversation
from app.services.agent import (
    AgentFinalizationError,
    AgentOutcome,
    PlanApprovalRequest,
    ToolExecution,
    approval_prompt,
    approve_plan,
    approve_tool_call,
    pending_approvals,
    run_agent,
)
from app.services.openrouter import (
    OpenRouterConfigError,
    OpenRouterError,
    OpenRouterTimeoutError,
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
APPROVAL_USAGE_TEXT = "Use /approve <id> or /deny <id>."
NO_PENDING_APPROVAL_TEXT = "No matching pending plan or action; it may have expired."
PENDING_ACTION_TEXT = (
    "Resolve the pending MCP plan or action with /approve <id> or /deny <id> first."
)
APPROVAL_LIMIT_TEXT = "Too many pending approvals. Resolve one before requesting another."
APPROVAL_ACCEPTED_TEXT = "Approval accepted. Continuing the approved work."
ACTION_CANCELLED_TEXT = "Cancelled. The pending plan or action was not executed."
TOOL_FINALIZATION_ERROR_TEXT = (
    "A tool ran, but I couldn't produce the final answer. Check the tool result before retrying."
)

SendFunc = Callable[[int, str, int | None], Awaitable[None]]
FeedbackSendFunc = Callable[[int, str, int | None, int], Awaitable[None]]
ApprovalSendFunc = Callable[[int, str, int | None, str], Awaitable[None]]
DecisionEditFunc = Callable[[int, dict[str, Any], str], Awaitable[bool]]
CallbackAnswerFunc = Callable[[str, str | None], Awaitable[None]]
TypingFunc = Callable[[int, int | None], Awaitable[None]]
TYPING_REFRESH_SECONDS = 4.0
MARKDOWN = MarkdownIt("default", {"html": False, "linkify": False, "typographer": False})


class TelegramHTMLRenderer(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.open_tags: list[tuple[str, str | None]] = []
        self.list_stack: list[tuple[str, int]] = []
        self.table_cells: list[int] = []

    def _newline(self) -> None:
        if self.parts and not self.parts[-1].endswith("\n"):
            self.parts.append("\n")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        output_tag: str | None = None
        prefix = ""
        if tag in {"p", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "ul", "ol"}:
            self._newline()
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6", "strong"}:
            output_tag = "b"
        elif tag in {"em"}:
            output_tag = "i"
        elif tag in {"del", "s"}:
            output_tag = "s"
        elif tag in {"b", "i", "u", "s", "code", "pre", "blockquote"}:
            output_tag = tag
        elif tag == "a":
            href = attributes.get("href") or ""
            parsed_url = urlsplit(href)
            if parsed_url.scheme.lower() in {"http", "https"} and parsed_url.netloc:
                output_tag = "a"
                prefix = f' href="{html.escape(href, quote=True)}"'
        elif tag in {"ul", "ol"}:
            start = attributes.get("start", "1")
            try:
                first = int(start)
            except (TypeError, ValueError):
                first = 1
            self.list_stack.append((tag, first))
        elif tag == "li":
            if self.list_stack:
                list_type, number = self.list_stack[-1]
                if list_type == "ol":
                    self.parts.append(f"{number}. ")
                    self.list_stack[-1] = (list_type, number + 1)
                else:
                    self.parts.append("\u2022 ")
        elif tag == "tr":
            self._newline()
            self.table_cells.append(0)
        elif tag in {"td", "th"}:
            if self.table_cells:
                if self.table_cells[-1]:
                    self.parts.append(" · ")
                self.table_cells[-1] += 1
            if tag == "th":
                output_tag = "b"
        elif tag == "br":
            self._newline()
        elif tag == "hr":
            self._newline()
            self.parts.append("────────")
            self._newline()
        elif tag == "img":
            self.parts.append(html.escape(attributes.get("alt") or "", quote=False))

        if output_tag is not None:
            self.parts.append(f"<{output_tag}{prefix}>")
        if tag not in {"br", "hr", "img"}:
            self.open_tags.append((tag, output_tag))

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self.open_tags) - 1, -1, -1):
            source_tag, output_tag = self.open_tags[index]
            if source_tag == tag:
                if output_tag is not None:
                    self.parts.append(f"</{output_tag}>")
                del self.open_tags[index:]
                break

        if tag in {"ul", "ol"} and self.list_stack:
            self.list_stack.pop()
        elif tag == "tr" and self.table_cells:
            self.table_cells.pop()
        if tag in {
            "p",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "li",
            "tr",
            "blockquote",
            "pre",
            "ul",
            "ol",
            "table",
        }:
            self._newline()

    def handle_data(self, data: str) -> None:
        if not data.strip():
            return
        self.parts.append(html.escape(data, quote=False))


def format_telegram_html(text: str) -> str:
    """Render model Markdown as Telegram-safe HTML, escaping raw HTML and unsafe links."""
    rendered = MARKDOWN.render(text)
    parser = TelegramHTMLRenderer()
    parser.feed(rendered)
    parser.close()
    return re.sub(r"\n{3,}", "\n\n", "".join(parser.parts)).strip()


def telegram_message_payload(
    text: str,
    thread_id: int | None = None,
    reply_markup: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = with_thread(
        {"text": format_telegram_html(text), "parse_mode": "HTML"},
        thread_id,
    )
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup
    return payload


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


def save_request(
    prompt: str,
    answer: str,
    model: str,
    cost,
    total_tokens,
    tool_executions: list[ToolExecution] | None = None,
) -> int:
    with SessionLocal() as db:
        request = AIRequest(
            prompt=prompt,
            answer=answer,
            model=model,
            cost=cost,
            total_tokens=total_tokens,
            tool_executions=[
                {"name": execution.name, "status": execution.status}
                for execution in tool_executions or []
            ],
        )
        db.add(request)
        db.flush()
        db.commit()
        return request.id


def save_feedback(request_id: int, rating: Literal["good", "bad"]) -> bool:
    with SessionLocal() as db:
        result = db.execute(
            update(AIRequest)
            .where(AIRequest.id == request_id, AIRequest.quality_rating.is_(None))
            .values(quality_rating=rating)
        )
        db.commit()
        return result.rowcount == 1


def feedback_reply_markup(request_id: int) -> dict[str, Any]:
    return {
        "inline_keyboard": [
            [
                {"text": "👍", "callback_data": f"feedback:{request_id}:good"},
                {"text": "👎", "callback_data": f"feedback:{request_id}:bad"},
            ]
        ]
    }


def approval_reply_markup(approval_id: str) -> dict[str, Any]:
    return {
        "inline_keyboard": [
            [
                {"text": "✅ Approve", "callback_data": f"approval:{approval_id}:approve"},
                {"text": "❌ Cancel", "callback_data": f"approval:{approval_id}:deny"},
            ]
        ]
    }


async def edit_decision_message(
    client: httpx.AsyncClient,
    base_url: str,
    chat_id: int,
    message: dict[str, Any],
    decision: str,
) -> bool:
    message_id = message.get("message_id")
    if not isinstance(message_id, int) or isinstance(message_id, bool) or message_id <= 0:
        raise ValueError("Decision message has no valid message id")
    payload: dict[str, Any] = {
        "chat_id": chat_id,
        "message_id": message_id,
        "reply_markup": {"inline_keyboard": []},
    }
    original_text = message.get("text")
    text = f"{original_text}\n\n{decision}"
    if isinstance(original_text, str) and len(text.encode("utf-16-le")) // 2 <= MAX_MESSAGE_LENGTH:
        payload["text"] = text
        entities = message.get("entities")
        if isinstance(entities, list):
            payload["entities"] = entities
        method = "editMessageText"
        displayed_inline = True
    else:
        method = "editMessageReplyMarkup"
        displayed_inline = False
    response = await client.post(f"{base_url}/{method}", json=payload)
    response.raise_for_status()
    result = response.json()
    if not isinstance(result, dict) or result.get("ok") is not True:
        raise ValueError("Telegram did not confirm the decision message update")
    return displayed_inline


async def show_decision(
    chat_id: int,
    thread_id: int | None,
    message: dict[str, Any],
    decision: str,
    send: SendFunc,
    edit_decision: DecisionEditFunc | None,
) -> None:
    displayed_inline = False
    if edit_decision is not None:
        try:
            displayed_inline = await edit_decision(chat_id, message, decision)
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("Telegram decision message update failed: %s", type(exc).__name__)
    if not displayed_inline:
        try:
            await send(chat_id, decision, thread_id)
        except httpx.HTTPError as exc:
            logger.warning("Telegram decision status send failed: %s", type(exc).__name__)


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
        elif (
            "/" in argument
            and " " not in argument
            and len(argument) <= 100
            and ":online" not in argument.lower()
        ):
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
    send_feedback: FeedbackSendFunc | None = None,
    answer_callback: CallbackAnswerFunc | None = None,
    send_approval: ApprovalSendFunc | None = None,
    edit_decision: DecisionEditFunc | None = None,
) -> None:
    callback_query = update.get("callback_query")
    if isinstance(callback_query, dict):
        data = callback_query.get("data")
        if isinstance(data, str) and data.startswith("approval:"):
            await handle_approval_callback(
                callback_query,
                allowed_user_id,
                send,
                typing,
                send_feedback,
                answer_callback,
                send_approval,
                edit_decision,
            )
        else:
            await handle_feedback_callback(
                callback_query, allowed_user_id, answer_callback, send, edit_decision
            )
        return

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

    approval_key = (chat_id, thread_id)
    if command == "/approve" or command.startswith("/approve@"):
        approval_id = argument.strip()
        if not approval_id:
            await send(chat_id, APPROVAL_USAGE_TEXT, thread_id)
            return
        wait = completion_limiter.check("telegram")
        if wait > 0:
            await send(chat_id, RATE_LIMIT_TEXT.format(seconds=math.ceil(wait)), thread_id)
            return
        request = pending_approvals.take(approval_key, approval_id)
        if request is None:
            await send(chat_id, NO_PENDING_APPROVAL_TEXT, thread_id)
            return
        await send(chat_id, APPROVAL_ACCEPTED_TEXT, thread_id)
        try:
            async with keep_typing(typing, chat_id, thread_id):
                if isinstance(request, PlanApprovalRequest):
                    outcome = await approve_plan(request)
                else:
                    outcome = await approve_tool_call(request)
        except AgentFinalizationError:
            await send(chat_id, TOOL_FINALIZATION_ERROR_TEXT, thread_id)
            return
        except OpenRouterTimeoutError:
            await send(chat_id, TOOL_FINALIZATION_ERROR_TEXT, thread_id)
            return
        except OpenRouterError:
            await send(chat_id, TOOL_FINALIZATION_ERROR_TEXT, thread_id)
            return
        await send_agent_outcome(outcome, chat_id, thread_id, send, send_feedback, send_approval)
        return

    if command == "/deny" or command.startswith("/deny@"):
        approval_id = argument.strip()
        if not approval_id:
            await send(chat_id, APPROVAL_USAGE_TEXT, thread_id)
            return
        request = pending_approvals.take(approval_key, approval_id)
        if request is None:
            await send(chat_id, NO_PENDING_APPROVAL_TEXT, thread_id)
            return
        await send(chat_id, ACTION_CANCELLED_TEXT, thread_id)
        return

    if pending_approvals.has_pending(approval_key):
        await send(chat_id, PENDING_ACTION_TEXT, thread_id)
        return

    wait = completion_limiter.check("telegram")
    if wait > 0:
        await send(chat_id, RATE_LIMIT_TEXT.format(seconds=math.ceil(wait)), thread_id)
        return

    try:
        async with keep_typing(typing, chat_id, thread_id):
            history = await asyncio.to_thread(conversation.get_history, chat_id, thread_id)
            model = await asyncio.to_thread(chat_settings.get_model, chat_id, thread_id)
            outcome = await run_agent(prompt=text, model=model, history=history)
    except OpenRouterTimeoutError:
        await send(chat_id, TIMEOUT_TEXT, thread_id)
        return
    except AgentFinalizationError:
        await send(chat_id, TOOL_FINALIZATION_ERROR_TEXT, thread_id)
        return
    except OpenRouterConfigError:
        logger.error("OpenRouter is not configured")
        await send(chat_id, ERROR_TEXT, thread_id)
        return
    except OpenRouterError:
        await send(chat_id, ERROR_TEXT, thread_id)
        return

    await send_agent_outcome(outcome, chat_id, thread_id, send, send_feedback, send_approval)


async def send_agent_outcome(
    outcome: AgentOutcome,
    chat_id: int,
    thread_id: int | None,
    send: SendFunc,
    send_feedback: FeedbackSendFunc | None = None,
    send_approval: ApprovalSendFunc | None = None,
) -> None:
    if outcome.approval is not None:
        request = pending_approvals.create((chat_id, thread_id), outcome.approval)
        if request is None:
            await send(chat_id, APPROVAL_LIMIT_TEXT, thread_id)
            return
        text = approval_prompt(request)
        if outcome.tool_executions:
            text += "\n\n" + tool_execution_summary(outcome)
        if send_approval is None:
            await send(chat_id, text, thread_id)
        else:
            await send_approval(chat_id, text, thread_id, request.approval_id)
        return

    result = outcome.completion
    if result is None:
        await send(chat_id, ERROR_TEXT, thread_id)
        return
    prompt = outcome.prompt or ""
    save_kwargs: dict[str, list[ToolExecution]] = {}
    if outcome.tool_executions is not None:
        save_kwargs["tool_executions"] = outcome.tool_executions
    request_id = await asyncio.to_thread(
        save_request,
        prompt,
        result.answer,
        result.model,
        result.cost,
        result.total_tokens,
        **save_kwargs,
    )
    if result.answer:
        await asyncio.to_thread(conversation.add_turn, chat_id, thread_id, prompt, result.answer)
    text = result.answer or "(empty answer)"
    if outcome.tool_executions is not None:
        text += "\n\n" + tool_execution_summary(outcome)
    if send_feedback is None:
        await send(chat_id, text, thread_id)
    else:
        await send_feedback(chat_id, text, thread_id, request_id)


async def handle_approval_callback(
    callback_query: dict[str, Any],
    allowed_user_id: int,
    send: SendFunc,
    typing: TypingFunc | None,
    send_feedback: FeedbackSendFunc | None,
    answer_callback: CallbackAnswerFunc | None,
    send_approval: ApprovalSendFunc | None,
    edit_decision: DecisionEditFunc | None,
) -> None:
    callback_id = callback_query.get("id")
    if not isinstance(callback_id, str):
        return
    sender = callback_query.get("from")
    if not isinstance(sender, dict) or sender.get("id") != allowed_user_id:
        if answer_callback is not None:
            await answer_callback(callback_id, "Not authorized.")
        return
    data = callback_query.get("data")
    match = (
        re.fullmatch(r"approval:([0-9a-f]{12}):(approve|deny)", data)
        if isinstance(data, str)
        else None
    )
    message = callback_query.get("message")
    if match is None or not isinstance(message, dict):
        if answer_callback is not None:
            await answer_callback(callback_id, "Invalid approval button.")
        return
    chat = message.get("chat")
    chat_id = chat.get("id") if isinstance(chat, dict) else None
    thread_id = message.get("message_thread_id")
    if not isinstance(chat_id, int) or (thread_id is not None and not isinstance(thread_id, int)):
        if answer_callback is not None:
            await answer_callback(callback_id, "Invalid approval button.")
        return
    if match.group(2) == "approve":
        wait = completion_limiter.check("telegram")
        if wait > 0:
            if answer_callback is not None:
                await answer_callback(callback_id, RATE_LIMIT_TEXT.format(seconds=math.ceil(wait)))
            return
    request = pending_approvals.take((chat_id, thread_id), match.group(1))
    if request is None:
        if answer_callback is not None:
            await answer_callback(callback_id, NO_PENDING_APPROVAL_TEXT)
        return
    decision = "✅ Approved" if match.group(2) == "approve" else "❌ Cancelled"
    if answer_callback is not None:
        try:
            await answer_callback(
                callback_id,
                ACTION_CANCELLED_TEXT if match.group(2) == "deny" else APPROVAL_ACCEPTED_TEXT,
            )
        except httpx.HTTPError as exc:
            logger.warning("Telegram callback acknowledgement failed: %s", type(exc).__name__)
    await show_decision(chat_id, thread_id, message, decision, send, edit_decision)
    if match.group(2) == "deny":
        return
    try:
        async with keep_typing(typing, chat_id, thread_id):
            if isinstance(request, PlanApprovalRequest):
                outcome = await approve_plan(request)
            else:
                outcome = await approve_tool_call(request)
    except (AgentFinalizationError, OpenRouterError):
        await send(chat_id, TOOL_FINALIZATION_ERROR_TEXT, thread_id)
        return
    await send_agent_outcome(outcome, chat_id, thread_id, send, send_feedback, send_approval)


async def handle_feedback_callback(
    callback_query: dict[str, Any],
    allowed_user_id: int,
    answer_callback: CallbackAnswerFunc | None,
    send: SendFunc,
    edit_decision: DecisionEditFunc | None,
) -> None:
    callback_id = callback_query.get("id")
    if not isinstance(callback_id, str):
        return

    sender = callback_query.get("from")
    if not isinstance(sender, dict) or sender.get("id") != allowed_user_id:
        logger.warning("Ignored Telegram feedback from unauthorized user")
        if answer_callback is not None:
            await answer_callback(callback_id, "Not authorized.")
        return

    callback_data = callback_query.get("data")
    match = (
        re.fullmatch(r"feedback:(\d{1,20}):(good|bad)", callback_data)
        if isinstance(callback_data, str)
        else None
    )
    message = callback_query.get("message")
    chat = message.get("chat") if isinstance(message, dict) else None
    chat_id = chat.get("id") if isinstance(chat, dict) else None
    thread_id = message.get("message_thread_id") if isinstance(message, dict) else None
    if (
        match is None
        or not isinstance(message, dict)
        or not isinstance(chat_id, int)
        or (thread_id is not None and not isinstance(thread_id, int))
    ):
        if answer_callback is not None:
            await answer_callback(callback_id, "Invalid feedback button.")
        return

    rating: Literal["good", "bad"] = "good" if match.group(2) == "good" else "bad"
    saved = await asyncio.to_thread(save_feedback, int(match.group(1)), rating)
    if answer_callback is not None:
        callback_text = (
            "Thanks for your feedback." if saved else "Already rated or answer unavailable."
        )
        try:
            await answer_callback(callback_id, callback_text)
        except httpx.HTTPError as exc:
            logger.warning("Telegram callback acknowledgement failed: %s", type(exc).__name__)
    if saved:
        decision = "👍" if rating == "good" else "👎"
        await show_decision(chat_id, thread_id, message, decision, send, edit_decision)


def tool_execution_summary(outcome: AgentOutcome) -> str:
    if not outcome.tool_executions:
        return "MCP tools: none called."
    calls = ", ".join(f"{call.name} ({call.status})" for call in outcome.tool_executions)
    return f"Tools called: {calls}."


async def poll_forever() -> None:
    token = settings.telegram_bot_token
    allowed_user_id = settings.telegram_allowed_user_id
    base_url = f"{TELEGRAM_API}/bot{token}"
    offset: int | None = None
    backoff = 1.0

    async with httpx.AsyncClient(timeout=POLL_TIMEOUT_SECONDS + 10) as client:

        async def send_parts(
            chat_id: int,
            text: str,
            thread_id: int | None,
            reply_markup: dict[str, Any] | None = None,
        ) -> None:
            parts = split_message(text)
            for index, part in enumerate(parts):
                payload = {
                    "chat_id": chat_id,
                    **telegram_message_payload(
                        part,
                        thread_id,
                        reply_markup if index == len(parts) - 1 else None,
                    ),
                }
                response = await client.post(
                    f"{base_url}/sendMessage",
                    json=payload,
                )
                response.raise_for_status()

        async def send(chat_id: int, text: str, thread_id: int | None) -> None:
            await send_parts(chat_id, text, thread_id)

        async def send_feedback(
            chat_id: int,
            text: str,
            thread_id: int | None,
            request_id: int,
        ) -> None:
            await send_parts(
                chat_id,
                text,
                thread_id,
                feedback_reply_markup(request_id),
            )

        async def send_approval(
            chat_id: int, text: str, thread_id: int | None, approval_id: str
        ) -> None:
            await send_parts(chat_id, text, thread_id, approval_reply_markup(approval_id))

        async def answer_callback(callback_query_id: str, text: str | None) -> None:
            payload: dict[str, Any] = {"callback_query_id": callback_query_id}
            if text is not None:
                payload["text"] = text
            response = await client.post(f"{base_url}/answerCallbackQuery", json=payload)
            response.raise_for_status()

        async def edit_decision(chat_id: int, message: dict[str, Any], decision: str) -> bool:
            return await edit_decision_message(client, base_url, chat_id, message, decision)

        async def typing(chat_id: int, thread_id: int | None) -> None:
            await client.post(
                f"{base_url}/sendChatAction",
                json=with_thread({"chat_id": chat_id, "action": "typing"}, thread_id),
            )

        logger.info("Telegram polling started")
        while True:
            try:
                params: dict[str, Any] = {
                    "timeout": POLL_TIMEOUT_SECONDS,
                    "allowed_updates": json.dumps(["message", "callback_query"]),
                }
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
                    await handle_update(
                        update,
                        send,
                        allowed_user_id,
                        typing,
                        send_feedback,
                        answer_callback,
                        send_approval,
                        edit_decision,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Telegram update handling failed: %s", type(exc).__name__)


def telegram_enabled() -> bool:
    return bool(settings.telegram_bot_token) and settings.telegram_allowed_user_id is not None
