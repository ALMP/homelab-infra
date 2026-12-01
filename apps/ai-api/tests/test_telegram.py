import asyncio
import json

import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.models import AIRequest
from app.services import agent, chat_settings, conversation, telegram
from app.services.openrouter import CompletionResult, OpenRouterProviderError, ToolCall

ALLOWED = 111

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def make_update(
    user_id: int, text: str | None, chat_id: int = 111, thread_id: int | None = None
) -> dict:
    message = {"from": {"id": user_id}, "chat": {"id": chat_id}}
    if thread_id is not None:
        message["message_thread_id"] = thread_id
    if text is not None:
        message["text"] = text
    return {"update_id": 1, "message": message}


@pytest.fixture
def sent():
    return []


@pytest.fixture
def send(sent):
    async def _send(chat_id: int, text: str, thread_id: int | None = None) -> None:
        sent.append((chat_id, text))

    return _send


@pytest.fixture
def saved(monkeypatch):
    rows = []

    def save(*args, **kwargs):
        extra = (kwargs["tool_executions"],) if "tool_executions" in kwargs else ()
        rows.append(args + extra)
        return 1

    monkeypatch.setattr(telegram, "save_request", save)
    return rows


def mock_completion(monkeypatch, fake):
    async def run_agent(prompt, model, history):
        result = await fake(prompt, model=model, history=history)
        return agent.AgentOutcome(completion=result, prompt=prompt)

    monkeypatch.setattr(telegram, "run_agent", run_agent)


def completion(monkeypatch, result=None, error=None):
    async def fake(prompt, **kwargs):
        if error:
            raise error
        return result

    mock_completion(monkeypatch, fake)


def test_split_message_keeps_all_text_within_limit():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(60))

    parts = telegram.split_message(text, limit=500)

    assert len(parts) > 1
    assert all(len(part) <= 500 for part in parts)
    assert "".join(parts).replace(" ", "").replace("\n", "") == text.replace(" ", "").replace(
        "\n", ""
    )


def test_split_message_handles_text_without_breaks():
    parts = telegram.split_message("x" * 1050, limit=500)

    assert [len(part) for part in parts] == [500, 500, 50]


def test_split_message_short_text_is_unchanged():
    assert telegram.split_message("hello") == ["hello"]


def test_markdown_is_rendered_as_safe_telegram_html():
    rendered = telegram.format_telegram_html(
        "# Weather\n\nCurrent **cold** & <snow>.\n\n"
        "- Snow\n- [Unsafe](javascript:alert(1))\n"
        "- [Open-Meteo](https://open-meteo.com)\n\n"
        "| Day | High |\n| --- | ---: |\n| Monday | 2°C |"
    )

    assert "<b>Weather</b>" in rendered
    assert "<b>cold</b> &amp; &lt;snow&gt;." in rendered
    assert "• Snow" in rendered
    assert '<a href="javascript:' not in rendered
    assert '<a href="https://open-meteo.com">' in rendered
    assert "Monday · 2°C" in rendered
    assert "<table" not in rendered


def test_markdown_code_blocks_and_raw_html_are_safe():
    rendered = telegram.format_telegram_html(
        "```python\nprint('<hello>')\n```\n\n<script>alert(1)</script>"
    )

    assert "<pre><code>print('&lt;hello&gt;')" in rendered
    assert "<script>" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered


def test_telegram_payload_sets_html_and_preserves_topic():
    payload = telegram.telegram_message_payload("**Hello**", 7)

    assert payload == {
        "text": "<b>Hello</b>",
        "parse_mode": "HTML",
        "message_thread_id": 7,
    }


def test_telegram_payload_can_attach_feedback_buttons():
    markup = telegram.feedback_reply_markup(42)

    assert telegram.telegram_message_payload("Answer", reply_markup=markup) == {
        "text": "Answer",
        "parse_mode": "HTML",
        "reply_markup": {
            "inline_keyboard": [
                [
                    {"text": "👍", "callback_data": "feedback:42:good"},
                    {"text": "👎", "callback_data": "feedback:42:bad"},
                ]
            ]
        },
    }


def test_approval_button_data_contains_id_and_action():
    markup = telegram.approval_reply_markup("123456abcdef")
    buttons = markup["inline_keyboard"][0]
    assert [button["callback_data"] for button in buttons] == [
        "approval:123456abcdef:approve",
        "approval:123456abcdef:deny",
    ]


def test_approval_query_is_displayed_verbatim_in_telegram():
    state = agent.AgentRunState(
        prompt="question",
        model=None,
        messages=[],
        tools=[],
        tool_names={},
        tool_descriptions={},
    )
    request = agent.ApprovalRequest(
        state=state,
        call=ToolCall("1", "web_search", {"query": "bike *[model](https://example.com)*"}),
        qualified_name="web/search",
        description="Search",
        approval_id="123456abcdef",
        expires_at=1,
    )
    rendered = telegram.format_telegram_html(agent.approval_prompt(request))
    assert '"query": "bike *[model](https://example.com)*"' in rendered


async def test_model_command_switches_model_used_for_requests(monkeypatch, send, sent, saved):
    used = []

    async def fake(prompt, **kwargs):
        used.append(kwargs.get("model"))
        return CompletionResult("ok", "m", None, 1)

    mock_completion(monkeypatch, fake)

    await telegram.handle_update(make_update(ALLOWED, "/model 3"), send, ALLOWED)
    await telegram.handle_update(make_update(ALLOWED, "hi"), send, ALLOWED)
    await telegram.handle_update(make_update(ALLOWED, "hi", thread_id=5), send, ALLOWED)
    await telegram.handle_update(make_update(ALLOWED, "/model reset"), send, ALLOWED)
    await telegram.handle_update(make_update(ALLOWED, "hi"), send, ALLOWED)

    assert "Current model: deepseek/deepseek-v4-flash" in sent[0][1]
    assert used == ["deepseek/deepseek-v4-flash", None, None]
    assert "Current model: " + telegram.settings.default_ai_model in sent[3][1]


async def test_model_command_rejects_garbage(monkeypatch, send, sent):
    await telegram.handle_update(make_update(ALLOWED, "/model 99"), send, ALLOWED)
    await telegram.handle_update(make_update(ALLOWED, "/model nonsense"), send, ALLOWED)

    assert all(text.startswith("Unknown model") for _, text in sent)
    assert chat_settings.get_model(111, None) is None


async def test_typing_is_shown_while_waiting_for_model(monkeypatch, send, sent, saved):
    monkeypatch.setattr(telegram, "TYPING_REFRESH_SECONDS", 0.01)
    typed = []

    async def typing(chat_id: int, thread_id: int | None = None) -> None:
        typed.append(chat_id)

    async def slow(prompt, **kwargs):
        await asyncio.sleep(0.05)
        return CompletionResult("Hi", "model/x", None, 1)

    mock_completion(monkeypatch, slow)

    await telegram.handle_update(make_update(ALLOWED, "Hello"), send, ALLOWED, typing)

    count = len(typed)
    await asyncio.sleep(0.05)
    assert count >= 2
    assert len(typed) == count
    assert sent == [(111, "Hi")]


async def test_rate_limited_message_is_not_sent_to_model(monkeypatch, send, sent, saved):
    completion(monkeypatch, CompletionResult("Hi", "model/x", None, 1))
    monkeypatch.setattr(telegram.completion_limiter, "limit", 1)

    await telegram.handle_update(make_update(ALLOWED, "one"), send, ALLOWED)
    await telegram.handle_update(make_update(ALLOWED, "two"), send, ALLOWED)

    assert sent[0] == (111, "Hi")
    assert sent[1][1].startswith("Too many requests")
    assert len(saved) == 1


async def test_authorized_message_gets_answer_and_is_saved(monkeypatch, send, sent, saved):
    completion(monkeypatch, CompletionResult("Hi there", "model/x", None, 5))

    await telegram.handle_update(make_update(ALLOWED, "Hello"), send, ALLOWED)

    assert sent == [(111, "Hi there")]
    assert saved == [("Hello", "Hi there", "model/x", None, 5)]


async def test_mcp_summary_is_app_generated_and_not_saved_in_history(
    monkeypatch, send, sent, saved
):
    history = []
    monkeypatch.setattr(conversation, "add_turn", lambda *args: history.append(args))
    outcome = agent.AgentOutcome(
        completion=CompletionResult("Found it.", "model/x", None, 5),
        prompt="Find it",
        tool_executions=[
            agent.ToolExecution("xerj/xerj_search", "returned"),
            agent.ToolExecution("catalog/search", "outcome unknown"),
        ],
    )

    await telegram.send_agent_outcome(outcome, 111, None, send)

    assert sent == [
        (
            111,
            (
                "Found it.\n\nTools called: xerj/xerj_search (returned), "
                "catalog/search (outcome unknown)."
            ),
        )
    ]
    assert saved == [
        (
            "Find it",
            "Found it.",
            "model/x",
            None,
            5,
            [
                agent.ToolExecution("xerj/xerj_search", "returned"),
                agent.ToolExecution("catalog/search", "outcome unknown"),
            ],
        )
    ]
    assert history == [(111, None, "Find it", "Found it.")]


def test_request_and_feedback_persist_safe_action_metadata(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    AIRequest.__table__.create(bind=engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    monkeypatch.setattr(telegram, "SessionLocal", factory)

    request_id = telegram.save_request(
        "Search",
        "Found it.",
        "model/x",
        None,
        3,
        [
            agent.ToolExecution("catalog/search", "returned"),
            agent.ToolExecution("portfolio/update", "outcome unknown"),
        ],
    )

    with factory() as db:
        request = db.get(AIRequest, request_id)
        assert request is not None
        assert request.tool_executions == [
            {"name": "catalog/search", "status": "returned"},
            {"name": "portfolio/update", "status": "outcome unknown"},
        ]
        assert request.quality_rating is None

    assert telegram.save_feedback(request_id, "good")
    assert not telegram.save_feedback(request_id, "bad")
    assert not telegram.save_feedback(request_id + 1, "bad")
    with factory() as db:
        request = db.get(AIRequest, request_id)
        assert request is not None
        assert request.quality_rating == "good"
    engine.dispose()


async def test_final_answer_uses_feedback_sender(monkeypatch, send, saved):
    outcome = agent.AgentOutcome(
        completion=CompletionResult("Answer", "model/x", None, 3),
        prompt="Question",
    )
    feedback = []

    async def send_feedback(chat_id, text, thread_id, request_id):
        feedback.append((chat_id, text, thread_id, request_id))

    await telegram.send_agent_outcome(outcome, 111, 7, send, send_feedback)

    assert feedback == [(111, "Answer", 7, 1)]
    assert saved == [("Question", "Answer", "model/x", None, 3)]


async def test_pending_plan_uses_approval_sender(send):
    agent.pending_approvals.clear()
    state = agent.AgentRunState(
        prompt="question",
        model=None,
        messages=[],
        tools=[],
        tool_names={},
        tool_descriptions={},
    )
    outgoing = []

    async def send_approval(chat_id, text, thread_id, approval_id):
        outgoing.append((chat_id, text, thread_id, approval_id))

    outcome = agent.AgentOutcome(approval=agent.PendingPlanApproval(state, "Plan"))
    await telegram.send_agent_outcome(outcome, 111, 7, send, send_approval=send_approval)
    request = agent.pending_approvals._pending[(111, 7)]
    assert outgoing[0][0] == 111
    assert "Plan" in outgoing[0][1]
    assert outgoing[0][2:] == (7, request.approval_id)
    agent.pending_approvals.clear()


@pytest.mark.parametrize(("rating", "decision"), [("good", "👍"), ("bad", "👎")])
async def test_feedback_callback_updates_only_for_authorized_user(
    monkeypatch, send, sent, rating, decision
):
    updates = []
    answers = []
    edits = []

    def save_feedback(request_id, rating):
        updates.append((request_id, rating))
        return True

    async def answer_callback(callback_id, text):
        answers.append((callback_id, text))

    async def edit_decision(chat_id, message, value):
        edits.append((chat_id, message["message_id"], value))
        return True

    monkeypatch.setattr(telegram, "save_feedback", save_feedback)

    await telegram.handle_update(
        {
            "update_id": 2,
            "callback_query": {
                "id": "callback-1",
                "from": {"id": ALLOWED},
                "data": f"feedback:42:{rating}",
                "message": {"chat": {"id": 111}, "message_id": 42},
            },
        },
        send,
        ALLOWED,
        answer_callback=answer_callback,
        edit_decision=edit_decision,
    )
    await telegram.handle_update(
        {
            "update_id": 3,
            "callback_query": {
                "id": "callback-2",
                "from": {"id": 999},
                "data": "feedback:43:bad",
            },
        },
        send,
        ALLOWED,
        answer_callback=answer_callback,
        edit_decision=edit_decision,
    )

    assert updates == [(42, rating)]
    assert edits == [(111, 42, decision)]
    assert sent == []
    assert answers == [
        ("callback-1", "Thanks for your feedback."),
        ("callback-2", "Not authorized."),
    ]


async def test_repeated_feedback_does_not_change_display(monkeypatch, send, sent):
    edits = []
    answers = []
    monkeypatch.setattr(telegram, "save_feedback", lambda *_args: False)

    async def edit_decision(*args):
        edits.append(args)
        return True

    async def answer_callback(callback_id, text):
        answers.append((callback_id, text))

    await telegram.handle_update(
        {
            "callback_query": {
                "id": "cb",
                "from": {"id": ALLOWED},
                "data": "feedback:42:bad",
                "message": {"chat": {"id": 111}, "message_id": 42},
            }
        },
        send,
        ALLOWED,
        answer_callback=answer_callback,
        edit_decision=edit_decision,
    )
    assert answers == [("cb", "Already rated or answer unavailable.")]
    assert edits == []
    assert sent == []


@pytest.mark.parametrize("edit_fails", [False, True])
async def test_feedback_falls_back_to_separate_status(monkeypatch, send, sent, edit_fails):
    monkeypatch.setattr(telegram, "save_feedback", lambda *_args: True)

    async def edit_decision(*_args):
        if edit_fails:
            raise httpx.ConnectError("unavailable")
        return False

    async def answer_callback(*_args):
        raise httpx.ConnectError("unavailable")

    await telegram.handle_update(
        {
            "callback_query": {
                "id": "cb",
                "from": {"id": ALLOWED},
                "data": "feedback:42:bad",
                "message": {"chat": {"id": 111}, "message_id": 42, "message_thread_id": 7},
            }
        },
        send,
        ALLOWED,
        answer_callback=answer_callback,
        edit_decision=edit_decision,
    )
    assert sent == [(111, "👎")]


async def test_mcp_summary_distinguishes_no_tool_call(send, sent, saved):
    outcome = agent.AgentOutcome(
        completion=CompletionResult("I cannot check.", "model/x", None, 1),
        prompt="Check",
        tool_executions=[],
    )

    await telegram.send_agent_outcome(outcome, 111, None, send)

    assert sent == [(111, "I cannot check.\n\nMCP tools: none called.")]


async def test_approval_buttons_authorization_topic_and_replay(monkeypatch, send, sent, saved):
    agent.pending_approvals.clear()
    state = agent.AgentRunState(
        prompt="question",
        model="model/x",
        messages=[],
        tools=[],
        tool_names={},
        tool_descriptions={},
    )
    pending = agent.PendingPlanApproval(state, "Plan.")
    request = agent.pending_approvals.create((111, 7), pending)
    executed = []
    answers = []
    edits = []

    async def approve_plan(item):
        executed.append(item.approval_id)
        return agent.AgentOutcome(
            completion=CompletionResult("Done.", "model/x", None, 1),
            prompt="question",
        )

    async def answer_callback(callback_id, text):
        answers.append((callback_id, text))

    async def edit_approval(chat_id, message, decision):
        edits.append((chat_id, message["message_id"], decision))
        return True

    monkeypatch.setattr(telegram, "approve_plan", approve_plan)
    monkeypatch.setattr(telegram.completion_limiter, "check", lambda *_args: 0)

    def update(user_id, thread_id, action="approve"):
        return {
            "callback_query": {
                "id": "callback",
                "from": {"id": user_id},
                "data": f"approval:{request.approval_id}:{action}",
                "message": {"chat": {"id": 111}, "message_thread_id": thread_id, "message_id": 42},
            }
        }

    await telegram.handle_update(
        update(999, 7), send, ALLOWED, answer_callback=answer_callback, edit_decision=edit_approval
    )
    await telegram.handle_update(
        update(ALLOWED, 8),
        send,
        ALLOWED,
        answer_callback=answer_callback,
        edit_decision=edit_approval,
    )
    assert executed == []
    assert edits == []
    assert agent.pending_approvals.has_pending((111, 7))
    await telegram.handle_update(
        update(ALLOWED, 7),
        send,
        ALLOWED,
        answer_callback=answer_callback,
        edit_decision=edit_approval,
    )
    await telegram.handle_update(
        update(ALLOWED, 7),
        send,
        ALLOWED,
        answer_callback=answer_callback,
        edit_decision=edit_approval,
    )

    assert executed == [request.approval_id]
    assert answers[0][1] == "Not authorized."
    assert answers[1][1] == telegram.NO_PENDING_APPROVAL_TEXT
    assert answers[-1][1] == telegram.NO_PENDING_APPROVAL_TEXT
    assert edits == [(111, 42, "✅ Approved")]
    assert sent == [(111, "Done.")]
    agent.pending_approvals.clear()


async def test_deny_button_cancels_without_executing(monkeypatch, send, sent):
    agent.pending_approvals.clear()
    state = agent.AgentRunState(
        prompt="question",
        model=None,
        messages=[],
        tools=[],
        tool_names={},
        tool_descriptions={},
    )
    request = agent.pending_approvals.create((111, None), agent.PendingPlanApproval(state, "Plan"))
    answers = []
    edits = []

    async def answer_callback(callback_id, text):
        answers.append((callback_id, text))

    async def edit_approval(chat_id, message, decision):
        edits.append((chat_id, message["message_id"], decision))
        return True

    monkeypatch.setattr(
        telegram,
        "approve_plan",
        lambda *_args: (_ for _ in ()).throw(AssertionError("denied plan must not run")),
    )
    await telegram.handle_update(
        {
            "callback_query": {
                "id": "cb",
                "from": {"id": ALLOWED},
                "data": f"approval:{request.approval_id}:deny",
                "message": {"chat": {"id": 111}, "message_id": 42},
            }
        },
        send,
        ALLOWED,
        answer_callback=answer_callback,
        edit_decision=edit_approval,
    )
    assert not agent.pending_approvals.has_pending((111, None))
    assert sent == []
    assert edits == [(111, 42, "❌ Cancelled")]
    assert answers == [("cb", telegram.ACTION_CANCELLED_TEXT)]


async def test_edit_approval_message_preserves_entities_and_removes_buttons():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"ok": True})

    entities = [{"type": "bold", "offset": 0, "length": 4}]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        displayed_inline = await telegram.edit_decision_message(
            client,
            "https://api.telegram.org/bottest",
            111,
            {"message_id": 42, "text": "Plan 😀", "entities": entities},
            "✅ Approved",
        )
    assert displayed_inline
    assert requests[0].url.path.endswith("/editMessageText")
    assert json.loads(requests[0].content) == {
        "chat_id": 111,
        "message_id": 42,
        "text": "Plan 😀\n\n✅ Approved",
        "entities": entities,
        "reply_markup": {"inline_keyboard": []},
    }


async def test_long_approval_message_removes_buttons_without_changing_text():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"ok": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        displayed_inline = await telegram.edit_decision_message(
            client,
            "https://api.telegram.org/bottest",
            111,
            {"message_id": 42, "text": "x" * telegram.MAX_MESSAGE_LENGTH},
            "✅ Approved",
        )
    assert not displayed_inline
    assert requests[0].url.path.endswith("/editMessageReplyMarkup")
    assert json.loads(requests[0].content) == {
        "chat_id": 111,
        "message_id": 42,
        "reply_markup": {"inline_keyboard": []},
    }


async def test_rate_limited_approval_remains_available(monkeypatch, send, sent):
    agent.pending_approvals.clear()
    state = agent.AgentRunState(
        prompt="question", model=None, messages=[], tools=[], tool_names={}, tool_descriptions={}
    )
    request = agent.pending_approvals.create((111, None), agent.PendingPlanApproval(state, "Plan"))
    answers = []
    edits = []

    async def answer_callback(callback_id, text):
        answers.append((callback_id, text))

    async def edit_approval(*args):
        edits.append(args)
        return True

    monkeypatch.setattr(telegram.completion_limiter, "check", lambda *_args: 5)
    await telegram.handle_update(
        {
            "callback_query": {
                "id": "cb",
                "from": {"id": ALLOWED},
                "data": f"approval:{request.approval_id}:approve",
                "message": {"chat": {"id": 111}, "message_id": 42},
            }
        },
        send,
        ALLOWED,
        answer_callback=answer_callback,
        edit_decision=edit_approval,
    )
    assert agent.pending_approvals.has_pending((111, None))
    assert answers == [("cb", telegram.RATE_LIMIT_TEXT.format(seconds=5))]
    assert edits == []
    assert sent == []
    agent.pending_approvals.clear()


async def test_edit_failure_still_executes_approved_action(monkeypatch, send, sent, saved):
    agent.pending_approvals.clear()
    state = agent.AgentRunState(
        prompt="question", model=None, messages=[], tools=[], tool_names={}, tool_descriptions={}
    )
    request = agent.pending_approvals.create((111, None), agent.PendingPlanApproval(state, "Plan"))
    executed = []

    async def approve_plan(item):
        executed.append(item.approval_id)
        return agent.AgentOutcome(completion=CompletionResult("Done", "model/x", None, 1))

    async def edit_approval(*_args):
        raise httpx.ConnectError("unavailable")

    monkeypatch.setattr(telegram, "approve_plan", approve_plan)
    monkeypatch.setattr(telegram.completion_limiter, "check", lambda *_args: 0)
    await telegram.handle_update(
        {
            "callback_query": {
                "id": "cb",
                "from": {"id": ALLOWED},
                "data": f"approval:{request.approval_id}:approve",
                "message": {"chat": {"id": 111}, "message_id": 42},
            }
        },
        send,
        ALLOWED,
        edit_decision=edit_approval,
    )
    assert executed == [request.approval_id]
    assert sent == [(111, "✅ Approved"), (111, "Done")]
    assert not agent.pending_approvals.has_pending((111, None))
    agent.pending_approvals.clear()


async def test_mcp_approval_requires_authorized_user_and_exact_id(monkeypatch, send, sent, saved):
    agent.pending_approvals.clear()
    state = agent.AgentRunState(
        prompt="update portfolio",
        model="model/x",
        messages=[],
        tools=[],
        tool_names={},
        tool_descriptions={},
    )
    pending = agent.PendingToolApproval(
        state=state,
        call=ToolCall("call-1", "mcp_tool_0", {"symbol": "ABC"}),
        qualified_name="portfolio/update",
        description="Update the portfolio.",
    )
    request = agent.pending_approvals.create((111, None), pending)
    assert request is not None
    executed = []

    async def approve(request):
        executed.append(request.qualified_name)
        return agent.AgentOutcome(
            completion=CompletionResult("Updated.", "model/x", None, 2),
            prompt=request.state.prompt,
        )

    monkeypatch.setattr(telegram, "approve_tool_call", approve)
    completion(monkeypatch, error=AssertionError("a pending action must block new prompts"))

    await telegram.handle_update(make_update(999, f"/approve {request.approval_id}"), send, ALLOWED)
    await telegram.handle_update(make_update(ALLOWED, "/approve wrong"), send, ALLOWED)
    await telegram.handle_update(make_update(ALLOWED, "another request"), send, ALLOWED)

    assert executed == []
    assert agent.pending_approvals.has_pending((111, None))
    assert sent[-2:] == [
        (111, telegram.NO_PENDING_APPROVAL_TEXT),
        (111, telegram.PENDING_ACTION_TEXT),
    ]

    await telegram.handle_update(
        make_update(ALLOWED, f"/approve {request.approval_id}"), send, ALLOWED
    )

    assert executed == ["portfolio/update"]
    assert sent[-2:] == [(111, telegram.APPROVAL_ACCEPTED_TEXT), (111, "Updated.")]
    assert saved == [("update portfolio", "Updated.", "model/x", None, 2)]
    assert not agent.pending_approvals.has_pending((111, None))
    agent.pending_approvals.clear()


async def test_plan_is_shown_before_agent_plan_approval(monkeypatch, send, sent, saved):
    agent.pending_approvals.clear()
    state = agent.AgentRunState(
        prompt="Find Dune",
        model="model/x",
        messages=[],
        tools=[],
        tool_names={"mcp_tool_0": "catalog/search"},
        tool_descriptions={"mcp_tool_0": "Search the catalog."},
        pending_calls=[ToolCall("call-1", "mcp_tool_0", {"query": "Dune"})],
    )
    pending = agent.PendingPlanApproval(state, "1. Search the catalog for Dune.")
    executed = []
    monkeypatch.setattr(conversation, "get_history", lambda *_args: [])
    monkeypatch.setattr(conversation, "add_turn", lambda *_args: None)
    monkeypatch.setattr(chat_settings, "get_model", lambda *_args: "model/x")
    monkeypatch.setattr(telegram.completion_limiter, "check", lambda *_args: 0)

    async def run_agent(**_kwargs):
        return agent.AgentOutcome(approval=pending, prompt=state.prompt)

    async def approve_plan(request):
        executed.append(request.approval_id)
        return agent.AgentOutcome(
            completion=CompletionResult("Found it.", "model/x", None, 2),
            prompt=request.state.prompt,
        )

    monkeypatch.setattr(telegram, "run_agent", run_agent)
    monkeypatch.setattr(telegram, "approve_plan", approve_plan)

    await telegram.handle_update(make_update(ALLOWED, "Find Dune"), send, ALLOWED)

    request = agent.pending_approvals._pending[(111, None)]
    assert isinstance(request, agent.PlanApprovalRequest)
    assert "Proposed plan" in sent[0][1]
    assert "catalog/search" in sent[0][1]
    assert executed == []
    assert saved == []

    await telegram.handle_update(
        make_update(ALLOWED, f"/approve {request.approval_id}"), send, ALLOWED
    )

    assert executed == [request.approval_id]
    assert sent[-2:] == [(111, telegram.APPROVAL_ACCEPTED_TEXT), (111, "Found it.")]
    assert saved == [("Find Dune", "Found it.", "model/x", None, 2)]
    agent.pending_approvals.clear()


async def test_deny_command_cancels_pending_plan_without_execution(monkeypatch, send, sent, saved):
    agent.pending_approvals.clear()
    state = agent.AgentRunState(
        prompt="Find Dune",
        model="model/x",
        messages=[],
        tools=[],
        tool_names={},
        tool_descriptions={},
    )
    request = agent.pending_approvals.create(
        (111, None), agent.PendingPlanApproval(state, "Search the catalog.")
    )
    assert isinstance(request, agent.PlanApprovalRequest)
    monkeypatch.setattr(
        telegram,
        "approve_plan",
        lambda *_args: (_ for _ in ()).throw(AssertionError("denied plan must not run")),
    )

    await telegram.handle_update(
        make_update(ALLOWED, f"/deny {request.approval_id}"), send, ALLOWED
    )

    assert sent == [(111, telegram.ACTION_CANCELLED_TEXT)]
    assert saved == []
    assert not agent.pending_approvals.has_pending((111, None))
    agent.pending_approvals.clear()


async def test_deny_command_never_executes_pending_tool(monkeypatch, send, sent, saved):
    agent.pending_approvals.clear()
    state = agent.AgentRunState(
        prompt="update portfolio",
        model="model/x",
        messages=[],
        tools=[],
        tool_names={},
        tool_descriptions={},
    )
    pending = agent.PendingToolApproval(
        state=state,
        call=ToolCall("call-1", "mcp_tool_0", {"symbol": "ABC"}),
        qualified_name="portfolio/update",
        description="Update the portfolio.",
    )
    request = agent.pending_approvals.create((111, None), pending)
    assert request is not None
    monkeypatch.setattr(
        telegram,
        "approve_tool_call",
        lambda *_args: (_ for _ in ()).throw(AssertionError("denied tool must not run")),
    )

    await telegram.handle_update(
        make_update(ALLOWED, f"/deny {request.approval_id}"), send, ALLOWED
    )

    assert sent == [(111, telegram.ACTION_CANCELLED_TEXT)]
    assert saved == []
    assert not agent.pending_approvals.has_pending((111, None))
    agent.pending_approvals.clear()


async def test_unauthorized_user_is_ignored(monkeypatch, send, sent, saved):
    completion(monkeypatch, error=AssertionError("model must not be called"))

    await telegram.handle_update(make_update(999, "Hello"), send, ALLOWED)

    assert sent == []
    assert saved == []


async def test_start_command_does_not_call_model(monkeypatch, send, sent, saved):
    completion(monkeypatch, error=AssertionError("model must not be called"))

    await telegram.handle_update(make_update(ALLOWED, "/start"), send, ALLOWED)

    assert sent == [(111, telegram.START_TEXT)]
    assert saved == []


async def test_provider_error_sends_error_text_and_saves_nothing(monkeypatch, send, sent, saved):
    completion(monkeypatch, error=OpenRouterProviderError("boom"))

    await telegram.handle_update(make_update(ALLOWED, "Hello"), send, ALLOWED)

    assert sent == [(111, telegram.ERROR_TEXT)]
    assert saved == []


async def test_non_text_message_is_ignored(monkeypatch, send, sent, saved):
    completion(monkeypatch, error=AssertionError("model must not be called"))

    await telegram.handle_update(make_update(ALLOWED, None), send, ALLOWED)

    assert sent == []


async def test_reply_and_typing_go_to_the_same_topic(monkeypatch, saved):
    async def slow(prompt, **kwargs):
        await asyncio.sleep(0.02)
        return CompletionResult("Hi", "model/x", None, 1)

    mock_completion(monkeypatch, slow)
    replies, typed = [], []

    async def send(chat_id, text, thread_id):
        replies.append((chat_id, text, thread_id))

    async def typing(chat_id, thread_id):
        typed.append(thread_id)

    await telegram.handle_update(make_update(ALLOWED, "Hello", thread_id=7), send, ALLOWED, typing)
    await telegram.handle_update(make_update(ALLOWED, "/start"), send, ALLOWED)

    assert replies == [(111, "Hi", 7), (111, telegram.START_TEXT, None)]
    assert typed and set(typed) == {7}


def test_with_thread_adds_topic_only_when_present():
    assert telegram.with_thread({"a": 1}, 5) == {"a": 1, "message_thread_id": 5}
    assert telegram.with_thread({"a": 1}, None) == {"a": 1}


async def test_each_topic_has_its_own_history_and_reset_clears_it(monkeypatch, send, sent, saved):
    seen = []

    async def fake(prompt, history=None, **kwargs):
        seen.append((prompt, history))
        return CompletionResult(f"re:{prompt}", "model/x", None, 1)

    mock_completion(monkeypatch, fake)

    async def say(text, thread_id):
        await telegram.handle_update(make_update(ALLOWED, text, thread_id=thread_id), send, ALLOWED)

    await say("one", 1)
    await say("two", 1)
    await say("other", 2)
    await say("/reset", 1)
    await say("three", 1)

    assert seen[0] == ("one", [])
    assert seen[1] == (
        "two",
        [{"role": "user", "content": "one"}, {"role": "assistant", "content": "re:one"}],
    )
    assert seen[2] == ("other", [])
    assert seen[3] == ("three", [])
    assert (111, telegram.RESET_TEXT) in sent


async def test_history_is_limited_to_latest_messages(monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "conversation_history_messages", 4)
    for i in range(5):
        conversation.add_turn(1, None, f"q{i}", f"a{i}")

    history = conversation.get_history(1, None)

    assert [m["content"] for m in history] == ["q3", "a3", "q4", "a4"]
