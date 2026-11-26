from decimal import Decimal
from types import SimpleNamespace

import pytest

from app.schemas.mcp import MCPToolRead
from app.services import agent
from app.services.openrouter import CompletionResult, ToolCall

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def discovered_tool(name="catalog/search"):
    return MCPToolRead(
        name=name,
        server_name=name.split("/", 1)[0],
        tool_name=name.split("/", 1)[1],
        description="Search the catalog.",
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    )


def tool_call(call_id="call-1", name="mcp_tool_0", arguments=None):
    return ToolCall(
        id=call_id,
        name=name,
        arguments=arguments or {"query": "Dune"},
    )


async def test_read_only_allowlisted_tool_runs_without_confirmation(monkeypatch):
    calls = []
    requests = []
    responses = iter(
        [
            CompletionResult(
                "",
                "model/test",
                Decimal("0.1"),
                10,
                [tool_call()],
            ),
            CompletionResult("Found it.", "model/test", Decimal("0.2"), 8),
        ]
    )

    async def create_completion(**kwargs):
        requests.append(kwargs)
        return next(responses)

    async def call_tool(name, arguments):
        calls.append((name, arguments))
        return SimpleNamespace(
            structured_content={"title": "Dune"},
            content=[],
            is_error=False,
        )

    monkeypatch.setattr(agent.mcp_manager, "list_tools", lambda: [discovered_tool()])
    monkeypatch.setattr(agent.mcp_manager, "call_tool", call_tool)
    monkeypatch.setattr(agent, "create_completion", create_completion)
    monkeypatch.setattr(agent.settings, "mcp_auto_tools", ["catalog/search"])

    outcome = await agent.run_agent("Find Dune", "model/test", [])

    assert outcome.approval is None
    assert outcome.completion.answer == "Found it."
    assert outcome.completion.cost == Decimal("0.3")
    assert outcome.completion.total_tokens == 18
    assert outcome.tool_executions == [agent.ToolExecution("catalog/search", "returned")]
    assert calls == [("catalog/search", {"query": "Dune"})]
    assert requests[0]["tools"][0]["function"]["name"] == "mcp_tool_0"
    assert requests[0]["parallel_tool_calls"] is False
    assert any(message["role"] == "tool" for message in requests[1]["messages"])
    assert "Do not invent an index name or prefix" in requests[0]["messages"][0]["content"]


async def test_unapproved_tool_waits_for_one_time_telegram_approval(monkeypatch):
    calls = []
    responses = iter(
        [
            CompletionResult("", "model/test", None, 4, [tool_call(arguments={"symbol": "ABC"})]),
            CompletionResult("Done.", "model/test", None, 5),
        ]
    )

    async def create_completion(**_kwargs):
        return next(responses)

    async def call_tool(name, arguments):
        calls.append((name, arguments))
        return SimpleNamespace(
            structured_content={"updated": True},
            content=[],
            is_error=False,
        )

    monkeypatch.setattr(
        agent.mcp_manager,
        "list_tools",
        lambda: [
            MCPToolRead(
                name="portfolio/update",
                server_name="portfolio",
                tool_name="update",
                description="Update a portfolio.",
                input_schema={"type": "object"},
            )
        ],
    )
    monkeypatch.setattr(agent.mcp_manager, "call_tool", call_tool)
    monkeypatch.setattr(agent, "create_completion", create_completion)
    monkeypatch.setattr(agent.settings, "mcp_auto_tools", [])

    outcome = await agent.run_agent("Update portfolio", "model/test", [])

    assert outcome.completion is None
    assert outcome.approval.qualified_name == "portfolio/update"
    assert calls == []

    store = agent.PendingApprovalStore()
    request = store.create((111, 840014), outcome.approval)
    assert request is not None
    assert "portfolio/update" in agent.approval_prompt(request)
    assert "Update a portfolio." in agent.approval_prompt(request)
    assert '"symbol": "ABC"' in agent.approval_prompt(request)

    approved = store.take((111, 840014), request.approval_id)
    assert approved is request
    assert store.take((111, 840014), request.approval_id) is None

    completed = await agent.approve_tool_call(approved)

    assert completed.completion.answer == "Done."
    assert completed.tool_executions == [agent.ToolExecution("portfolio/update", "returned")]
    assert calls == [("portfolio/update", {"symbol": "ABC"})]


async def test_agent_stops_after_three_tool_calls(monkeypatch):
    call_results = []
    request_results = iter(
        [
            CompletionResult("", "model/test", None, 1, [tool_call(call_id="1")]),
            CompletionResult("", "model/test", None, 1, [tool_call(call_id="2")]),
            CompletionResult("", "model/test", None, 1, [tool_call(call_id="3")]),
            CompletionResult("", "model/test", None, 1, [tool_call(call_id="4")]),
            CompletionResult("Stopped safely.", "model/test", None, 1),
        ]
    )
    requests = []

    async def create_completion(**kwargs):
        requests.append(kwargs)
        return next(request_results)

    async def call_tool(name, arguments):
        call_results.append(name)
        return SimpleNamespace(structured_content={"ok": True}, content=[], is_error=False)

    monkeypatch.setattr(agent.mcp_manager, "list_tools", lambda: [discovered_tool()])
    monkeypatch.setattr(agent.mcp_manager, "call_tool", call_tool)
    monkeypatch.setattr(agent, "create_completion", create_completion)
    monkeypatch.setattr(agent.settings, "mcp_auto_tools", ["catalog/search"])

    outcome = await agent.run_agent("Do the work", "model/test", [])

    assert outcome.completion.answer == "Stopped safely."
    assert call_results == ["catalog/search"] * 3
    assert requests[-1].get("tools") is None


async def test_unserializable_tool_result_is_not_retried(monkeypatch):
    results = iter(
        [
            CompletionResult("", "model/test", None, 1, [tool_call()]),
            CompletionResult("I couldn't verify the result.", "model/test", None, 1),
        ]
    )
    requests = []
    circular = {}
    circular["self"] = circular

    async def create_completion(**kwargs):
        requests.append(kwargs)
        return next(results)

    async def call_tool(_name, _arguments):
        return SimpleNamespace(structured_content=circular, content=[], is_error=False)

    monkeypatch.setattr(agent.mcp_manager, "list_tools", lambda: [discovered_tool()])
    monkeypatch.setattr(agent.mcp_manager, "call_tool", call_tool)
    monkeypatch.setattr(agent, "create_completion", create_completion)
    monkeypatch.setattr(agent.settings, "mcp_auto_tools", ["catalog/search"])

    outcome = await agent.run_agent("Find Dune", "model/test", [])

    assert outcome.completion.answer == "I couldn't verify the result."
    tool_message = next(message for message in requests[1]["messages"] if message["role"] == "tool")
    assert "whether the action completed is unknown" in tool_message["content"]
    assert outcome.tool_executions == [agent.ToolExecution("catalog/search", "outcome unknown")]


async def test_reported_tool_error_is_distinguished_from_a_returned_result(monkeypatch):
    results = iter(
        [
            CompletionResult("", "model/test", None, 1, [tool_call()]),
            CompletionResult("Search failed.", "model/test", None, 1),
        ]
    )

    async def create_completion(**_kwargs):
        return next(results)

    async def call_tool(_name, _arguments):
        return SimpleNamespace(structured_content={"error": "failed"}, content=[], is_error=True)

    monkeypatch.setattr(agent.mcp_manager, "list_tools", lambda: [discovered_tool()])
    monkeypatch.setattr(agent.mcp_manager, "call_tool", call_tool)
    monkeypatch.setattr(agent, "create_completion", create_completion)
    monkeypatch.setattr(agent.settings, "mcp_auto_tools", ["catalog/search"])

    outcome = await agent.run_agent("Find Dune", "model/test", [])

    assert outcome.tool_executions == [agent.ToolExecution("catalog/search", "reported error")]


async def test_model_answer_without_tool_call_is_reported_as_none(monkeypatch):
    async def create_completion(**_kwargs):
        return CompletionResult("I cannot check.", "model/test", None, 1)

    monkeypatch.setattr(agent.mcp_manager, "list_tools", lambda: [discovered_tool()])
    monkeypatch.setattr(agent, "create_completion", create_completion)

    outcome = await agent.run_agent("Find Dune", "model/test", [])

    assert outcome.tool_executions == []
