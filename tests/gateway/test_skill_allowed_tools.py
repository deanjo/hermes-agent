"""Runtime contracts for skill-declared tool allowlists in the gateway."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.run import GatewayRunner
from gateway.turn_context import TurnContext


def _agent_result() -> dict:
    return {
        "final_response": "done",
        "messages": [],
        "api_calls": 0,
        "tools": [],
        "history_offset": 0,
    }


@pytest.mark.asyncio
async def test_run_agent_forwards_explicit_empty_policy_to_inner_worker():
    runner = object.__new__(GatewayRunner)
    runner.config = SimpleNamespace(multiplex_profiles=False)
    runner._run_agent_inner = AsyncMock(return_value=_agent_result())

    result = await runner._run_agent(
        message="skill turn",
        context_prompt="",
        history=[],
        source=SimpleNamespace(),
        session_id="session-1",
        skill_allowed_tools=[],
    )

    assert result["final_response"] == "done"
    assert runner._run_agent_inner.await_args.kwargs["skill_allowed_tools"] == []


@pytest.mark.asyncio
async def test_proxy_mode_fails_closed_when_policy_cannot_be_enforced():
    runner = object.__new__(GatewayRunner)
    runner._get_proxy_url = lambda: "https://proxy.invalid"
    runner._run_agent_via_proxy = AsyncMock(return_value=_agent_result())

    result = await runner._run_agent_inner(
        message="restricted skill turn",
        context_prompt="",
        history=[],
        source=SimpleNamespace(),
        session_id="session-2",
        skill_allowed_tools=["terminal"],
    )

    assert result["completed"] is False
    assert result["api_calls"] == 0
    assert result["tools"] == []
    assert result["turn_exit_reason"] == "skill_tool_policy_unenforceable"
    runner._run_agent_via_proxy.assert_not_awaited()


def test_turn_context_preserves_missing_and_explicit_empty_policies():
    assert TurnContext().skill_allowed_tools is None
    assert TurnContext(skill_allowed_tools=[]).skill_allowed_tools == []

