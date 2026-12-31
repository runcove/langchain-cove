"""A whole Deep Agent on the sandbox, with a scripted model."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

import pytest
from conftest import NO_WAKE
from cove_sdk import CoveError
from deepagents import create_deep_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from stand_in import StandInCove

from langchain_cove import CoveSandbox, _vm

STEPS: list[tuple[str, dict[str, Any]]] = [
    ("write_file", {"file_path": "/workspace/n.txt", "content": "4\n5\n"}),
    ("execute", {"command": "cat n.txt; exit 3"}),
    ("execute", {"command": "echo first; sleep 60", "timeout": 1}),
    ("execute", {"command": "seq 100000"}),
    ("read_file", {"file_path": "/workspace/n.txt"}),
]


class Scripted(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **_: Any) -> Runnable[Any, AIMessage]:
        return self

    def _generate(self, messages: list[BaseMessage], *_: Any, **__: Any) -> ChatResult:
        done = sum(isinstance(message, ToolMessage) for message in messages)
        reply = AIMessage("done")
        if done < len(STEPS):
            tool, arguments = STEPS[done]
            reply = AIMessage("", tool_calls=[{"name": tool, "args": arguments, "id": f"c{done}"}])
        return ChatResult(generations=[ChatGeneration(message=reply)])


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_an_agent_works_in_the_vm(sandbox: CoveSandbox, mode: str) -> None:
    agent = create_deep_agent(model=Scripted(), backend=sandbox)
    task: Any = {"messages": [("user", "Go.")]}
    result = agent.invoke(task) if mode == "sync" else asyncio.run(agent.ainvoke(task))
    answers = [message.text for message in result["messages"] if isinstance(message, ToolMessage)]
    written, failed, stopped, long, read = answers
    assert "/workspace/n.txt" in written
    assert failed.startswith("4\n5\n") and "exit code 3" in failed
    assert stopped.startswith("first\n") and "Stopped after 1 seconds" in stopped
    assert len(long) < 20_000 and "/large_tool_results/" in long
    assert "4" in read and "5" in read
    assert result["messages"][-1].text == "done"


def test_a_run_ends_with_coves_words_when_the_vm_cannot_be_woken(
    server: StandInCove, sandbox: CoveSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_vm, "_WAKE_TIMEOUT_S", 1.0)
    for vm in server.vms.values():
        vm.state, vm.no_wake = "hibernated", NO_WAKE
    agent = create_deep_agent(model=Scripted(), backend=sandbox)
    task: Any = {"messages": [("user", "Go.")]}
    with pytest.raises(CoveError) as caught:
        print(agent.invoke(task))
    assert NO_WAKE in str(caught.value)
