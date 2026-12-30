"""A Deep Agent adds up a sales file inside a Cove VM.

A scripted model stands in for a real one, so no model key is needed and the run is always the
same. The agent's tools are Deep Agents' own, and they are real: they make files in the VM and run
commands there.

    python examples/sales_report.py          against a stand-in server, on your own machine
    python examples/sales_report.py --live   against the Cove server in COVE_API_URL
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from typing import Any

from deepagents import create_deep_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from stand_in import StandInCove

from langchain_cove import CoveSandbox

ADD_UP = """
import csv
total = sum(int(row[1]) for row in csv.reader(open("sales.csv")))
print("Total:", total, file=open("report.txt", "w"))
"""
STEPS: list[tuple[str, dict[str, str]]] = [
    (
        "write_file",
        {"file_path": "/workspace/sales.csv", "content": "apples,10\npears,20\nplums,12\n"},
    ),
    ("execute", {"command": f"python3 -c '{ADD_UP}'"}),
    (
        "edit_file",
        {"file_path": "/workspace/report.txt", "old_string": "Total", "new_string": "Fruit sold"},
    ),
    ("execute", {"command": "ls; cat report.txt"}),
]


class ScriptedModel(BaseChatModel):
    """Asks for one tool call after another, and prints what each tool answered."""

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **_: Any) -> Runnable[Any, AIMessage]:
        return self

    def _generate(self, messages: list[BaseMessage], *_: Any, **__: Any) -> ChatResult:
        answers = [message for message in messages if isinstance(message, ToolMessage)]
        if answers:
            print("The tool answered:", answers[-1].text.strip())
        if len(answers) == len(STEPS):
            reply = AIMessage("The total is 42. It is in report.txt.")
        else:
            tool, arguments = STEPS[len(answers)]
            call = {"name": tool, "args": arguments, "id": f"call-{len(answers) + 1}"}
            reply = AIMessage("", tool_calls=[call])
        return ChatResult(generations=[ChatGeneration(message=reply)])


def run(sandbox: CoveSandbox) -> None:
    # For a real agent, name a model here instead, such as model="<provider>:<model>".
    agent = create_deep_agent(model=ScriptedModel(), backend=sandbox)
    task = "Save the sales figures in sales.csv and write their total to report.txt."
    messages: Any = {"messages": [("user", task)]}
    result = agent.invoke(messages)
    print("The agent said:", result["messages"][-1].text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Add up a sales file in a Cove VM.")
    parser.add_argument("--live", action="store_true", help="use the server in COVE_API_URL")
    parser.add_argument("--image", help="the VM image (default: the server's)")
    parser.add_argument(
        "--name-prefix", default="deep-agent", help="what the VM's name starts with"
    )
    args = parser.parse_args()
    log = logging.getLogger("langchain_cove")
    log.setLevel(logging.INFO)
    log.addHandler(logging.StreamHandler(sys.stdout))
    options: dict[str, Any] = {
        "image": args.image,
        "cpus": 2,
        "memory_mb": 2048,
        "max_lifetime_secs": 3600,
        "name_prefix": args.name_prefix,
    }
    if args.live:
        with CoveSandbox.create(**options) as sandbox:
            run(sandbox)
    else:
        with (
            StandInCove() as server,
            CoveSandbox.create(**options, url=server.url, api_key=server.api_key) as sandbox,
        ):
            run(sandbox)


if __name__ == "__main__":
    main()
