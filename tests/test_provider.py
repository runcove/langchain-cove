"""LangChain's terminal agent finding and using Cove. It needs Python 3.14 and
requirements-dcode.lock; without them these tests are skipped."""

from __future__ import annotations

import asyncio
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from stand_in import StandInCove

pytest.importorskip("deepagents_code")

from deepagents_code.integrations.sandbox_factory import create_sandbox, owned_sandbox
from deepagents_code.integrations.sandbox_provider import SandboxNotFoundError
from deepagents_code.integrations.sandbox_registry import SandboxRegistry

from langchain_cove.provider import CoveProvider


def test_it_is_found_by_name() -> None:
    registry = SandboxRegistry(include_entry_points=True)
    assert isinstance(registry.create_provider("cove"), CoveProvider)
    about = registry.get_metadata("cove")
    assert about is not None and (about.name, about.working_dir) == ("cove", "/workspace")


def test_a_session_makes_a_vm_joins_it_and_deletes_it(server: StandInCove, tmp_path: Path) -> None:
    setup = tmp_path / "setup.sh"
    setup.write_text("echo ready > setup.txt\n")

    async def session() -> None:
        async with owned_sandbox("cove") as name:
            assert name is not None and list(server.vms) == [name]
            # The part that runs in the terminal agent's own server process.
            with create_sandbox("cove", sandbox_id=name, setup_script_path=str(setup)) as backend:
                result = await backend.aexecute("pwd; cat setup.txt")
                assert result.output == "/workspace\nready\n"
            assert list(server.vms) == [name]

    asyncio.run(session())
    assert len(server.deleted) == 1 and not server.vms


def test_options_for_a_new_vm_do_not_stop_a_join(server: StandInCove) -> None:
    server.add_vm("mine")
    provider = CoveProvider()
    with provider.get_or_create(sandbox_id="mine", cpus=2, env={"A": "b"}) as sandbox:
        assert sandbox.execute("echo $A").output == "b\n"


@pytest.mark.parametrize("option", ["workspace", "url", "api_key"])
@pytest.mark.parametrize("vm", [None, "mine"])
def test_an_option_that_only_the_first_step_would_use_is_refused(
    server: StandInCove, option: str, vm: str | None
) -> None:
    server.add_vm("mine")
    options: dict[str, Any] = {"sandbox_id": vm, option: "/elsewhere"}
    with pytest.raises(TypeError, match=option):
        CoveProvider().get_or_create(**options)
    with pytest.raises(TypeError, match=option):
        asyncio.run(CoveProvider().aget_or_create(**options))
    assert not server.calls


@pytest.mark.parametrize("make", ["p.get_or_create()", "asyncio.run(p.aget_or_create())"])
def test_the_vm_goes_when_the_terminal_agent_is_ended_by_a_signal(
    server: StandInCove, make: str
) -> None:
    """Its server makes the VM and is stopped with SIGTERM, which skips Python's own clean-up."""
    program = f"""
import asyncio, os, signal
from langchain_cove.provider import CoveProvider
p = CoveProvider()
sandbox = {make}
os.kill(os.getpid(), signal.SIGTERM)
"""
    ended = subprocess.run([sys.executable, "-c", program], timeout=60)
    assert ended.returncode == -signal.SIGTERM
    for _ in range(300):
        if server.deleted:
            break
        time.sleep(0.1)
    assert len(server.deleted) == 1 and not server.vms


def test_the_file_limit_holds_for_a_new_and_a_joined_vm(server: StandInCove) -> None:
    server.add_vm("mine")
    for vm in (None, "mine"):
        with CoveProvider().get_or_create(sandbox_id=vm, max_file_bytes=3) as sandbox:
            sandbox.execute("printf four > file")
            (answer,) = sandbox.download_files(["/workspace/file"])
            assert "max_file_bytes" in str(answer.error)


def test_a_missing_vm_and_a_failed_delete_are_errors(server: StandInCove) -> None:
    provider = CoveProvider()
    with pytest.raises(SandboxNotFoundError):
        provider.get_or_create(sandbox_id="none")
    with pytest.raises(SandboxNotFoundError):
        provider.delete(sandbox_id="none")
    server.add_vm("mine")
    server.fail_next("DELETE", "/mine", 500, "internal")
    with pytest.raises(Exception, match="internal"):
        provider.delete(sandbox_id="mine")
