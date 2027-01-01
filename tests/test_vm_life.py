"""Who makes the VM, who deletes it, and what happens when something goes wrong."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from conftest import NO_WAKE
from cove_sdk import AuthenticationError, CoveAPIError, CoveConfigError, CoveError, NotFoundError
from stand_in import StandInCove

from langchain_cove import CoveSandbox, _sandbox, _vm


def test_it_makes_one_vm_with_an_expiry_and_deletes_it_once(server: StandInCove) -> None:
    with CoveSandbox.create(
        image="fedora-44", cpus=2, memory_mb=2048, disk_size_gb=20, team="a"
    ) as sandbox:
        (vm,) = server.vms.values()
        assert sandbox.id == vm.name
        assert sandbox.execute("pwd").output == "/workspace\n"
        sandbox.close()
    assert vm.request == {
        "name": vm.name,
        "image": "fedora-44",
        "cpus": 2,
        "memory_mb": 2048,
        "disk_size_gb": 20,
        "team": "a",
        "ttl_policy": {"max_lifetime_secs": 14_400},
    }
    assert vm.name.startswith("deep-agent-")
    assert server.deleted == [vm.name] and not server.vms
    for late in (sandbox.execute, lambda _: sandbox.upload_files([("/tmp/a", b"")])):
        with pytest.raises(CoveError, match="is closed"):
            late("true")


def test_an_error_in_the_block_still_deletes_the_vm(server: StandInCove) -> None:
    with pytest.raises(KeyboardInterrupt), CoveSandbox.create():
        raise KeyboardInterrupt
    assert len(server.deleted) == 1 and not server.vms


def test_async_code_has_the_same_block(server: StandInCove) -> None:
    async def work() -> str:
        async with await CoveSandbox.acreate(name_prefix="other") as sandbox:
            return (await sandbox.aexecute("pwd")).output

    assert asyncio.run(work()) == "/workspace\n"
    assert len(server.deleted) == 1 and server.deleted[0].startswith("other-")


def test_a_vm_that_is_ready_after_you_gave_up_is_deleted(
    server: StandInCove, monkeypatch: pytest.MonkeyPatch
) -> None:
    waiting, go_on = threading.Event(), threading.Event()

    def sleep(_: float) -> None:
        waiting.set()
        go_on.wait(10)

    monkeypatch.setattr(_vm, "_sleep", sleep)

    async def work() -> None:
        making = asyncio.create_task(CoveSandbox.acreate())
        await asyncio.to_thread(waiting.wait, 10)
        making.cancel()
        with pytest.raises(asyncio.CancelledError):
            await making
        go_on.set()

    asyncio.run(work())
    assert len(server.deleted) == 1 and not server.vms


def test_giving_up_at_the_moment_the_vm_is_ready_deletes_it(
    server: StandInCove, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The thread is done and nobody has the sandbox yet: the event loop is still to hear of it."""
    made = threading.Event()
    create = CoveSandbox.create

    def noticed(**options: Any) -> CoveSandbox:
        sandbox = create(**options)
        made.set()
        return sandbox

    monkeypatch.setattr(CoveSandbox, "create", noticed)

    async def work() -> None:
        making = asyncio.create_task(CoveSandbox.acreate())
        await asyncio.sleep(0)  # starts the thread
        made.wait(10)  # holds up the event loop meanwhile
        time.sleep(0.2)
        making.cancel()
        with pytest.raises(asyncio.CancelledError):
            await making

    asyncio.run(work())
    assert len(server.deleted) == 1 and not server.vms


def test_your_own_vm_is_used_and_left_alone(server: StandInCove) -> None:
    server.add_vm("mine")
    with CoveSandbox("mine") as sandbox:
        assert sandbox.execute("pwd").output == "/workspace\n"
    assert server.vms["mine"].state == "running"
    assert not any(c.path == "/api/vms" or c.method == "DELETE" for c in server.calls)


@pytest.mark.parametrize("state", ["paused", "hibernated"])
def test_an_idle_vm_is_woken_by_the_next_call(server: StandInCove, state: str) -> None:
    vm = server.add_vm("mine", state)
    with CoveSandbox("mine") as sandbox:
        vm.state = state
        assert sandbox.execute("echo x > n; cat n").output == "x\n"
        vm.state = state
        assert asyncio.run(sandbox.aexecute("cat n")).output == "x\n"
        vm.state = state
        assert sandbox.download_files(["/workspace/n"])[0].content == b"x\n"
        vm.state = "stopped"
        for run in (sandbox.execute, lambda c: asyncio.run(sandbox.aexecute(c))):
            with pytest.raises(CoveError, match="invalid_state_transition"):
                run("true")
    assert vm.state == "stopped" and not server.deleted


def test_a_command_whose_vm_could_not_be_woken_did_not_run(server: StandInCove) -> None:
    vm = server.add_vm("mine")
    with CoveSandbox("mine") as sandbox:
        for run in (sandbox.execute, lambda c: asyncio.run(sandbox.aexecute(c))):
            vm.state = "paused"
            server.fail_next("POST", "/resume", 500, "internal")
            with pytest.raises(CoveError, match="did not run") as caught:
                run("true")
            assert "may have run" not in str(caught.value)


@pytest.mark.parametrize(("state", "call"), [("paused", "/resume"), ("hibernated", "/wake")])
def test_a_wake_refused_for_want_of_room_says_so_at_once(
    server: StandInCove, monkeypatch: pytest.MonkeyPatch, state: str, call: str
) -> None:
    monkeypatch.setattr(_vm, "_WAKE_TIMEOUT_S", 5.0)
    vm = server.add_vm("mine")
    reason = {"code": "ram_headroom_exceeded", "requested_mb": 4096, "headroom_mb": 512}
    with CoveSandbox("mine") as sandbox:
        for run in (sandbox.execute, lambda c: asyncio.run(sandbox.aexecute(c))):
            vm.state = state
            server.deny_next("POST", call, reason)
            with pytest.raises(CoveError, match=r"did not run: .*ram_headroom_exceeded"):
                run("true")
    assert vm.state == state


def test_a_wake_that_someone_else_was_quicker_with_is_fine(server: StandInCove) -> None:
    vm = server.add_vm("mine")
    with CoveSandbox("mine") as sandbox:
        vm.state = "paused"
        server.fail_next("POST", "/resume", 409, "invalid_state_transition")
        assert sandbox.execute("echo x").output == "x\n"


def test_a_vm_that_cove_will_not_wake_is_told_at_once_in_its_words(
    server: StandInCove, monkeypatch: pytest.MonkeyPatch, waits: list[float]
) -> None:
    monkeypatch.setattr(_vm, "_WAKE_TIMEOUT_S", 5.0)
    vm = server.add_vm("mine")
    with CoveSandbox("mine") as sandbox:
        vm.state, vm.no_wake = "hibernated", NO_WAKE
        for run in (sandbox.execute, lambda c: asyncio.run(sandbox.aexecute(c))):
            waits.clear()
            with pytest.raises(CoveError, match="did not run") as caught:
                run("true")
            assert NO_WAKE in str(caught.value) and waits == [1.0, 1.0]
    with pytest.raises(CoveError) as caught:
        CoveSandbox("mine")
    assert NO_WAKE in str(caught.value) and vm.state == "hibernated"
    assert sum(call.path.endswith("/wake") for call in server.calls) == 6


def test_a_vm_whose_disk_cove_still_stores_is_waited_for(
    server: StandInCove, waits: list[float]
) -> None:
    vm = server.add_vm("mine")
    with CoveSandbox("mine") as sandbox:
        vm.state, vm.sync_pending = "hibernated", 4
        waits.clear()
        assert sandbox.execute("echo x").output == "x\n"
    assert waits == [2.0] * 4 and vm.sync_pending == 0


def test_a_disk_that_cove_does_not_get_stored_ends_at_the_limit_in_its_words(
    server: StandInCove, monkeypatch: pytest.MonkeyPatch, waits: list[float]
) -> None:
    monkeypatch.setattr(_vm, "_WAKE_TIMEOUT_S", 0.5)
    vm = server.add_vm("mine", "hibernated")
    vm.sync_pending = 10**9
    with pytest.raises(CoveError, match="VM mine: sync pending to remote storage"):
        CoveSandbox("mine")
    assert len(waits) > 2 and vm.state == "hibernated"


def test_a_disk_that_waits_for_a_missing_image_is_no_short_wait(
    server: StandInCove, waits: list[float]
) -> None:
    vm = server.add_vm("mine", "hibernated")
    vm.no_wake = (
        "conflict: VM mine: sync pending to remote storage: the image it was made from (img) "
        "cannot be found or used here now; try again once it is back"
    )
    with pytest.raises(CoveError, match="once it is back"):
        CoveSandbox("mine")
    assert waits == [1.0, 1.0]


def test_a_vm_that_someone_else_wakes_at_the_same_moment_is_used(server: StandInCove) -> None:
    vm = server.add_vm("mine")
    with CoveSandbox("mine") as sandbox:
        vm.state = "hibernated"
        server.wake_first = True
        assert sandbox.execute("echo x").output == "x\n"
        vm.state = "hibernated"  # refused, and still hibernated at the next look
        server.wake_first = False
        server.fail_next("POST", "/wake", 409, "invalid_state_transition")
        assert sandbox.execute("echo x").output == "x\n"


def test_a_server_that_goes_silent_does_not_hold_a_file_call(
    server: StandInCove, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_sandbox, "ANSWER_TIMEOUT_S", 0.3)
    server.add_vm("mine")
    with CoveSandbox("mine") as sandbox:
        server.go_silent("PUT", "/files")
        (put,) = sandbox.upload_files([("/workspace/n", b"x")])
        server.go_silent("GET", "/files")
        (got,) = sandbox.download_files(["/workspace/n"])
        assert put.error and got.error and got.content is None
        assert sandbox.upload_files([("/workspace/n", b"x")])[0].error is None
        assert sandbox.download_files(["/workspace/n"])[0].content == b"x"


def test_your_own_vm_must_be_there_and_running(server: StandInCove) -> None:
    server.add_vm("mine", "stopped")
    with pytest.raises(CoveError, match="mine is stopped"):
        CoveSandbox("mine")
    with pytest.raises(NotFoundError):
        CoveSandbox("other")
    assert "mine" in server.vms


@pytest.mark.parametrize(
    "options",
    [
        {"name_prefix": "Not Good"},
        {"max_lifetime_secs": 60},
        {"workspace": "relative"},
        {"command_timeout_s": 0},
        {"command_timeout_s": 86_401},
    ],
)
def test_options_that_cannot_work_are_refused_at_once(
    server: StandInCove, options: dict[str, Any]
) -> None:
    with pytest.raises(ValueError):
        CoveSandbox.create(**options)
    assert not server.calls


def test_a_vm_that_cannot_be_prepared_is_deleted(server: StandInCove) -> None:
    server.fail_next("POST", "/exec", 500, "internal")
    with pytest.raises(CoveError, match="internal"):
        CoveSandbox.create()
    assert len(server.deleted) == 1 and not server.vms


def test_a_vm_that_fails_to_start_is_deleted(server: StandInCove) -> None:
    server.new_vm_state = "failed"
    with pytest.raises(CoveError, match="failed to start"):
        CoveSandbox.create()
    assert len(server.deleted) == 1 and not server.vms


def test_a_vm_that_is_never_ready_is_deleted(server: StandInCove) -> None:
    server.new_vm_state = "starting"
    with pytest.raises(CoveError, match=r"not ready after 0\.5 seconds"):
        CoveSandbox.create(ready_timeout_s=0.5)
    assert len(server.deleted) == 1 and not server.vms


def test_a_taken_name_is_changed(server: StandInCove) -> None:
    server.fail_next("POST", "/vms", 409, "vm_name_taken")
    with CoveSandbox.create():
        assert len(server.vms) == 1


def test_a_server_error_while_making_the_vm_cleans_up(server: StandInCove) -> None:
    server.fail_next("POST", "/vms", 500, "internal")
    with pytest.raises(CoveAPIError):
        CoveSandbox.create()
    assert [call.method for call in server.calls] == ["POST", "DELETE", "DELETE"]


def test_a_vm_that_appears_after_the_first_delete_is_deleted_too(
    server: StandInCove, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server may still be working on a create whose caller has gone."""
    monkeypatch.setattr(
        _vm, "_sleep", lambda _: server.add_vm(server.calls[-1].path.rpartition("/")[2])
    )
    server.fail_next("POST", "/vms", 502, "bad_gateway")
    with pytest.raises(CoveAPIError):
        CoveSandbox.create()
    assert not server.vms and len(server.deleted) == 1


def test_a_busy_server_is_waited_for(server: StandInCove, waits: list[float]) -> None:
    server.fail_next("POST", "/vms", 429, "rate_limited", retry_after="7")
    with CoveSandbox.create():
        pass
    assert waits[0] == 7


def test_a_failed_delete_is_a_warning_that_names_the_vm(
    server: StandInCove, caplog: pytest.LogCaptureFixture
) -> None:
    with CoveSandbox.create():
        (name,) = server.vms
        server.fail_next("DELETE", name, 500, "internal")
    assert name in caplog.text and "expiry" in caplog.text


def test_settings_come_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in ("COVE_API_URL", "COVE_API_KEY", "COVE_API_KEY_FILE"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(CoveConfigError, match="COVE_API_URL"):
        CoveSandbox.create()
    monkeypatch.setenv("COVE_API_URL", "https://cove.invalid")
    with pytest.raises(CoveConfigError, match="COVE_API_KEY"):
        _vm.Connection.find()
    key = tmp_path / "key"
    monkeypatch.setenv("COVE_API_KEY_FILE", str(key))
    with pytest.raises(CoveConfigError, match="cannot read"):
        _vm.Connection.find()
    for bad in ("made up", "made\nup", "made\x00up", "made-üp"):
        key.write_text(bad)
        for work in (_vm.Connection.find, lambda b=bad: _vm.Connection.find(api_key=b)):
            with pytest.raises(CoveConfigError, match="cannot be in a key") as caught:
                work()
            assert "made" not in str(caught.value) + repr(caught.value.__cause__)
    key.write_text("not-a-real-key\n")
    assert _vm.Connection.find().api_key == "not-a-real-key"
    assert "not-a-real-key" not in repr(_vm.Connection.find())


def test_the_stand_in_answers_only_calls_with_its_key(server: StandInCove) -> None:
    """Other users of the machine can reach its port, and what they send would run as you."""
    vm = server.add_vm("mine")
    command = ["sh", "-c", "echo x > /tmp/ran"]
    for key in ("none", server.api_key[:-1], f"{server.api_key}x"):
        with _vm.Connection(server.url, key).client() as cove:
            with (
                pytest.raises(AuthenticationError),
                cove.vms.exec("mine", command=command) as stream,
            ):
                list(stream)
    assert server.calls == [] and not (vm.root / "tmp/ran").exists()
    with StandInCove() as another:
        assert another.api_key != server.api_key
