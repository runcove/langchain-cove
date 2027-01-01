"""One limit for the whole wait, also when the server takes a request and never answers."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
from cove_sdk import ConflictError, CoveClient, CoveError, CoveTimeoutError, RateLimitError
from stand_in import StandInCove

from langchain_cove import _vm

LIMIT = 30.0
LATEST = LIMIT + 1
"""A last request gets at least a second."""


class Clock:
    """A clock that only the adapter's own waits and the server's silences move."""

    def __init__(self) -> None:
        self.now = 0.0

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        assert self.now < 2000, "it goes on for good"

    def silent(self, *_: Any, timeout: float, **__: Any) -> Any:
        """A server that takes the request and never answers."""
        self.now += timeout
        raise CoveTimeoutError("timed out")

    def silent_from(self, when: float, call: Callable[..., Any]) -> Callable[..., Any]:
        def answer(*args: Any, **options: Any) -> Any:
            return (self.silent if self.now >= when else call)(*args, **options)

        return answer


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(_vm, "_sleep", clock.sleep)
    monkeypatch.setattr(_vm, "_WAKE_TIMEOUT_S", LIMIT)
    monkeypatch.setattr(_vm, "time", SimpleNamespace(monotonic=lambda: clock.now))
    return clock


@pytest.fixture
def cove(server: StandInCove) -> CoveClient:
    return _vm.Connection(server.url, server.api_key).client()


def _create(cove: CoveClient) -> str:
    return _vm.create_vm(cove, name_prefix="late", ready_timeout=LIMIT, request={})


@pytest.mark.parametrize("silent", ["get", "wake"])
def test_a_wake_ends_at_its_limit_when_the_server_falls_silent(
    server: StandInCove,
    cove: CoveClient,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
    silent: str,
) -> None:
    server.add_vm("mine", "hibernated").sync_pending = 10**9
    monkeypatch.setattr(cove.vms, silent, clock.silent_from(27, getattr(cove.vms, silent)))
    with pytest.raises(CoveError) as caught:
        _vm.wake_vm(cove, "mine")
    assert 27 <= clock.now <= LATEST
    if silent == "get":  # why Cove refused says more than a look that was cut short
        assert isinstance(caught.value, ConflictError)


@pytest.mark.parametrize("ending", ["/mine", "/wake"])
def test_a_busy_server_does_not_hold_a_wake_past_its_limit(
    server: StandInCove,
    cove: CoveClient,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
) -> None:
    server.add_vm("mine", "hibernated").sync_pending = 10**9
    sleep = clock.sleep

    def busy(seconds: float) -> None:
        sleep(seconds)
        if clock.now >= 20:
            method = "GET" if ending == "/mine" else "POST"
            server.fail_next(method, ending, 429, "rate_limited", retry_after="20")

    monkeypatch.setattr(_vm, "_sleep", busy)
    with pytest.raises((ConflictError, RateLimitError)):
        _vm.wake_vm(cove, "mine")
    assert 20 <= clock.now <= LATEST


def test_making_the_vm_counts_towards_the_limit(
    server: StandInCove, cove: CoveClient, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.new_vm_state = "creating"
    create = cove.vms.create

    def slow(*args: Any, **options: Any) -> Any:
        clock.now += 20
        return create(*args, **options)

    monkeypatch.setattr(cove.vms, "create", slow)
    with pytest.raises(CoveError, match="not ready after 30 seconds"):
        _create(cove)
    assert LIMIT - 1 <= clock.now <= LATEST
    assert len(server.deleted) == 1 and not server.vms


def test_the_last_look_at_a_new_vm_ends_at_the_limit(
    server: StandInCove, cove: CoveClient, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.new_vm_state = "creating"
    monkeypatch.setattr(cove.vms, "get", clock.silent_from(27, cove.vms.get))
    with pytest.raises(CoveError, match="not ready after 30 seconds"):
        _create(cove)
    assert LIMIT - 1 <= clock.now <= LATEST
    assert len(server.deleted) == 1 and not server.vms


def test_a_create_that_is_never_answered_ends_at_the_limit(
    server: StandInCove, cove: CoveClient, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The VM may exist all the same, so its name is deleted."""
    create = cove.vms.create

    def lost(*args: Any, timeout: float) -> Any:
        create(*args, timeout=timeout)
        return clock.silent(timeout=timeout)

    monkeypatch.setattr(cove.vms, "create", lost)
    with pytest.raises(CoveTimeoutError):
        _create(cove)
    assert clock.now == LIMIT
    assert len(server.deleted) == 1 and not server.vms


@pytest.mark.parametrize("late", [False, True])
def test_the_clean_up_takes_a_minute_at_most(
    server: StandInCove,
    cove: CoveClient,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    late: bool,
) -> None:
    """A create whose VM does not show yet is deleted twice; both tries share the minute."""
    monkeypatch.setattr(cove.vms, "create", clock.silent_from(0, cove.vms.create))
    delete = cove.vms.delete
    tries = 0

    def silent(*args: Any, **options: Any) -> Any:
        nonlocal tries
        tries += 1
        if late and tries == 1:
            clock.now += 50
            return delete(*args, **options)  # no such VM yet
        return clock.silent(*args, **options)

    monkeypatch.setattr(cove.vms, "delete", silent)
    with pytest.raises(CoveTimeoutError):
        _create(cove)
    assert clock.now == LIMIT + 60
    assert "its expiry still applies" in caplog.text
