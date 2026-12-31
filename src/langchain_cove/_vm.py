"""The life of one Cove VM: connect, create, delete, and waiting out a busy server."""

from __future__ import annotations

import logging
import os
import re
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from cove_sdk import (
    AsyncCoveClient,
    ConflictError,
    CoveAPIError,
    CoveClient,
    CoveConfigError,
    CoveConnectionError,
    CoveError,
    NotFoundError,
    RateLimitError,
    UnavailableError,
)

logger = logging.getLogger(__name__)
T = TypeVar("T")
_sleep = time.sleep  # a name of its own, so tests need not wait

RETRY_BUDGET_S = 30.0
"""How long one call may wait, in all, for a busy server."""

_NAME_PREFIX = re.compile(r"[a-z0-9][a-z0-9-]{0,17}[a-z0-9]")
ANSWER_TIMEOUT_S = 120.0
"""How long the server may take over one change to a VM, or be silent during a file's transfer. The
SDK would set no limit at all."""
_WAKE_TIMEOUT_S = 300.0
_WAKE_TRIES = 2
"""So often may Cove refuse to wake a VM that still sleeps a moment later."""
_SYNC_PENDING = "sync pending to remote storage"
"""Cove refuses a wake while it still stores the disk of a VM that it hibernated
a moment ago. The code is the same as for a VM in another state, but the text always ends so, also
when another host of the cluster refuses. When more follows, somebody has to do something first, and
waiting does not help."""
_SETTLED = ("running", "stopped", "failed", "deleted")
_NAME_TRIES = 3
_LATE_CREATE_S = 2.0


@dataclass(frozen=True)
class Connection:
    """Where the Cove server is, and the key for it."""

    url: str
    api_key: str = field(repr=False)

    @classmethod
    def find(cls, url: str | None = None, api_key: str | None = None) -> Connection:
        """What is not given comes from ``COVE_API_URL``, and ``COVE_API_KEY`` or
        ``COVE_API_KEY_FILE``."""
        url = url or os.environ.get("COVE_API_URL", "").strip()
        key = api_key or os.environ.get("COVE_API_KEY", "").strip()
        key_file = os.environ.get("COVE_API_KEY_FILE", "").strip()
        if not url:
            raise CoveConfigError("set COVE_API_URL to your Cove server's API address")
        if not key and key_file:
            try:
                key = Path(key_file).expanduser().read_text(encoding="utf-8").strip()
            except (OSError, UnicodeDecodeError) as exc:
                raise CoveConfigError(
                    f"cannot read the file COVE_API_KEY_FILE names ({type(exc).__name__})"
                ) from None
        if not key:
            raise CoveConfigError(
                "set COVE_API_KEY, or COVE_API_KEY_FILE to a file holding the key"
            )
        # No HTTP header can carry such a key, and further on the error would repeat it.
        if not re.fullmatch(r"[!-~]+", key):
            raise CoveConfigError(
                "the Cove API key has a space, a line break or another character that cannot be in "
                "a key; check COVE_API_KEY, or the file COVE_API_KEY_FILE names"
            )
        return cls(url, key)

    def client(self) -> CoveClient:
        return CoveClient(self.url, token=self.api_key)

    def async_client(self) -> AsyncCoveClient:
        return AsyncCoveClient(self.url, token=self.api_key)


class Patience:
    """How long to wait before asking a busy server again.

    A 429 is refused before anything happens, so it is always safe to repeat. A 503 is repeated
    only when ``unavailable`` is set, which is for calls that do no harm when they run twice.
    """

    def __init__(self, *, unavailable: bool = False) -> None:
        self._unavailable = unavailable
        self._deadline = time.monotonic() + RETRY_BUDGET_S
        self._delay = 0.5

    def after(self, exc: RateLimitError | UnavailableError) -> float:
        """The seconds to wait, or ``exc`` again when it should not be repeated."""
        if isinstance(exc, UnavailableError) and not self._unavailable:
            raise exc
        wait = max(self._delay, float(exc.retry_after_secs or 0))
        if time.monotonic() + wait > self._deadline:
            raise exc
        self._delay = min(self._delay * 2, 8.0)
        return wait


def when_free(call: Callable[[], T], *, unavailable: bool = False) -> T:
    """Run ``call``, waiting and trying again while the server says it is busy."""
    patience = Patience(unavailable=unavailable)
    while True:
        try:
            return call()
        except (RateLimitError, UnavailableError) as exc:
            wait = patience.after(exc)
        _sleep(wait)


def wake_vm(cove: CoveClient, name: str) -> str:
    """Undo Cove's pause of an idle VM, and answer the state the VM is in after that.

    A VM that someone stopped stays stopped. When Cove refuses to wake a hibernated one, its error
    is passed on.
    """
    refusals: list[ConflictError] = []
    pending: ConflictError | None = None  # the last refusal, if the disk was still being stored
    calls = {"paused": cove.vms.resume, "hibernated": cove.vms.wake}
    deadline = time.monotonic() + _WAKE_TIMEOUT_S
    while True:
        found = when_free(lambda: cove.vms.get(name, timeout=15.0), unavailable=True)
        state = str(found.state)
        if state in _SETTLED:
            return state
        if time.monotonic() > deadline:
            if pending:
                raise pending
            return state
        if state == "hibernated" and len(refusals) == _WAKE_TRIES:
            raise refusals[-1]
        pending = None
        if call := calls.get(state):
            try:
                when_free(lambda call=call: call(name, timeout=ANSWER_TIMEOUT_S))  # type: ignore[misc]
            except ConflictError as exc:
                if exc.code != "invalid_state_transition":
                    raise  # no room for it, or no quota: the VM stays as it is
                # Something else has just done it, or Cove will not wake this VM; the next look
                # finds out.
                if state == "hibernated" and exc.message.endswith(_SYNC_PENDING):
                    pending = exc
                elif state == "hibernated":
                    refusals.append(exc)
            else:
                continue
        _sleep(2.0 if pending else 1.0)


class NotAwake(CoveError):
    """Cove had paused the VM, and it could not be woken: the refused call never started."""

    def __init__(self, why: BaseException) -> None:
        super().__init__(f"the VM was paused and could not be woken, so this did not run: {why}")


def when_awake(
    cove: CoveClient, name: str, call: Callable[[], T], *, unavailable: bool = False
) -> T:
    """``when_free``, waking the VM first if Cove has paused it for being idle.

    The server refuses a call to a paused VM before anything happens, so it can be repeated.
    """
    try:
        return when_free(call, unavailable=unavailable)
    except ConflictError as exc:
        if not asleep(exc) or not woken(cove, name):
            raise
    return when_free(call, unavailable=unavailable)


def woken(cove: CoveClient, name: str) -> bool:
    """Wake the VM after it refused a call. False if it is stopped, and stays so."""
    try:
        return wake_vm(cove, name) == "running"
    except CoveError as why:
        raise NotAwake(why) from why


def asleep(exc: ConflictError) -> bool:
    """Whether a call was refused because the VM is not running."""
    return exc.code == "invalid_state_transition"


def check_name_prefix(prefix: str) -> None:
    if not _NAME_PREFIX.fullmatch(prefix):
        raise ValueError(
            "name_prefix must be 2 to 19 lowercase letters, digits or hyphens, "
            "and must not start or end with a hyphen"
        )


def _name_refused(exc: CoveAPIError) -> bool:
    return exc.code == "vm_name_taken" or (
        exc.status == 400 and "name is reserved" in exc.message.lower()
    )


def create_vm(
    cove: CoveClient, *, name_prefix: str, ready_timeout: float, request: dict[str, Any]
) -> str:
    """Create a VM and wait until it runs. If anything goes wrong, delete it."""
    name = ""
    for attempt in range(1, _NAME_TRIES + 1):
        name = f"{name_prefix}-{secrets.token_hex(5)}"
        body = {**request, "name": name}
        try:
            when_free(lambda body=body: cove.vms.create(body, timeout=ANSWER_TIMEOUT_S))  # type: ignore[misc]
            break
        except CoveAPIError as exc:
            if exc.status >= 500:
                delete_vm(cove, name, unsure=True)
            if attempt == _NAME_TRIES or not _name_refused(exc):
                raise
        except BaseException:
            # The answer was lost or the caller gave up: the VM may exist.
            delete_vm(cove, name, unsure=True)
            raise
    try:
        _wait_until_running(cove, name, ready_timeout)
        logger.info("Created Cove VM %s", name)
    except BaseException:
        delete_vm(cove, name)
        raise
    return name


def delete_vm(cove: CoveClient, name: str, *, unsure: bool = False) -> None:
    """Delete a VM. A server error is a warning, so that it cannot hide the caller's own error.

    ``unsure`` is for a create whose answer is unknown. The server may still be working on it, so
    a name that it does not know yet is tried once more.
    """
    try:
        when_free(lambda: cove.vms.delete(name, timeout=ANSWER_TIMEOUT_S), unavailable=True)
    except NotFoundError:
        if unsure:
            _sleep(_LATE_CREATE_S)
            delete_vm(cove, name)
        return
    except CoveError as exc:
        logger.warning("could not delete Cove VM %s (%s); its expiry still applies", name, exc)
        return
    logger.info("Asked Cove to delete VM %s", name)


def _wait_until_running(cove: CoveClient, name: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            state = str(cove.vms.get(name, timeout=15.0).state)
            if state == "running":
                return
            if state == "failed":
                raise CoveError(f"VM {name} failed to start")
            problem = f"it is {state}"
        except (CoveConnectionError, RateLimitError, UnavailableError) as exc:
            problem = str(exc)
        if time.monotonic() + 1.0 > deadline:
            raise CoveError(f"VM {name} was not ready after {timeout:g} seconds ({problem})")
        _sleep(1.0)
