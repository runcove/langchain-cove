"""A Cove VM as the place where a Deep Agent runs commands and keeps files."""

from __future__ import annotations

import asyncio
import json
import posixpath
import secrets
import shlex
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from types import TracebackType
from typing import Any, NamedTuple, Self, TypeVar

from cove_sdk import (
    ConflictError,
    CoveAPIError,
    CoveError,
    ExecError,
    ExecExit,
    ExecPaused,
    ExecStderr,
    ExecStdout,
    FileNotRegularError,
    FilePathDeniedError,
    RateLimitError,
    VmFileNotFoundError,
)
from deepagents.backends.protocol import (
    ExecuteResponse,
    FileDownloadResponse,
    FileOperationError,
    FileUploadResponse,
    GrepResult,
    LsResult,
)
from deepagents.backends.sandbox import BaseSandbox

from ._vm import (
    ANSWER_TIMEOUT_S,
    Connection,
    NotAwake,
    Patience,
    asleep,
    check_name_prefix,
    create_vm,
    delete_vm,
    wake_vm,
    when_awake,
    woken,
)

T = TypeVar("T")
_NOT_FOUND = 127  # a shell's exit code when there is no such command
_TOO_LONG = "the result is too long to return in full; ask for less"

OUTPUT_LIMIT = 10_000_000
"""Characters of one command's output that are kept. Deep Agents shortens long output itself, and
its file tools need up to a few million characters unbroken."""
FILE_LIMIT = 100 * 1024 * 1024
"""Bytes: the default of ``max_file_bytes``, and a Cove server's own default for one file."""
_SHOWN = 20_000
"""Characters of its output in the error for a command that was lost."""
_LONGEST_COMMAND_S = 24 * 60 * 60
"""Cove's own limit."""
_LONG_COMMAND = 60_000
"""Bytes. Cove refuses a command over 64 KiB, and Deep Agents' edit tool can make one."""
_LARGE_FILE = 256 * 1024
"""From this size, a refused upload can end in a lost connection instead of Cove's answer."""
_SEARCH_S = 60
"""The limit of a search with ``_GREP``."""
_GRACE_S = 15.0
"""How much longer than the server we wait before giving up on an answer."""

_RUN_FILE = 'script=$(cat -- "$1") && rm -f -- "$1" && eval "$script"'
_IS_DIRECTORY = 21
_PREPARE = f"""
[ ! -d "$1" ] || exit {_IS_DIRECTORY}
mkdir -p -- "$(dirname -- "$1")" && readlink -f -- "$1"
"""


_IN_WORKSPACE = (
    "sh",
    "-c",
    '[ -d "$1" ] || mkdir -p -- "$1"; cd -- "$1" && shift && exec "$@"',
    "sh",
)
"""Starts a command in a folder, given as its first argument. Cove's own ``cwd`` must exist, so once
an agent had deleted the workspace no command would run, not even one to make it again."""

_LOOK = """
if command -v bash >/dev/null; then echo bash; fi
found=$(echo x | grep -HFZ --include='*' -e x 2>/dev/null | tr '\\000' @)
case $found in *@x) echo gnu-grep ;; esac
"""
"""Says which of the things that Alpine lacks an image has."""

_GREP = """
import fnmatch, json, os, sys

pattern, root, glob, skipped, ignore_case, most = json.loads(sys.argv[1])


def plain(text):
    return text.casefold() if ignore_case else text


def files():
    if not os.path.isdir(root):
        yield root
    for folder, folders, names in os.walk(root):
        folders[:] = sorted(name for name in folders if name not in skipped)
        for path in (os.path.join(folder, name) for name in sorted(names)):
            if os.path.isfile(path) and not os.path.islink(path):
                yield path


if not os.path.exists(root):
    sys.exit("no such file or folder")
wanted = plain(pattern).split("\\n")
found = 0
for path in files():
    if glob and not fnmatch.fnmatchcase(os.path.basename(path), glob):
        continue
    try:
        with open(path, "rb") as file:
            if b"\\0" in file.read(32768):
                continue
            file.seek(0)
            for number, line in enumerate(file, 1):
                line = line.decode(errors="replace").removesuffix("\\n")
                if any(text in plain(line) for text in wanted):
                    print(json.dumps({"path": path, "line": number, "text": line}))
                    found += 1
                    if most is not None and found > most:
                        sys.exit()
    except OSError:
        continue
"""
"""Deep Agents' search for an image whose ``grep`` is not GNU's. Deep Agents would run it with GNU's
options and hide the error, so that every search would find nothing."""


class LostCommand(CoveError):
    """A command that may have run, although no exit code came back."""

    def __init__(self, exc: CoveError, printed: str) -> None:
        if len(printed) > _SHOWN:
            printed = f" The last {_SHOWN:,} characters it printed:\n{printed[-_SHOWN:]}"
        elif printed:
            printed = f" It printed:\n{printed}"
        super().__init__(
            f"Cove lost contact with the command ({exc}). It may have run, in part or in full: "
            f"look before you run it again.{printed}"
        )


class CoveSandbox(BaseSandbox):
    """A running Cove VM, as a backend for ``create_deep_agent``.

    ``CoveSandbox.create()`` makes a VM, and closing the sandbox deletes it. ``CoveSandbox("name")``
    uses a VM of yours, which is never stopped or deleted. Use either in a ``with`` or an
    ``async with`` block, or call ``close()``.
    """

    def __init__(
        self,
        vm: str,
        *,
        workspace: str = "/workspace",
        env: Mapping[str, str] | None = None,
        command_timeout_s: int = 30 * 60,
        max_file_bytes: int = FILE_LIMIT,
        url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        """Use the VM named ``vm``. If Cove paused it for being idle, it is woken.

        Commands start in ``workspace``, which is made if it is missing, with ``env`` set. They are
        stopped after ``command_timeout_s`` seconds unless the agent asks for another limit.
        A file over ``max_file_bytes`` is not read into this program's memory: that is an error.
        Without ``url`` and ``api_key`` the connection comes from ``COVE_API_URL`` and
        ``COVE_API_KEY`` (or ``COVE_API_KEY_FILE``).
        """
        _check_options(workspace, command_timeout_s, max_file_bytes)
        self._connection = Connection.find(url, api_key)
        self._name = vm
        self._workspace = workspace
        self._env = dict(env or {})
        self._command_timeout_s = command_timeout_s
        self._max_file_bytes = max_file_bytes
        self._owned = False
        self._open = True
        self._closing = threading.Lock()
        self._cove = self._connection.client()
        try:
            state = wake_vm(self._cove, vm)
            if state != "running":
                raise CoveError(f"VM {vm} is {state}; start it first")
            looked = self._run(["sh", "-c", _LOOK])
            if looked.exit_code != 0:
                raise CoveError(f"could not create {workspace}: {looked.output.strip()}")
            has = looked.output.split()
            self._shell = "bash" if "bash" in has else "sh"
            self._gnu_grep = "gnu-grep" in has
        except BaseException:
            self._cove.close()
            raise

    @classmethod
    def create(
        cls,
        *,
        image: str | None = None,
        cpus: int | None = None,
        memory_mb: int | None = None,
        disk_size_gb: int | None = None,
        team: str | None = None,
        max_lifetime_secs: int = 4 * 60 * 60,
        name_prefix: str = "deep-agent",
        ready_timeout_s: float = 300.0,
        workspace: str = "/workspace",
        env: Mapping[str, str] | None = None,
        command_timeout_s: int = 30 * 60,
        max_file_bytes: int = FILE_LIMIT,
        url: str | None = None,
        api_key: str | None = None,
    ) -> Self:
        """Make a VM and wait until it is ready. Closing the sandbox deletes it.

        Cove itself deletes the VM after ``max_lifetime_secs`` (3600 or more), so a program that is
        killed leaves nothing behind for long.
        """
        _check_options(workspace, command_timeout_s, max_file_bytes)
        check_name_prefix(name_prefix)
        if max_lifetime_secs < 3600:
            raise ValueError("max_lifetime_secs must be at least 3600")
        wanted: dict[str, Any] = {
            "image": image,
            "cpus": cpus,
            "memory_mb": memory_mb,
            "disk_size_gb": disk_size_gb,
            "team": team,
            "ttl_policy": {"max_lifetime_secs": max_lifetime_secs},
        }
        request = {key: value for key, value in wanted.items() if value is not None}
        connection = Connection.find(url, api_key)
        with connection.client() as cove:
            name = create_vm(
                cove, name_prefix=name_prefix, ready_timeout=ready_timeout_s, request=request
            )
            try:
                sandbox = cls(
                    name,
                    workspace=workspace,
                    env=env,
                    command_timeout_s=command_timeout_s,
                    max_file_bytes=max_file_bytes,
                    url=connection.url,
                    api_key=connection.api_key,
                )
            except BaseException:
                delete_vm(cove, name)
                raise
        sandbox._owned = True
        return sandbox

    @classmethod
    async def acreate(cls, **options: Any) -> Self:
        """``create()`` for async code. A VM that is ready after you gave up is deleted."""
        # Under the lock exactly one side has the sandbox: the thread, until it puts it in ``made``.
        lock = threading.Lock()
        made: list[Self] = []
        gave_up = False

        def make() -> None:
            sandbox = cls.create(**options)
            with lock:
                if not gave_up:
                    made.append(sandbox)
                    return
            sandbox.close()

        try:
            await asyncio.to_thread(make)
        except asyncio.CancelledError:
            with lock:
                gave_up = True
            if made:
                await asyncio.shield(made[0].aclose())
            raise
        return made[0]

    def close(self) -> None:
        """Delete the VM if this sandbox made it. Nothing runs through the sandbox after this."""
        with self._closing:
            if not self._open:
                return
            self._open = False
            try:
                if self._owned:
                    delete_vm(self._cove, self._name)
            finally:
                self._cove.close()

    async def aclose(self) -> None:
        """``close()`` for async code."""
        await asyncio.to_thread(self.close)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    @property
    def id(self) -> str:
        """The VM's name."""
        return self._name

    # -- commands

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        """Run a command in the workspace, with ``bash``, or ``sh`` if the image has no ``bash``.

        A ``timeout`` of 0 means as long as Cove allows, which is a day. A command that may have
        started is never sent twice.
        """
        limit = self._limit(timeout)
        return self._run(self._argv(command), limit)

    async def aexecute(
        self,
        command: str,
        *,
        timeout: int | None = None,
    ) -> ExecuteResponse:
        """``execute()`` for async code. Cancelling it stops the command in the VM."""
        limit = self._limit(timeout)
        argv = await asyncio.to_thread(self._argv, command)
        # A client of its own: a kept one would belong to the event loop that first used it.
        async with self._connection.async_client() as cove:
            patience = Patience()
            retried = False
            request = self._request(argv, limit)
            while True:
                output = _Output(limit)
                try:
                    async with cove.vms.exec(self._name, **request) as stream:
                        async for event in stream:
                            if (done := output.add(event)) is not None:
                                return done
                    raise CoveError("the server closed the command's output early")
                except RateLimitError as exc:
                    wait = patience.after(exc)
                except ConflictError as exc:
                    if retried or not asleep(exc):
                        raise
                    if not await asyncio.to_thread(woken, self._cove, self._name):
                        raise
                    retried, wait = True, 0.0
                except CoveError as exc:
                    raise output.lost(exc) from exc
                await asyncio.sleep(wait)

    def _limit(self, timeout: int | None) -> int:
        if timeout is None:
            return self._command_timeout_s
        if not 0 <= timeout <= _LONGEST_COMMAND_S:
            raise ValueError(f"timeout must be from 0 to {_LONGEST_COMMAND_S} seconds")
        return timeout or _LONGEST_COMMAND_S

    def _argv(self, command: str) -> list[str]:
        if len(command.encode()) <= _LONG_COMMAND:
            return [self._shell, "-c", command]
        path = f"/tmp/.cove-command-{secrets.token_hex(8)}"
        self._upload(path, command.encode())
        return [self._shell, "-c", _RUN_FILE, self._shell, path]

    def _request(self, argv: list[str], limit: int) -> dict[str, Any]:
        self._check_open()
        return {
            "command": [*_IN_WORKSPACE, self._workspace, *argv],
            "timeout_secs": limit,
            "env": self._env or None,
            "timeout": limit + _GRACE_S,
        }

    def _run(self, argv: list[str], limit: int = 60) -> ExecuteResponse:
        output = _Output(limit)
        request = self._request(argv, limit)
        try:
            return self._run_once(request, output)
        except CoveError as exc:
            raise output.lost(exc) from exc

    def _run_once(self, request: dict[str, Any], output: _Output) -> ExecuteResponse:
        stream = self._when_awake(
            lambda: self._cove.vms.exec(self._name, **request).__enter__(), unavailable=False
        )
        try:
            for event in stream:
                if (done := output.add(event)) is not None:
                    return done
        finally:
            stream.__exit__(None, None, None)
        raise CoveError("the server closed the command's output early")

    # -- files

    def ls(self, path: str) -> LsResult:
        try:
            with _checked(exits_zero=True):
                return super().ls(path)
        except _Unusable as exc:
            return LsResult(error=f"Path '{path}': {exc}")

    async def als(self, path: str) -> LsResult:
        try:
            with _checked(exits_zero=True):
                return await super().als(path)
        except _Unusable as exc:
            return LsResult(error=f"Path '{path}': {exc}")

    def grep(
        self, pattern: str, path: str | None = None, glob: str | None = None, **options: Any
    ) -> GrepResult:
        own = self._own_grep(pattern, path, glob, **options)
        try:
            with _checked():
                if own:
                    return _found(self.execute(own, timeout=_SEARCH_S), path, **options)
                return super().grep(pattern, path, glob, **options)
        except _Unusable as exc:
            return GrepResult(error=f"Path '{path or '.'}': {exc}")

    async def agrep(
        self, pattern: str, path: str | None = None, glob: str | None = None, **options: Any
    ) -> GrepResult:
        own = self._own_grep(pattern, path, glob, **options)
        try:
            with _checked():
                if own:
                    return _found(await self.aexecute(own, timeout=_SEARCH_S), path, **options)
                return await super().agrep(pattern, path, glob, **options)
        except _Unusable as exc:
            return GrepResult(error=f"Path '{path or '.'}': {exc}")

    def _own_grep(
        self,
        pattern: str,
        path: str | None,
        glob: str | None,
        *,
        max_count: int | None = None,
        ignore_case: bool = False,
    ) -> str:
        """The command for a search, or "" when Deep Agents' own works in this VM."""
        if self._gnu_grep or (glob and "/" in glob):  # for such a glob it does not use grep
            return ""
        root = path or "."
        skipped = [name for name in self.grep_exclude_dirs if name != posixpath.basename(root)]
        asked = json.dumps([pattern, root, glob, skipped, ignore_case, max_count])
        return shlex.join(["python3", "-c", _GREP, asked])

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Write files, making missing folders. A file that fails does not stop the others."""
        self._check_open()
        return [
            FileUploadResponse(path=path, error=_problem(lambda p=path, d=data: self._upload(p, d)))  # type: ignore[misc]
            for path, data in files
        ]

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """Read whole files. A file that fails does not stop the others."""
        self._check_open()
        answers = []
        for path in paths:
            found: list[bytes] = []
            error = _problem(lambda p=path, f=found: f.append(self._download(p)))  # type: ignore[misc]
            answers.append(
                FileDownloadResponse(path=path, content=found[0] if found else None, error=error)
            )
        return answers

    def _upload(self, path: str, data: bytes) -> None:
        def put(real: str) -> None:
            self._cove.vms.files.upload(self._name, real, data, timeout=ANSWER_TIMEOUT_S)

        path = _absolute(path)
        if len(data) < _LARGE_FILE:
            try:
                return self._when_awake(lambda: put(path))
            except (VmFileNotFoundError, FileNotRegularError):
                pass  # no such folder yet, or a symlink, which Cove's file API does not follow
        real = self._real_path(_PREPARE, path)
        self._when_awake(lambda: put(real))

    def _download(self, path: str) -> bytes:
        def get(real: str) -> bytes:
            files = self._cove.vms.files
            with files.download(self._name, real, timeout=ANSWER_TIMEOUT_S) as download:
                self._check_size(path, download.size)
                parts: list[bytes] = []
                size = 0
                for chunk in download:  # counted too: the size a server states may be wrong
                    size += len(chunk)
                    self._check_size(path, size)
                    parts.append(chunk)
            return b"".join(parts)

        path = _absolute(path)
        try:
            return self._when_awake(lambda: get(path))
        except FileNotRegularError:
            real = self._real_path('readlink -f -- "$1"', path)
            if real == path:
                raise
        return self._when_awake(lambda: get(real))

    def _check_size(self, path: str, size: int) -> None:
        if size > self._max_file_bytes:
            raise CoveError(
                f"cannot read {path}: the file is over the limit of {self._max_file_bytes} bytes; "
                "raise max_file_bytes to allow more"
            )

    def _real_path(self, script: str, path: str) -> str:
        found = self._run(["sh", "-c", script, "sh", path])
        if found.exit_code == _IS_DIRECTORY:
            raise _Refused("is_directory")
        if found.exit_code != 0:
            # Not every mkdir names the path: Ubuntu 26.04's says "mkdir: Already exists".
            raise CoveError(f"cannot open {path}: {found.output.strip() or 'not found'}")
        return found.output.removesuffix("\n")

    def _when_awake(self, call: Callable[[], T], *, unavailable: bool = True) -> T:
        return when_awake(self._cove, self._name, call, unavailable=unavailable)

    def _check_open(self) -> None:
        if not self._open:
            raise CoveError("this CoveSandbox is closed")


class _Checks(NamedTuple):
    whole: bool = False
    exits_zero: bool = False


_NO_CHECKS = _Checks()
_checks: ContextVar[_Checks] = ContextVar("_checks", default=_NO_CHECKS)


class _Unusable(Exception):
    pass


@contextmanager
def _checked(*, exits_zero: bool = False) -> Iterator[None]:
    """Refuse output that was cut off, and with ``exits_zero`` that of a command that failed.

    Deep Agents looks at neither for ``ls``, and not at the first for ``grep``: it would take a part
    for everything, and nothing for an empty folder.
    """
    token = _checks.set(_Checks(True, exits_zero))
    try:
        yield
    finally:
        _checks.reset(token)


class _Output:
    """What a command has printed so far, both streams together in the order they arrived."""

    def __init__(self, limit_s: int) -> None:
        self._limit_s = limit_s
        self._parts: list[str] = []
        self._room = OUTPUT_LIMIT
        self._cut = False

    def add(self, event: object) -> ExecuteResponse | None:
        """Take in one event. The last one gives the answer."""
        if isinstance(event, (ExecStdout, ExecStderr)):
            self._cut = self._cut or len(event.data) > self._room
            self._parts.append(event.data[: self._room])
            self._room -= len(self._parts[-1])
        elif isinstance(event, ExecExit):
            if event.timed_out:
                self._parts.append(f"\n[Stopped after {self._limit_s} seconds]")
            checks = _checks.get()
            if self._cut and checks.whole:
                raise _Unusable(_TOO_LONG)
            if event.code != 0 and checks.exits_zero:
                why = "there is no python3" if event.code == _NOT_FOUND else "the command failed"
                raise _Unusable(f"{why} (exit code {event.code})")
            return ExecuteResponse("".join(self._parts), event.code, self._cut)
        elif isinstance(event, ExecError):
            raise CoveError(event.error)
        elif isinstance(event, ExecPaused):
            raise CoveError(f"the VM is no longer running ({event.new_state})")
        return None

    def lost(self, exc: CoveError) -> CoveError:
        """The error to raise for ``exc``: itself if the command cannot have started."""
        if isinstance(exc, NotAwake) or (isinstance(exc, CoveAPIError) and exc.status < 500):
            return exc
        return LostCommand(exc, "".join(self._parts))


def _found(
    result: ExecuteResponse, path: str | None, *, max_count: int | None = None, **_: Any
) -> GrepResult:
    if result.exit_code != 0:
        why = result.output.strip().rpartition("\n")[2] or "the search failed"
        return GrepResult(error=f"Path '{path or '.'}': {why}")
    matches = [json.loads(line) for line in result.output.splitlines()]
    return GrepResult(
        matches=matches[:max_count], truncated=max_count is not None and len(matches) > max_count
    )


class _Refused(Exception):
    """A file call that cannot work, with Deep Agents' own word for why."""

    def __init__(self, why: FileOperationError) -> None:
        super().__init__(why)
        self.why: FileOperationError = why


def _absolute(path: str) -> str:
    if not path.startswith("/") or "\0" in path:
        raise _Refused("invalid_path")
    return posixpath.normpath(path)


def _problem(work: Callable[[], object]) -> FileOperationError | str | None:
    try:
        work()
    except _Refused as exc:
        return exc.why
    except VmFileNotFoundError:
        return "file_not_found"
    except FilePathDeniedError:
        return "permission_denied"
    except FileNotRegularError:
        return "is_directory"
    except CoveAPIError as exc:
        if exc.code == "vm_not_found" or exc.status in (401, 403):
            raise  # no other file would do better
        return str(exc)
    except CoveError as exc:
        return str(exc)
    return None


def _check_options(workspace: str, command_timeout_s: int, max_file_bytes: int) -> None:
    if not workspace.startswith("/"):
        raise ValueError("workspace must be an absolute path")
    if not 1 <= command_timeout_s <= _LONGEST_COMMAND_S:
        raise ValueError(f"command_timeout_s must be from 1 to {_LONGEST_COMMAND_S}")
    if max_file_bytes < 1:
        raise ValueError("max_file_bytes must be at least 1")
