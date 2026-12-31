"""A stand-in Cove server on your own machine, for tests and for trying the example offline.

It answers the API calls the sandbox makes. A "VM" is a temporary folder, and commands are real
commands that run on YOUR machine, as you: this is no sandbox, so give it only commands you trust.
``/workspace`` and ``/tmp`` in a command mean folders inside that temporary folder.
Other users of the machine can reach its port, so it answers only calls with the key of this run.

    with (
        StandInCove() as server,
        CoveSandbox.create(url=server.url, api_key=server.api_key) as sandbox,
    ):
        ...
"""

from __future__ import annotations

import base64
import codecs
import hashlib
import json
import os
import queue
import re
import secrets
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import IO, Any
from urllib.parse import parse_qs, urlsplit

from cove_sdk import API_VERSION

_GUEST_PATH = re.compile(r"(?<![\w./-])/(?=(?:workspace|tmp|large_tool_results)(?![\w.-]))")
_ENCODED = re.compile(r"(?<=b64decode\(')[A-Za-z0-9+/=]*(?='\))")  # how Deep Agents passes paths
_EDIT = re.compile(r"^[A-Za-z0-9+/=]+(?=\n__DEEPAGENTS_EDIT_EOF__)", re.M)  # and its edits
_LARGE = 1_000_000


@dataclass
class Vm:
    name: str
    root: Path
    request: dict[str, Any] = field(default_factory=dict)
    state: str = "running"
    cut_next: bool = False
    """Lose the connection after the next command's first output."""
    no_wake: str = ""
    """Why Cove will not wake it when it is hibernated, in Cove's words."""
    sync_pending: int = 0
    """So many starts and wakes are refused because Cove still stores the disk."""

    def to_host(self, text: str) -> str:
        def inside(match: re.Match[str]) -> str:
            decoded = base64.b64decode(match[0]).decode()
            return base64.b64encode(self.to_host(decoded).encode()).decode()

        def in_edit(match: re.Match[str]) -> str:
            edit = json.loads(base64.b64decode(match[0]))
            edit["path"] = self.to_host(edit["path"])
            return base64.b64encode(json.dumps(edit).encode()).decode()

        text = _EDIT.sub(in_edit, _ENCODED.sub(inside, text))
        return _GUEST_PATH.sub(lambda _: f"{self.root}/", text)


@dataclass
class Call:
    method: str
    path: str
    body: Any


@dataclass
class _Refusal(Exception):
    status: int
    code: str
    headers: dict[str, str] = field(default_factory=dict)
    body: dict[str, Any] | None = None


class StandInCove:
    def __init__(self) -> None:
        self.api_key = secrets.token_urlsafe(32)
        self.vms: dict[str, Vm] = {}
        self.deleted: list[str] = []
        self.calls: list[Call] = []
        self.running: set[int] = set()
        """The process ids of commands that have not ended."""
        self.new_vm_state = "running"
        self.wake_first = False
        """Someone wakes the VM just before the next wake arrives, which Cove then refuses."""
        self.faults: list[tuple[str, str, _Refusal | None]] = []

    def fail_next(self, method: str, ending: str, status: int, code: str, **headers: str) -> None:
        """Refuse the next ``method`` call whose path ends in ``ending``."""
        named = {name.replace("_", "-"): value for name, value in headers.items()}
        self.faults.append((method, ending, _Refusal(status, code, named)))

    def deny_next(self, method: str, ending: str, reason: dict[str, Any]) -> None:
        """Refuse as Cove does for want of quota or room: numbers, and no message."""
        self.faults.append((method, ending, _Refusal(409, reason["code"], body=reason)))

    def go_silent(self, method: str, ending: str) -> None:
        """Never answer the next such call."""
        self.faults.append((method, ending, None))

    def execs(self) -> list[dict[str, Any]]:
        return [call.body for call in self.calls if call.path.endswith("/exec")]

    def add_vm(self, name: str, state: str = "running") -> Vm:
        vm = Vm(name, self._dir / name, state=state)
        for folder in ("root", "tmp"):
            (vm.root / folder).mkdir(parents=True)
        self.vms[name] = vm
        return vm

    def __enter__(self) -> StandInCove:
        self._dir = Path(tempfile.mkdtemp(prefix="stand-in-cove-")).resolve()
        stand_in = self

        class Handler(_Handler):
            cove = stand_in

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._http.server_port}"
        threading.Thread(target=self._http.serve_forever, args=(0.05,), daemon=True).start()
        return self

    def __exit__(self, *_: object) -> None:
        self._http.shutdown()
        self._http.server_close()
        for pid in list(self.running):
            _kill(pid)
        shutil.rmtree(self._dir, ignore_errors=True)


class _Handler(BaseHTTPRequestHandler):
    cove: StandInCove
    protocol_version = "HTTP/1.1"

    def log_message(self, *_: object) -> None:
        pass

    def do_GET(self) -> None:
        self._handle()

    do_POST = do_PUT = do_DELETE = do_GET

    def _handle(self) -> None:
        self._size = int(self.headers.get("content-length") or 0)
        self._data = self.rfile.read(self._size) if self._size <= _LARGE else None
        try:
            self._route()
        except _Refusal as refusal:
            body = refusal.body or {"code": refusal.code, "message": refusal.code}
            # A large body is still unread: closing now breaks the connection, as Cove's can.
            self.close_connection = self._data is None
            self._json(refusal.status, body, refusal.headers)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _json(self, status: int, body: Any = None, headers: dict[str, str] | None = None) -> None:
        data = b"" if body is None else json.dumps(body).encode()
        self._bytes(status, data, {"content-type": "application/json", **(headers or {})})

    def _bytes(self, status: int, data: bytes, headers: dict[str, str]) -> None:
        self._start(status, {**headers, "content-length": str(len(data))})
        self.wfile.write(data)

    def _start(self, status: int, headers: dict[str, str]) -> None:
        self.send_response(status)
        for name, value in {"x-cove-api-version": str(API_VERSION), **headers}.items():
            self.send_header(name, value)
        self.end_headers()

    def _route(self) -> None:
        cove, method = self.cove, self.command
        given = (self.headers.get("authorization") or "").encode()
        if not secrets.compare_digest(given, f"Bearer {cove.api_key}".encode()):
            raise _Refusal(401, "unauthorized")
        url = urlsplit(self.path)
        is_json = (self.headers.get("content-type") or "").startswith("application/json")
        body: Any = json.loads(self._data) if is_json and self._data else None
        cove.calls.append(Call(method, url.path, body))
        for fault in cove.faults:
            if fault[0] == method and url.path.endswith(fault[1]):
                cove.faults.remove(fault)
                if fault[2] is None:
                    self.close_connection = True
                    return self._wait_for_the_caller_to_leave()
                raise fault[2]
        if url.path == "/api/vms" and method == "POST":
            if body["name"] in cove.vms:
                raise _Refusal(409, "vm_name_taken")
            cove.add_vm(body["name"], "creating").request = body
            return self._json(202, {"name": body["name"]})
        name, _, action = url.path.removeprefix("/api/vms/").partition("/")
        vm = cove.vms.get(name)
        if vm is None:
            raise _Refusal(404, "vm_not_found")
        if not action and method == "DELETE":
            del cove.vms[name]
            cove.deleted.append(name)
            return self._json(202)
        if not action:
            return self._describe(vm)
        if action == "wake" and vm.state == "hibernated":
            code = "invalid_state_transition"
            if vm.sync_pending:
                vm.sync_pending -= 1
                why = f"conflict: VM {vm.name}: sync pending to remote storage"
                raise _Refusal(409, code, body={"code": code, "message": why})
            if vm.no_wake:
                raise _Refusal(409, code, body={"code": code, "message": vm.no_wake})
            if cove.wake_first:
                vm.state = "running"
        if vm.state == {"resume": "paused", "wake": "hibernated"}.get(action):
            vm.state = "running"
            return self._json(204 if action == "wake" else 200)
        if vm.state != "running" or action in ("resume", "wake"):
            raise _Refusal(409, "invalid_state_transition")
        if action == "exec":
            return self._exec(vm, body)
        return self._file(vm, parse_qs(url.query)["path"][0])

    def _describe(self, vm: Vm) -> None:
        state = vm.state
        if state == "creating":  # one poll sees it being made; the next finds it ready
            vm.state = self.cove.new_vm_state
        at = "2026-01-01T00:00:00Z"
        self._json(
            200,
            {
                "auto_pause_policy": {"type": "auto_pause", "idle_timeout_secs": 600},
                "created_at": at,
                "updated_at": at,
                "disk_size_gb": 10,
                "image": "stand-in",
                "mac_address": "02:00:00:00:00:01",
                "memory_mb": 2048,
                "vcpus": 2,
                "name": vm.name,
                "state": state,
                "vm_id": "0199a000-0000-7000-8000-000000000000",
            },
        )

    def _file(self, vm: Vm, path: str) -> None:
        target = vm.root / path.lstrip("/")
        parents = [p for p in target.parents if vm.root in p.parents]
        if path.startswith("/proc/"):
            raise _Refusal(403, "file_path_denied")
        if any(p.is_symlink() or (p.exists() and not p.is_dir()) for p in parents):
            raise _Refusal(422, "file_not_regular")
        if target.is_symlink() or target.is_dir():
            raise _Refusal(422, "file_not_regular")
        if not (target.parent if self.command == "PUT" else target).exists():
            raise _Refusal(404, "file_not_found")
        if self.command == "GET":
            data = target.read_bytes()
            return self._bytes(200, data, {"content-type": "application/octet-stream"})
        data = self.rfile.read(self._size) if self._data is None else self._data
        # A command too long to send comes as a file; its paths need the same change as any other.
        is_command = path.startswith("/tmp/.cove-command-")
        target.write_bytes(vm.to_host(data.decode()).encode() if is_command else data)
        sha256 = hashlib.sha256(data).hexdigest()
        self._json(200, {"path": path, "size": len(data), "mode": 0o644, "sha256": sha256})

    def _exec(self, vm: Vm, body: dict[str, Any]) -> None:
        """Run one command and send its events. A caller that goes away kills it, as in Cove."""
        if sum(len(part.encode()) for part in body["command"]) > 64 * 1024:
            raise _Refusal(400, "validation_failed")
        self._start(
            200,
            {
                "content-type": "text/event-stream",
                "x-cove-exec-encoding": "json",
                "connection": "close",
            },
        )
        self.close_connection = True
        asked = body.get("cwd")
        cwd = vm.to_host(asked) if asked else f"{vm.root}/root"
        if not Path(cwd).is_dir():
            return self._event(
                "error", {"error": f"cwd {asked!r} does not exist or is not a directory"}
            )
        env = {
            "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]]),
            "HOME": f"{vm.root}/root",
            **{key: vm.to_host(value) for key, value in (body.get("env") or {}).items()},
        }
        process = subprocess.Popen(
            [vm.to_host(part) for part in body["command"]],
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        self.cove.running.add(process.pid)
        try:
            timed_out = self._send_output(vm, process, body.get("timeout_secs") or 30)
            code = process.wait()
            if code < 0:
                code = -1  # all that Cove says about a signal
            self._event("exit", {"code": 124 if timed_out else code, "timed_out": timed_out})
        finally:
            _kill(process.pid)
            process.wait()
            self.cove.running.discard(process.pid)

    def _send_output(self, vm: Vm, process: subprocess.Popen[bytes], limit: float) -> bool:
        events: queue.Queue[tuple[str, str] | None] = queue.Queue()
        for kind, pipe in (("stdout", process.stdout), ("stderr", process.stderr)):
            assert pipe is not None
            threading.Thread(target=_pump, args=(vm, kind, pipe, events), daemon=True).start()
        deadline = time.monotonic() + limit
        timed_out = False
        still_open = 2
        while still_open:
            try:
                event = events.get(timeout=0.05)
            except queue.Empty:
                if self._caller_left():
                    raise BrokenPipeError from None
                if not timed_out and time.monotonic() > deadline:
                    timed_out = True
                    _kill(process.pid)
                continue
            if event is None:
                still_open -= 1
            else:
                self._event(*event)
                if vm.cut_next:
                    vm.cut_next = False
                    raise BrokenPipeError
        return timed_out

    def _wait_for_the_caller_to_leave(self) -> None:
        while not self._caller_left():
            time.sleep(0.01)

    def _caller_left(self) -> bool:
        ready, _, _ = select.select([self.connection], [], [], 0)
        return bool(ready) and self.connection.recv(1, socket.MSG_PEEK) == b""

    def _event(self, kind: str, data: object) -> None:
        self.wfile.write(f"event: {kind}\ndata: {json.dumps(data)}\n\n".encode())
        self.wfile.flush()


def _pump(vm: Vm, kind: str, pipe: IO[bytes], events: queue.Queue[tuple[str, str] | None]) -> None:
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    while chunk := os.read(pipe.fileno(), 65536):
        events.put((kind, decoder.decode(chunk).replace(str(vm.root), "")))
    pipe.close()
    events.put(None)


def _kill(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass  # it has already gone (macOS answers EPERM for a group of zombies)
