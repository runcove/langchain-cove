"""Deleting a VM when the program that made it ends, however it ends.

LangChain's terminal agent stops its server with a signal, and nothing in that process runs after
it. So a small program of our own waits for the end, and then deletes the VM.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys

from ._vm import Connection, delete_vm

logger = logging.getLogger(__name__)
_HELPER = f"""
import sys
line = sys.stdin.readline()
sys.stdin.read()  # returns when the other end is gone
if line.endswith("\\n"):
    from {__name__} import delete  # only now: it takes a lot of memory
    delete(line)
"""
_waiting: list[subprocess.Popen[bytes]] = []
"""Kept, because a helper starts work when its pipe closes."""


def delete_when_this_process_ends(connection: Connection, name: str) -> None:
    try:
        helper = subprocess.Popen(
            # -P: the folder we happen to be in is not a place to import from.
            [sys.executable, "-P", "-c", _HELPER],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,  # a closed terminal must not end it
        )
        assert helper.stdin is not None
        # Not as an argument, which every user of the machine can read.
        helper.stdin.write(json.dumps([connection.url, connection.api_key, name]).encode() + b"\n")
        helper.stdin.flush()
    except OSError as exc:
        logger.warning("Cove VM %s may stay until it expires if you are cut off (%s)", name, exc)
    else:
        _waiting.append(helper)


def delete(line: str) -> None:
    url, api_key, name = json.loads(line)
    with Connection(url, api_key).client() as cove:
        delete_vm(cove, name)
