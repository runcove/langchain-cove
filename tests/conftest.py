from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from stand_in import StandInCove

from langchain_cove import CoveSandbox, _vm

NO_WAKE = (
    "the VM's maximum lifetime is over, so Cove would delete it, with its disk, within about a "
    "minute of waking it. To keep it, first run "
    "`cove expiry mine set --max-lifetime <duration, or never>`"
)
"""What Cove says of a hibernated VM that it will not wake."""


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[StandInCove]:
    """A stand-in server, with the settings that lead to it."""
    with StandInCove() as server:
        monkeypatch.setenv("COVE_API_URL", server.url)
        monkeypatch.setenv("COVE_API_KEY", server.api_key)
        yield server


@pytest.fixture
def sandbox(server: StandInCove) -> Iterator[CoveSandbox]:
    with CoveSandbox.create(env={"GREETING": "hi there"}) as sandbox:
        yield sandbox


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The adapter's waits, in seconds, taken without waiting."""
    taken: list[float] = []
    monkeypatch.setattr(_vm, "_sleep", taken.append)
    return taken


_NO_GNU_GREP = """#!/bin/sh
case "$*" in *-*Z*|*--*) echo "grep: unrecognized option" >&2; exit 1 ;; esac
exec {grep} "$@"
"""


@pytest.fixture
def small_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An image like Alpine's: no bash, and a grep without GNU's options."""
    tools = "sh cat cp dirname ln ls mkdir mv readlink rm seq sleep test tr true wc"
    for tool in tools.split():
        (tmp_path / tool).symlink_to(shutil.which(tool) or tool)
    grep = tmp_path / "grep"
    grep.write_text(_NO_GNU_GREP.format(grep=shutil.which("grep")))
    grep.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
