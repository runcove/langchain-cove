"""Commands and files, called as Deep Agents calls them."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from typing import Any, Self

import pytest
from cove_sdk import AuthenticationError, CoveError
from deepagents.backends.protocol import GrepResult
from stand_in import StandInCove

from langchain_cove import CoveSandbox, _sandbox


def until_nothing_runs(server: StandInCove) -> None:
    deadline = time.monotonic() + 5
    while server.running and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not server.running


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_command_gives_its_output_and_exit_code(sandbox: CoveSandbox, mode: str) -> None:
    command = "pwd; echo $GREETING; sleep 0.2; echo oops >&2; exit 3"
    if mode == "sync":
        result = sandbox.execute(command)
    else:
        result = asyncio.run(sandbox.aexecute(command))
    assert result.output == "/workspace\nhi there\noops\n"
    assert (result.exit_code, result.truncated) == (3, False)


def test_a_slow_command_is_stopped_and_its_output_kept(
    server: StandInCove, sandbox: CoveSandbox
) -> None:
    result = sandbox.execute("echo first; sleep 60", timeout=1)
    assert result.output == "first\n\n[Stopped after 1 seconds]"
    assert result.exit_code == 124
    until_nothing_runs(server)


def test_time_limits(server: StandInCove, sandbox: CoveSandbox) -> None:
    for asked, sent in ((None, 1800), (7, 7), (0, 86_400)):
        sandbox.execute("true", timeout=asked)
        assert server.execs()[-1]["timeout_secs"] == sent
    for refused in (-1, 86_401):
        with pytest.raises(ValueError, match="timeout must be"):
            sandbox.execute("true", timeout=refused)


def test_cancelling_stops_the_command(server: StandInCove, sandbox: CoveSandbox) -> None:
    async def work() -> None:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(sandbox.aexecute("sleep 60 & sleep 60"), timeout=0.5)

    asyncio.run(work())
    until_nothing_runs(server)


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_command_that_may_have_started_is_not_sent_again(
    server: StandInCove, sandbox: CoveSandbox, mode: str
) -> None:
    def run() -> str:
        if mode == "sync":
            return sandbox.execute("echo ran").output
        return asyncio.run(sandbox.aexecute("echo ran")).output

    before = len(server.execs())
    server.fail_next("POST", "/exec", 503, "unavailable")
    with pytest.raises(CoveError, match=r"unavailable.*may have run"):
        run()
    assert len(server.execs()) == before + 1
    server.fail_next("POST", "/exec", 429, "rate_limited")  # refused, so it did not start
    assert run() == "ran\n"


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_command_that_was_cut_off_shows_what_it_printed(
    server: StandInCove, sandbox: CoveSandbox, mode: str
) -> None:
    (vm,) = server.vms.values()
    vm.cut_next = True
    before = len(server.execs())
    command = "echo first; sleep 60"
    with pytest.raises(CoveError, match="may have run") as caught:
        if mode == "sync":
            sandbox.execute(command)
        else:
            asyncio.run(sandbox.aexecute(command))
    assert "first\n" in str(caught.value)
    assert len(server.execs()) == before + 1


def test_a_command_that_did_not_start_is_not_said_to_have_run(
    server: StandInCove, sandbox: CoveSandbox
) -> None:
    server.fail_next("POST", "/exec", 403, "scope_denied")
    with pytest.raises(CoveError) as caught:
        sandbox.execute("true")
    assert "may have run" not in str(caught.value)


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_deleted_workspace_is_made_again(sandbox: CoveSandbox, mode: str) -> None:
    def run(command: str) -> str:
        if mode == "sync":
            return sandbox.execute(command).output
        return asyncio.run(sandbox.aexecute(command)).output

    run("rm -rf /workspace")
    assert run("pwd") == "/workspace\n"
    run("rm -rf /workspace")
    assert sandbox.write("/workspace/f", "x").error is None


def test_very_long_output_is_cut_and_says_so(
    sandbox: CoveSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_sandbox, "OUTPUT_LIMIT", 10)
    result = sandbox.execute("printf 12345; sleep 0.2; printf 6789012; sleep 0.2; printf 3")
    assert (result.output, result.truncated) == ("1234567890", True)


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_command_too_long_to_send_still_runs(sandbox: CoveSandbox, mode: str) -> None:
    command = (
        f"cat > /workspace/long <<'END'\n{'é' * 40_000}\nEND\nwc -c < long; ls -A /tmp; exit 4"
    )
    if mode == "sync":
        result = sandbox.execute(command)
    else:
        result = asyncio.run(sandbox.aexecute(command))
    assert (result.output.split(), result.exit_code) == (["80001"], 4)


def test_deep_agents_own_file_tools_work(sandbox: CoveSandbox) -> None:
    path = "/workspace/new folder/it's.py"
    assert sandbox.write(path, "one\ntwo\nthree\n").error is None
    read = sandbox.read(path, offset=1, limit=1)
    assert read.file_data is not None and read.file_data["content"].strip() == "two"
    assert sandbox.edit(path, "two", "2").occurrences == 1
    assert sandbox.edit(path, "missing", "x").error
    listed = sandbox.ls("/workspace/new folder").entries
    assert listed is not None and [entry["path"] for entry in listed] == [path]
    found = sandbox.grep("three", "/workspace").matches
    assert found is not None and [match["line"] for match in found] == [3]
    matched = sandbox.glob("**/*.py", "/workspace").matches
    assert matched is not None and [entry["path"] for entry in matched] == [path]
    assert sandbox.delete(path).error is None
    assert sandbox.read(path).error
    assert sandbox.delete(path).error


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.usefixtures("small_image")
def test_an_image_without_bash_and_gnu_grep_works(server: StandInCove, mode: str) -> None:
    def grep(pattern: str, path: str = "/workspace", **options: Any) -> GrepResult:
        if mode == "sync":
            return sandbox.grep(pattern, path, **options)
        return asyncio.run(sandbox.agrep(pattern, path, **options))

    def places(result: GrepResult) -> list[str]:
        assert result.error is None and result.matches is not None
        root = "/workspace/"
        return [f"{m['path'].removeprefix(root)}:{m['line']}" for m in result.matches]

    with CoveSandbox.create() as sandbox:
        result = sandbox.execute("echo $0; command -v bash; exit 3")
        assert (result.output, result.exit_code) == ("sh\n", 3)
        for path, text in {
            "a.py": "one\ntwo two\nthree\n",
            "in/.hidden/b: 1.py": "Two\r\n",
            "in/c.txt": "two",
            ".git/d.py": "two\n",
        }.items():
            assert sandbox.write(f"/workspace/{path}", text).error is None
        sandbox.upload_files([("/workspace/data", b"two\0"), ("/workspace/latin", b"\xe9 two\n")])
        sandbox.execute("ln -s . loop; ln -s a.py link")
        assert places(grep("two")) == ["a.py:2", "latin:1", "in/c.txt:1"]
        assert places(grep("two", ignore_case=True, glob="*.py")) == [
            "a.py:2",
            "in/.hidden/b: 1.py:1",
        ]
        assert places(grep("one\nthree")) == ["a.py:1", "a.py:3"]
        assert places(grep("two", "/workspace/a.py")) == ["a.py:2"]
        assert places(grep("two", "/workspace/.git")) == [".git/d.py:1"]
        assert places(grep("two", glob="in/*.txt")) == ["in/c.txt:1"]
        assert places(grep("t.o")) == []
        some = grep("two", max_count=1)
        assert (places(some), some.truncated) == (["a.py:2"], True)
        assert "no such file" in str(grep("two", "/workspace/none").error)


@pytest.mark.parametrize(
    "size", [24_900, 200_000]
)  # below and above the size it sends in a command
def test_a_long_edit(sandbox: CoveSandbox, size: int) -> None:
    path = "/workspace/text"
    sandbox.write(path, "a" * size)
    result = sandbox.edit(path, "a" * size, "b" * size)
    assert (result.error, result.occurrences) == (None, 1)
    assert sandbox.download_files([path])[0].content == b"b" * size
    assert sandbox.execute("ls -A /tmp").output == ""


def test_files_go_both_ways(server: StandInCove, sandbox: CoveSandbox) -> None:
    every_byte = bytes(range(256))
    sent = sandbox.upload_files([("/workspace/a/b/data", every_byte), ("relative", b"")])
    assert [answer.error for answer in sent] == [None, "invalid_path"]
    sandbox.execute("ln -s a/b linked; ln -s a/b/data link")
    got = sandbox.download_files(
        ["/workspace/linked/data", "/workspace/none", "/workspace/a", "relative", "/proc/1/mem"]
    )
    assert [answer.error for answer in got] == [
        None,
        "file_not_found",
        "is_directory",
        "invalid_path",
        "permission_denied",
    ]
    assert got[0].content == every_byte
    server.fail_next("PUT", "/files", 503, "unavailable")
    links = [("/workspace/link", b"new"), ("/workspace/linked/../up", b"up")]
    assert [answer.error for answer in sandbox.upload_files(links)] == [None, None]
    assert sandbox.execute("cat a/b/data").output == "new"


def test_a_large_file_reaches_a_new_folder_and_follows_a_link(sandbox: CoveSandbox) -> None:
    data = b"7" * 5_000_000
    sandbox.execute("mkdir folder; ln -s new linked")
    paths = ["/workspace/new/data", "/workspace/linked/more", "/workspace/folder"]
    sent = sandbox.upload_files([(path, data) for path in paths])
    assert [answer.error for answer in sent] == [None, None, "is_directory"]
    assert all(answer.content == data for answer in sandbox.download_files(paths[:2]))


def test_a_file_is_read_up_to_the_limit(server: StandInCove) -> None:
    server.add_vm("mine")
    for sandbox in (
        CoveSandbox.create(max_file_bytes=1000),
        CoveSandbox("mine", max_file_bytes=1000),
    ):
        with sandbox:
            sandbox.execute("head -c 1000 /dev/zero > most; head -c 1001 /dev/zero > more")
            paths = ["/workspace/more", "/workspace/most"]
            more, most = sandbox.download_files(paths)
            assert (most.content, most.error) == (bytes(1000), None)
            assert more.content is None and more.error is not None
            assert "/workspace/more" in more.error and "1000 bytes" in more.error
            assert "max_file_bytes" in more.error
    with pytest.raises(ValueError, match="max_file_bytes"):
        CoveSandbox.create(max_file_bytes=0)


@pytest.mark.parametrize(("stated", "taken"), [(3, 1100), (5000, 0)])
def test_a_wrong_size_does_not_get_a_file_past_the_limit(
    sandbox: CoveSandbox, monkeypatch: pytest.MonkeyPatch, stated: int, taken: int
) -> None:
    class Download:
        size = stated
        taken = 0

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def __iter__(self) -> Iterator[bytes]:
            for _ in range(50):
                self.taken += 100
                yield b"secret" + bytes(94)

    download = Download()
    monkeypatch.setattr(sandbox, "_max_file_bytes", 1000, raising=False)
    monkeypatch.setattr(sandbox._cove.vms.files, "download", lambda *_, **_options: download)
    (answer,) = sandbox.download_files(["/workspace/file"])
    assert download.taken == taken
    assert answer.content is None and answer.error is not None
    assert "max_file_bytes" in answer.error and "secret" not in answer.error


def test_a_path_through_a_file_is_an_error(sandbox: CoveSandbox) -> None:
    sandbox.execute("echo x > file")
    (answer,) = sandbox.upload_files([("/workspace/file/x", b"")])
    assert answer.error is not None
    assert answer.error.startswith("cannot open /workspace/file/x: mkdir: ")


def test_what_cove_cannot_do_is_raised(server: StandInCove, sandbox: CoveSandbox) -> None:
    """Deep Agents reads an error in a command's output as an empty folder or no match."""
    server.fail_next("POST", "/exec", 500, "internal")
    with pytest.raises(CoveError, match="internal"):
        sandbox.ls("/workspace")
    server.fail_next("GET", "/files", 401, "unauthorized")
    with pytest.raises(AuthenticationError):
        sandbox.download_files(["/workspace/x"])
    server.vms[sandbox.id].state = "stopped"
    with pytest.raises(CoveError):
        asyncio.run(sandbox.agrep("x", "/workspace"))


def test_a_listing_or_search_that_was_cut_off_is_an_error(
    sandbox: CoveSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox.execute("for n in $(seq 50); do echo needle > file-$n; done")
    monkeypatch.setattr(_sandbox, "OUTPUT_LIMIT", 500)
    for listed in (sandbox.ls("/workspace"), asyncio.run(sandbox.als("/workspace"))):
        assert listed.entries is None and "too long" in str(listed.error)
    for found in (
        sandbox.grep("needle", "/workspace"),
        asyncio.run(sandbox.agrep("needle", "/workspace")),
    ):
        assert found.matches is None and "too long" in str(found.error)
    assert sandbox.execute("seq 1000").truncated


@pytest.mark.parametrize(
    ("before", "says"),
    [
        ("kill -9 $$", "exit code -1"),
        ('python3() { command python3 "$@"; kill -9 $$; }', "exit code -1"),
        ("python3() { return 127; }", "python3"),
    ],
    ids=["killed", "killed at the end", "no python3"],
)
def test_a_listing_that_failed_is_not_an_empty_folder(
    server: StandInCove, before: str, says: str
) -> None:
    with CoveSandbox.create(env={"BASH_ENV": "/tmp/before"}) as sandbox:
        sandbox.execute(f"echo x > file; echo '{before}' > /tmp/before")
        for listed in (sandbox.ls("/workspace"), asyncio.run(sandbox.als("/workspace"))):
            assert listed.entries is None and says in str(listed.error)


def test_a_lost_command_says_when_only_the_end_is_shown() -> None:
    whole = str(_sandbox.LostCommand(CoveError("lost"), "a" * 20_000))
    assert "It printed:\n" + "a" * 20_000 in whole
    end = str(_sandbox.LostCommand(CoveError("lost"), "b" + "a" * 20_000))
    assert "The last 20,000 characters it printed:\n" + "a" * 20_000 in end and "\nb" not in end
