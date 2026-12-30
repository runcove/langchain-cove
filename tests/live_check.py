"""Check the sandbox against a real Cove server, with one VM of its own. Not run by pytest.

    python tests/live_check.py --name-prefix deep-agent

It reads the same settings as the sandbox and deletes the VM at the end.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time

from cove_sdk import NotFoundError

from langchain_cove import CoveSandbox, _vm

failed: list[str] = []


def check(what: str, ok: bool, seen: object = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {what}{'' if ok else f': {seen!r}'}", flush=True)
    if not ok:
        failed.append(what)


def commands(sandbox: CoveSandbox) -> None:
    seen = sandbox.execute("pwd; echo $GREETING; exit 3")
    check(
        "a command runs in the workspace",
        (seen.output, seen.exit_code) == ("/workspace\nhi there\n", 3),
        seen,
    )
    seen = sandbox.execute("sleep 35; echo late")
    check("a command may outlast 30 seconds", seen.output == "late\n", seen)
    began = time.monotonic()
    seen = sandbox.execute("echo first; sleep 60", timeout=2)
    quick = time.monotonic() - began < 10
    check("a slow command is stopped", quick and seen.output.startswith("first\n"), seen)
    seen = sandbox.execute("kill -9 $$")
    check("a signal gives exit code -1", seen.exit_code == -1, seen)
    long = f"cat > long <<'END'\n{'x' * 80_000}\nEND\nwc -c < long"
    seen = sandbox.execute(long)
    check("a command over 64 KiB runs", seen.output.strip() == "80001", seen.output[:200])


async def cancelling(sandbox: CoveSandbox) -> None:
    task = asyncio.create_task(sandbox.aexecute("echo $$ > pid; sleep 300 & echo $! > child; wait"))
    alive = 'n=0; for p in $(cat pid child); do kill -0 "$p" && n=$((n+1)); done 2>&-; echo $n'
    left = ""
    for _ in range(20):
        left = (await sandbox.aexecute(alive)).output
        if left == "2\n":
            break
        await asyncio.sleep(0.5)
    check("the command to cancel is running", left == "2\n", left)
    task.cancel()
    await asyncio.wait({task})
    for _ in range(20):
        left = (await sandbox.aexecute(alive)).output
        if left == "0\n":
            break
        await asyncio.sleep(0.5)
    check("cancelling stops the command and what it started", left == "0\n", left)


def files(sandbox: CoveSandbox) -> None:
    path = "/workspace/new folder/it's.txt"
    seen = sandbox.write(path, "one\ntwo\nthree\n")
    check("a file is written in a new folder", seen.error is None, seen)
    check("a file is edited", sandbox.edit(path, "two", "2").occurrences == 1)
    found = sandbox.grep("three", "/workspace").matches
    check("a search finds it", found is not None and len(found) == 1, found)
    entries = sandbox.ls("/workspace/new folder").entries
    check("a folder is listed", [e["path"] for e in entries or []] == [path], entries)
    data = bytes(range(256)) * 20_000
    sandbox.upload_files([("/workspace/data", data)])
    sandbox.execute("ln -s data linked")
    back = sandbox.download_files(["/workspace/linked", "/workspace/none"])
    check("five megabytes come back through a link", back[0].content == data, back[0].error)
    check("a missing file says so", back[1].error == "file_not_found", back[1].error)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the sandbox against a real server.")
    parser.add_argument("--name-prefix", default="deep-agent")
    parser.add_argument("--image")
    args = parser.parse_args()
    log = logging.getLogger("langchain_cove")
    log.setLevel(logging.INFO)
    log.addHandler(logging.StreamHandler(sys.stdout))
    began = time.monotonic()
    with (
        _vm.Connection.find().client() as cove,
        CoveSandbox.create(
            image=args.image,
            cpus=2,
            memory_mb=2048,
            max_lifetime_secs=3600,
            name_prefix=args.name_prefix,
            env={"GREETING": "hi there"},
        ) as sandbox,
    ):
        print(f"     the VM was ready after {time.monotonic() - began:.0f} seconds")
        commands(sandbox)
        asyncio.run(cancelling(sandbox))
        files(sandbox)
        with CoveSandbox(sandbox.id) as joined:
            check("a VM can be joined by name", joined.execute("cat data | wc -c").exit_code == 0)
        cove.vms.pause(sandbox.id)  # as Cove does when a VM is idle
        seen = sandbox.execute("echo awake")
        check("a paused VM is woken by a command", seen.output == "awake\n", seen)
        cove.vms.pause(sandbox.id)
        seen = asyncio.run(sandbox.aexecute("echo awake"))
        check("a paused VM is woken by an async command", seen.output == "awake\n", seen)
        cove.vms.pause(sandbox.id)
        back = sandbox.download_files(["/workspace/pid"])
        check("a paused VM is woken by a file call", back[0].error is None, back[0].error)
        sandbox.execute("rm -rf /workspace")
        seen = sandbox.execute("pwd")
        check("a deleted workspace is made again", seen.output == "/workspace\n", seen)
        sandbox.close()
        state = "there"
        for _ in range(60):
            try:
                state = str(cove.vms.get(sandbox.id).state)
            except NotFoundError:
                state = "gone"
            if state in ("gone", "deleted"):
                break
            time.sleep(1)
        check("the VM is deleted", state in ("gone", "deleted"), state)
    print(f"{len(failed)} failed" if failed else "all passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
