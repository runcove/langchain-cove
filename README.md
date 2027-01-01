# Cove for LangChain Deep Agents

Run [Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview), LangChain's agents built on LangGraph, in a
Cove VM. The agent's commands and files live in a Linux machine of its own, made for the job and deleted after it. Your
computer is not touched.

**Only run code you trust in these VMs.** A VM can reach most of what the machine it runs on can reach, internal systems
included.

```python
from deepagents import create_deep_agent
from langchain_cove import CoveSandbox

with CoveSandbox.create(cpus=2) as sandbox:
    agent = create_deep_agent(model="<provider>:<model>", backend=sandbox)
    task = "Write a small Python script in /workspace and run it."
    result = agent.invoke({"messages": [("user", task)]})
print(result["messages"][-1].text)
```

In async code use `async with await CoveSandbox.acreate(cpus=2) as sandbox:` and `await agent.ainvoke(...)`.

`pip install langchain-cove` installs the newest version on the [releases page](https://github.com/runcove/langchain-cove/releases).
If that page is still empty, or to try the example below, install from a clone.

## Try it

This works on Linux and on Macs with Apple silicon. You need Git and Python 3.11 or newer. The Python that comes with
macOS is older: get a new one from [python.org](https://www.python.org/downloads/) or with `brew install python`.

**1. Install.** From a clone of [the repository](https://github.com/runcove/langchain-cove), in this README's folder:

```sh
python3 --version
python3 -m venv .venv
.venv/bin/pip install --require-hashes --only-binary :all: -r requirements-dev.lock
.venv/bin/pip install --no-deps --no-build-isolation .
```

The first line of output must say `Python 3.11` or higher. The last must start with `Successfully installed`; pip may
add a notice about a newer pip after it.

**2. Run the example on your own machine.** It needs no Cove server, no key and no model:

```sh
.venv/bin/python examples/sales_report.py
```

You should see exactly this, except that the ten characters after `deep-agent-` differ each time:

```text
Created Cove VM deep-agent-3f9c0a71be
The tool answered: Updated file /workspace/sales.csv
The tool answered: [Command succeeded with exit code 0]
The tool answered: Successfully replaced 1 instance(s) of the string in '/workspace/report.txt'
The tool answered: report.txt
sales.csv
Fruit sold: 42

[Command succeeded with exit code 0]
The agent said: The total is 42. It is in report.txt.
Asked Cove to delete VM deep-agent-3f9c0a71be
```

A small stand-in for a Cove server made that output, so no VM was involved. The adapter, the agent's tools and the
commands were real; the commands ran in a temporary folder on your machine.

**3. Run it in a real VM.** You need two things from a Cove server:

- **The address of its API.** It is not the address of the web app. Ask whoever runs the server.
- **A key** with five permissions: `vms:read`, `vms:write`, `vms:exec`, `files:read` and `files:write`. A key made with
  Cove's defaults has them. With the `cove` command signed in to that server, this puts one that lasts 90 days in a file
  that only you can read:

  ```sh
  cove login --reauth
  (umask 077; cove --no-json key create --label my-agent --quiet > "$HOME/.cove-agent-key")
  ```

  The first line asks you to confirm in the browser. Without it, Cove may ask in the middle of the second, and its question
  would end up in the file.

Then:

```sh
export COVE_API_URL="https://<cove-host>"
export COVE_API_KEY_FILE="$HOME/.cove-agent-key"
.venv/bin/python examples/sales_report.py --live
```

If your server's certificate comes from a private authority, also point `SSL_CERT_FILE` at that authority's certificate.
Python does not use the ones in the macOS keychain.

The output is the same. If the server is older or newer than the Cove SDK, you also see a `CoveApiVersionWarning`, which
is harmless.
Making the VM can take a minute or more. The example deletes it at the end, and Cove deletes it after an hour if the
example could not.

The model in this example is scripted, so it always gives the same answers and costs nothing. To use a real one, give
`create_deep_agent` a model as at the top of this page.

## Settings

| Variable | Meaning |
|---|---|
| `COVE_API_URL` | The address of the Cove API, starting with `https://` |
| `COVE_API_KEY` | A Cove API key |
| `COVE_API_KEY_FILE` | Instead: a file holding the key |

You can also pass `url=` and `api_key=`.

| Option of `CoveSandbox.create` | Default | Meaning |
|---|---|---|
| `image`, `cpus`, `memory_mb`, `disk_size_gb` | the server's | The machine to make |
| `team` | none | Charge the VM to a team's quota |
| `max_lifetime_secs` | 14400 (4 hours) | Cove deletes the VM this long after making it. At least 3600 |
| `name_prefix` | `deep-agent` | What the VM's name starts with |
| `ready_timeout_s` | 300 | How long to wait for a VM to be ready |
| `workspace` | `/workspace` | The folder commands start in; made if it is missing |
| `env` | none | Variables set for every command. The agent can read them |
| `command_timeout_s` | 1800 (30 minutes) | Stops a command after this long, unless the agent asks for another limit |
| `max_file_bytes` | 104857600 (100 MiB) | The largest file read into your program's memory; a larger one is that file's error |

The image needs `python3` and the usual small Unix commands: Deep Agents' own file tools use them. The ones that Alpine
has (BusyBox) are enough. Commands run with `bash`, or with `sh` if the image has no `bash`.

## Who makes and deletes the VM

- **`CoveSandbox.create()` makes one VM,** and the end of the `with` block, or `close()`, deletes it, also when the agent
  fails or you press Ctrl-C. Without async, Ctrl-C takes effect only when the command that is running ends or reaches its
  limit, which is 30 minutes unless you change `command_timeout_s`. Until then the VM stays.
- **If your program is killed,** nothing is left to delete the VM. Cove does it when `max_lifetime_secs` is up.
- **An idle VM is paused by Cove,** after 30 minutes by default. The next command or file call wakes it, and goes on
  where it was. A VM that you stop yourself stays stopped.
- **If a delete fails,** a warning in the log names the VM, and your agent's result still reaches you.
- **Your own VM,** given as `CoveSandbox("my-vm")`, is never stopped or deleted. It must not be stopped. The agent is root
  in it and can change anything there. `workspace`, `env`, `command_timeout_s` and `max_file_bytes` work here too.

## What to expect

- **An error from Cove while a command, listing or search runs is raised,** and ends the agent's run. Deep Agents would
  read an error in a command's output as an empty folder, or as a search that found nothing.
- **When one file cannot be read or written,** the agent gets the reason as that file's error, and the run goes on. Only
  a missing VM or a refused key is raised there too.
- **If contact with a command is lost,** the error has the output so far and says that the command may have run. The
  adapter never sends it twice.
- **A command that a signal ends** has exit code -1. Cove does not say which signal.
- **Cancelling an async run stops the command** in the VM, and what it started, except what moved to a session of its own
  (`setsid`, or a daemon). A thread cannot be cancelled, so without async a command runs to its end or its limit.
- **Paths are the VM's own,** so the agent should write to `/workspace/report.txt`, not `/report.txt`. Say so in your task or
  system prompt if the agent does not.

## What it cannot do

- **Typing into a running command,** and terminal programs. Cove has no such call.
- **A listing or search with more than 10 million characters of results.** It is an error, not a part of the results.
- **Output that is not text.** Bytes that are not UTF-8 are replaced in command output. Files are exact.
- **Files over 100 MiB,** the server's default limit, and a few system paths such as `/proc`, which Cove's file calls refuse.
  If your server allows larger files, raise `max_file_bytes` too.

## With the terminal agent

[Deep Agents Code](https://docs.langchain.com/oss/python/deepagents/code/overview), LangChain's terminal agent, finds this
package when both are installed in one environment. It needs Python 3.14 and other versions of some packages than the ones
above, so give it an environment of its own:

```sh
python3.14 -m venv .venv-code
.venv-code/bin/pip install --require-hashes --only-binary :all: -r requirements-dcode.lock
.venv-code/bin/pip install --no-deps --no-build-isolation .
.venv-code/bin/dcode --sandbox cove
```

It reads the same `COVE_` variables: export them, because it does not pass on those in a `.env` file. The VM is deleted a
few seconds after you leave, also when you close the terminal or the program is killed: a small helper process waits for
that. The helper starts once the VM is ready. If the program is killed before that, or the whole computer stops, Cove
deletes the VM when it expires. To use a VM of yours, add `--sandbox-id my-vm`; it is left alone.

Deep Agents Code also makes an empty hidden folder for its locks beside this one. Its name starts with a dot and this
folder's name, and ends in `..venv-code…`. You can delete it when the program is not running.

Everything but the sandbox still runs on your computer, and the agent's own model settings apply. To choose the machine,
put the options of `CoveSandbox.create` in `~/.deepagents/config.toml`. All of them work except `workspace`, `url`
and `api_key`:

```toml
[sandboxes.providers.cove]
class_path = "langchain_cove.provider:CoveProvider"

[sandboxes.providers.cove.params]
cpus = 4
memory_mb = 8192
```

## Development

```sh
.venv/bin/ruff format --check . && .venv/bin/ruff check . && .venv/bin/mypy
.venv/bin/pytest
.venv-code/bin/pytest tests/test_provider.py
```

From the top of the Cove repository, `scripts/test-integration-langchain.sh` does the first two from a clean install,
and the third too when it finds Python 3.14.

The tests use the stand-in server in `examples/stand_in.py`: real commands and files in a temporary folder, no Cove key, and
no network beyond your own machine. They show how the adapter behaves against the API as documented, not that a given server
behaves that way; for that, run `tests/live_check.py`, with the same settings as the example.
