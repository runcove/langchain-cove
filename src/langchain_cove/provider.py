"""``dcode --sandbox cove``: Cove VMs for LangChain's terminal agent, Deep Agents Code.

That program finds this class by itself once the package is installed next to it, and imports it.
Nothing else here needs Deep Agents Code.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from cove_sdk import NotFoundError
from deepagents_code.integrations.sandbox_provider import (
    SandboxInstallHint,
    SandboxNotFoundError,
    SandboxProvider,
    SandboxProviderMetadata,
)

from ._cleanup import delete_when_this_process_ends
from ._sandbox import FILE_LIMIT, CoveSandbox
from ._vm import Connection, when_free

_REFUSED = {
    "workspace": "it is always /workspace",
    "url": "set COVE_API_URL",
    "api_key": "set COVE_API_KEY or COVE_API_KEY_FILE",
}
"""The agent is told the workspace before there is a VM, and the VM is joined and deleted without
these options: with another address, a key would go to a server that did not issue it."""


def _check(options: Mapping[str, Any]) -> None:
    for name, instead in _REFUSED.items():
        if name in options:
            raise TypeError(f"{name} cannot be set here: {instead}")


class CoveProvider(SandboxProvider):
    """Makes and deletes the VM of a terminal session."""

    @property
    def metadata(self) -> SandboxProviderMetadata:
        return SandboxProviderMetadata(
            name="cove",
            working_dir="/workspace",  # what the agent is told, so it is not an option below
            install=SandboxInstallHint(kind="package", name="langchain-cove"),
            backend_module="langchain_cove",
        )

    def get_or_create(
        self,
        *,
        sandbox_id: str | None = None,
        env: Mapping[str, str] | None = None,
        command_timeout_s: int = 30 * 60,
        max_file_bytes: int = FILE_LIMIT,
        **new_vm: Any,
    ) -> CoveSandbox:
        """Make a VM, or use the VM named ``sandbox_id``.

        The other options are those of ``CoveSandbox.create``. The terminal agent makes the VM in
        one process and joins it from another with the same options, so they are not refused when
        there is a ``sandbox_id``.
        """
        _check(new_vm)
        here: dict[str, Any] = {
            "env": env,
            "command_timeout_s": command_timeout_s,
            "max_file_bytes": max_file_bytes,
        }
        if sandbox_id is None:
            made = CoveSandbox.create(**here, **new_vm)
            delete_when_this_process_ends(Connection.find(), made.id)
            return made
        try:
            return CoveSandbox(sandbox_id, **here)
        except NotFoundError as exc:
            raise SandboxNotFoundError(sandbox_id) from exc

    async def aget_or_create(self, *, sandbox_id: str | None = None, **options: Any) -> CoveSandbox:
        _check(options)
        if sandbox_id is None:
            made = await CoveSandbox.acreate(**options)
            delete_when_this_process_ends(Connection.find(), made.id)
            return made
        sandbox = await super().aget_or_create(sandbox_id=sandbox_id, **options)
        assert isinstance(sandbox, CoveSandbox)
        return sandbox

    def delete(self, *, sandbox_id: str, **_: Any) -> None:
        """Delete a VM. A failure is raised: the terminal agent shows it."""
        with Connection.find().client() as cove:
            try:
                when_free(lambda: cove.vms.delete(sandbox_id, timeout=120.0), unavailable=True)
            except NotFoundError as exc:
                raise SandboxNotFoundError(sandbox_id) from exc
