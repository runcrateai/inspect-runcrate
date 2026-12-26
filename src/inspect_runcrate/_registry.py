"""Entry-point registration for the ``runcrate`` Inspect AI sandbox provider."""

from __future__ import annotations

from inspect_ai.util import SandboxEnvironment, sandboxenv


@sandboxenv(name="runcrate")
def runcrate() -> type[SandboxEnvironment]:
    """Lazily load and register :class:`RuncrateSandboxEnvironment`."""
    from inspect_runcrate.sandbox import RuncrateSandboxEnvironment

    return RuncrateSandboxEnvironment
