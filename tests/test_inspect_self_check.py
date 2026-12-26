"""Run Inspect AI's portable ``self_check`` conformance suite against RuncrateSandboxEnvironment."""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from inspect_ai.util import SandboxEnvironment, SandboxTimeoutError
from inspect_ai.util._sandbox.self_check import *  # noqa: F403

from inspect_runcrate.config import RuncrateSandboxConfig
from inspect_runcrate.remote import (
    REMOTE_RUNNER_SCRIPT,
    RawTransportResult,
    RemoteSSHTransport,
)
from inspect_runcrate.sandbox import RuncrateSandboxEnvironment

# Checks that invoke `adduser` / `chown` / `userdel` require running as root inside a VM.
_ROOT_ONLY_CHECKS = frozenset(
    {
        "test_exec_as_user",
        "test_read_file_as_user",
        "test_write_file_as_user",
    }
)


async def _local_framed_runner(
    framed_stdin: bytes,
    transport_timeout_sec: float | None,
) -> RawTransportResult:
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        REMOTE_RUNNER_SCRIPT,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(
            proc.communicate(framed_stdin),
            timeout=transport_timeout_sec,
        )
    except TimeoutError as exc:
        proc.kill()
        await proc.wait()
        raise SandboxTimeoutError(
            f"Transport timed out after {transport_timeout_sec}s",
            reason="no_response",
        ) from exc
    return RawTransportResult(
        returncode=proc.returncode if proc.returncode is not None else 1,
        stdout=out,
        stderr=err,
    )


@pytest.fixture
async def sandbox_env(
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> AsyncIterator[SandboxEnvironment]:
    if os.geteuid() != 0 and request.node.originalname in _ROOT_ONLY_CHECKS:
        pytest.skip("User-creation conformance check requires root privileges")
    if sys.platform == "darwin" and request.node.originalname == "test_exec_large_command":
        pytest.skip(
            "macOS KERN_ARGMAX is 1 MiB (argv + env); 1 MiB argv passes on Linux Runcrate VMs"
        )

    work_dir = tmp_path / "self_check_workspace"
    work_dir.mkdir()
    cfg = RuncrateSandboxConfig(working_dir=str(work_dir))
    transport = RemoteSSHTransport(
        host="203.0.113.20",
        port=22,
        user="root",
        working_dir=str(work_dir),
        use_control_master=False,
        framed_runner=_local_framed_runner,
    )
    env = RuncrateSandboxEnvironment(
        instance_id="inst-self-check",
        transport=transport,
        config=cfg,
    )
    try:
        yield env
    finally:
        await transport.close()
