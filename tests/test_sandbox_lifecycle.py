"""Lifecycle tests for RuncrateSandboxEnvironment (ephemeral, attach, rollback, cleanup)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import pytest
from inspect_ai.util import SandboxUnavailableError
from inspect_ai.util._sandbox.lifecycle import sandbox_lifecycle_scope

from inspect_runcrate import RuncrateSandboxConfig, RuncrateSandboxEnvironment
from inspect_runcrate.client import RuncrateClient, generate_ephemeral_ed25519_keypair
from inspect_runcrate.remote import REMOTE_RUNNER_SCRIPT, RawTransportResult
from tests.fake_runcrate_server import FakeRuncrateServer


async def _local_runner(framed: bytes, timeout: float | None) -> RawTransportResult:
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        REMOTE_RUNNER_SCRIPT,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await asyncio.wait_for(proc.communicate(framed), timeout=timeout)
    return RawTransportResult(
        returncode=proc.returncode if proc.returncode is not None else 1,
        stdout=out,
        stderr=err,
    )


def _wire_fakes(
    monkeypatch: pytest.MonkeyPatch,
    server: FakeRuncrateServer,
    runner: Any = _local_runner,
) -> None:
    def client_factory(cfg: RuncrateSandboxConfig) -> RuncrateClient:
        return RuncrateClient(
            api_key=server.api_key,
            api_url=cfg.api_url or "https://www.runcrate.ai/api/v1",
            allow_insecure_http=bool(cfg.allow_insecure_http),
            transport=server.transport(),
        )

    monkeypatch.setattr(RuncrateSandboxEnvironment, "_client_factory", staticmethod(client_factory))
    monkeypatch.setattr(
        RuncrateSandboxEnvironment,
        "_framed_runner_factory",
        staticmethod(lambda _inst_id, _cfg: runner),
    )


async def test_ephemeral_sample_lifecycle_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = FakeRuncrateServer(status_polls_before_running=2)
    _wire_fakes(monkeypatch, server)
    work_dir = tmp_path / "sample_work"

    cfg = RuncrateSandboxConfig(
        gpu_type="H100",
        gpu_count=1,
        max_hourly_rate=2.50,
        max_runtime_minutes=60,
        env_vars={"MY_FLAG": "1"},
        working_dir=str(work_dir),
        status_poll_interval_sec=0.1,
        wait_for_runcrate_ready=False,
    )

    with sandbox_lifecycle_scope():
        await RuncrateSandboxEnvironment.task_init("demo_task", cfg)
        envs = await RuncrateSandboxEnvironment.sample_init("demo_task", cfg, {})
        env = envs["default"]
        assert isinstance(env, RuncrateSandboxEnvironment)

        # Cheapest eligible H100 VM was selected and ephemeral SSH key uploaded.
        assert len(server.instances) == 1
        inst = next(iter(server.instances.values()))
        assert inst["_launch_body"]["instance_type_id"] == "h100-dc-us-east-1x-cheap"
        assert inst["_launch_body"]["gpu_count"] == 1
        assert inst["_launch_body"]["env_vars"] == [{"key": "MY_FLAG", "value": "1"}]
        assert len(server.ssh_keys) == 1

        # Connection info returns valid SSH command.
        conn = await env.connection()
        assert conn.type == "runcrate"
        assert "203.0.113." in conn.command

        # Exec and file I/O work inside working_dir.
        await env.write_file("hello.txt", "from runcrate")
        res = await env.exec(["cat", "hello.txt"])
        assert res.success and res.stdout == "from runcrate"

        # Cleanup terminates VM, deletes ephemeral SSH key, and blocks further calls.
        await RuncrateSandboxEnvironment.sample_cleanup("demo_task", cfg, envs, interrupted=False)
        assert inst["status"] == "terminated"
        assert len(server.ssh_keys) == 0

        with pytest.raises(SandboxUnavailableError):
            await env.exec(["echo", "after cleanup"])
        with pytest.raises(ConnectionError):
            await env.connection()

        await RuncrateSandboxEnvironment.task_cleanup("demo_task", cfg, cleanup=True)


async def test_cpu_launch_omits_gpu_count_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = FakeRuncrateServer()
    _wire_fakes(monkeypatch, server)
    cfg = RuncrateSandboxConfig(
        gpu_type="CPU",
        working_dir=str(tmp_path / "cpu_work"),
        status_poll_interval_sec=0.1,
        wait_for_runcrate_ready=False,
    )
    with sandbox_lifecycle_scope():
        envs = await RuncrateSandboxEnvironment.sample_init("cpu_task", cfg, {})
        inst = next(iter(server.instances.values()))
        assert inst["_launch_body"]["instance_type_id"] == "cpu-dc-us-east-4c"
        assert "gpu_count" not in inst["_launch_body"]
        await RuncrateSandboxEnvironment.sample_cleanup("cpu_task", cfg, envs, interrupted=False)
        assert inst["status"] == "terminated"


async def test_partial_start_failure_rolls_back_instance_and_ephemeral_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = FakeRuncrateServer(fail_next_status_with_error=True)
    _wire_fakes(monkeypatch, server)
    cfg = RuncrateSandboxConfig(
        gpu_type="H100",
        gpu_count=1,
        working_dir=str(tmp_path / "fail_work"),
        status_poll_interval_sec=0.1,
        wait_for_runcrate_ready=False,
    )
    with sandbox_lifecycle_scope():
        with pytest.raises(RuntimeError, match="terminal state 'error'"):
            await RuncrateSandboxEnvironment.sample_init("broken_task", cfg, {})
        inst = next(iter(server.instances.values()))
        assert inst["status"] == "terminated"
        assert len(server.ssh_keys) == 0


async def test_attach_mode_reuses_vm_and_never_terminates_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = FakeRuncrateServer()
    server.instances["inst-existing"] = {
        "id": "inst-existing",
        "name": "my-persistent-gpu",
        "status": "running",
        "gpu_type": "H100",
        "gpu_count": 1,
        "ip": "203.0.113.55",
        "ssh_host": "proxy.runcrate.test",
        "ssh_port": 22022,
    }
    _wire_fakes(monkeypatch, server)
    key_file = tmp_path / "user_key"
    generate_ephemeral_ed25519_keypair(key_file)

    cfg = RuncrateSandboxConfig(
        launch_mode="attach",
        instance_id="inst-existing",
        ssh_private_key_path=str(key_file),
        working_dir=str(tmp_path / "attach_work"),
        wait_for_runcrate_ready=False,
    )
    with sandbox_lifecycle_scope():
        envs = await RuncrateSandboxEnvironment.sample_init("attach_task", cfg, {})
        env = envs["default"]
        assert isinstance(env, RuncrateSandboxEnvironment)
        conn = await env.connection()
        assert "-p 22022 root@proxy.runcrate.test" in conn.command

        await RuncrateSandboxEnvironment.sample_cleanup("attach_task", cfg, envs, interrupted=False)
        assert server.instances["inst-existing"]["status"] == "running"


async def test_task_cleanup_and_cli_cleanup_only_touch_inspect_instances(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = FakeRuncrateServer(return_202_on_delete=False)
    server.instances["inst-other"] = {
        "id": "inst-other",
        "name": "production-inference-1",
        "status": "running",
        "ip": "203.0.113.99",
    }
    _wire_fakes(monkeypatch, server)
    cfg = RuncrateSandboxConfig(
        gpu_type="CPU",
        working_dir=str(tmp_path / "cli_work"),
        status_poll_interval_sec=0.1,
        wait_for_runcrate_ready=False,
    )

    with sandbox_lifecycle_scope():
        envs = await RuncrateSandboxEnvironment.sample_init("leaked_task", cfg, {})
        env = envs["default"]
        assert isinstance(env, RuncrateSandboxEnvironment)
        created_id = env.instance_id

        # --no-sandbox-cleanup prints connection + cleanup instructions and leaves VM alive.
        await RuncrateSandboxEnvironment.task_cleanup("leaked_task", cfg, cleanup=False)
        captured = capsys.readouterr().out
        assert created_id in captured
        assert f"inspect sandbox cleanup runcrate {created_id}" in captured
        assert server.instances[created_id]["status"] == "running"

        # Invalid RUNCRATE_SANDBOX_* env vars must not break cli_cleanup.
        monkeypatch.setenv("RUNCRATE_SANDBOX_GPU_COUNT", "not-an-int")
        # cli_cleanup(None) terminates inspect-* VMs + orphaned keys, leaving unrelated VMs alive.
        await RuncrateSandboxEnvironment.cli_cleanup(None)
        assert server.instances[created_id]["status"] == "terminated"
        assert server.instances["inst-other"]["status"] == "running"
        assert len(server.ssh_keys) == 0

        # Clean up local ephemeral dir cleanly.
        await RuncrateSandboxEnvironment.sample_cleanup("leaked_task", cfg, envs, interrupted=False)


async def test_region_prefix_and_eea_only_launch_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = FakeRuncrateServer()
    _wire_fakes(monkeypatch, server)

    cfg_prefix = RuncrateSandboxConfig(
        gpu_type="H100",
        gpu_count=1,
        region="us-east",
        max_hourly_rate=2.10,
        working_dir=str(tmp_path / "prefix_work"),
        status_poll_interval_sec=0.1,
        wait_for_runcrate_ready=False,
    )
    with sandbox_lifecycle_scope():
        envs = await RuncrateSandboxEnvironment.sample_init("prefix_task", cfg_prefix, {})
        inst = next(iter(server.instances.values()))
        assert inst["_launch_body"]["instance_type_id"] == "h100-dc-us-east-1x-cheap"
        await RuncrateSandboxEnvironment.sample_cleanup(
            "prefix_task", cfg_prefix, envs, interrupted=False
        )

    cfg_eea = RuncrateSandboxConfig(
        gpu_type="H100",
        gpu_count=1,
        eea_only=True,
        working_dir=str(tmp_path / "eea_work"),
        status_poll_interval_sec=0.1,
        wait_for_runcrate_ready=False,
    )
    with sandbox_lifecycle_scope():
        envs = await RuncrateSandboxEnvironment.sample_init("eea_task", cfg_eea, {})
        env = envs["default"]
        assert isinstance(env, RuncrateSandboxEnvironment)
        inst = server.instances[env.instance_id]
        assert inst["_launch_body"]["instance_type_id"] == "h100-dc-de-fra-1x"
        await RuncrateSandboxEnvironment.sample_cleanup(
            "eea_task", cfg_eea, envs, interrupted=False
        )


async def test_cancelled_sample_init_destroys_vm_and_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = FakeRuncrateServer(status_polls_before_running=1)

    async def slow_runner(_framed: bytes, _timeout: float | None) -> RawTransportResult:
        await asyncio.sleep(10)
        return RawTransportResult(returncode=0, stdout=b"", stderr=b"")

    _wire_fakes(monkeypatch, server, runner=slow_runner)
    cfg = RuncrateSandboxConfig(
        gpu_type="H100",
        gpu_count=1,
        working_dir=str(tmp_path / "cancel_work"),
        status_poll_interval_sec=0.1,
        wait_for_runcrate_ready=False,
    )
    with sandbox_lifecycle_scope():
        task = asyncio.create_task(RuncrateSandboxEnvironment.sample_init("cancel_task", cfg, {}))
        # Wait until instance is created and SSH setup probe starts, then cancel.
        for _ in range(50):
            if server.instances:
                break
            await asyncio.sleep(0.05)
        assert len(server.instances) == 1
        await asyncio.sleep(0.15)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        inst = next(iter(server.instances.values()))
        assert inst["status"] == "terminated"
        assert len(server.ssh_keys) == 0


async def test_delete_202_paid_window_handled_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = FakeRuncrateServer(return_202_on_delete=True)
    _wire_fakes(monkeypatch, server)
    cfg = RuncrateSandboxConfig(
        gpu_type="H100",
        gpu_count=1,
        allow_minimum_billed=True,
        working_dir=str(tmp_path / "paid_window_work"),
        status_poll_interval_sec=0.1,
        wait_for_runcrate_ready=False,
    )
    with sandbox_lifecycle_scope():
        envs = await RuncrateSandboxEnvironment.sample_init("pw_task", cfg, {})
        await RuncrateSandboxEnvironment.sample_cleanup("pw_task", cfg, envs, interrupted=False)
        del_calls = [
            r
            for r in server.requests_log
            if r[0] == "DELETE" and r[1].startswith("/api/v1/instances/")
        ]
        assert len(del_calls) == 1


async def test_cli_cleanup_continues_after_single_delete_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = FakeRuncrateServer()
    server.instances["inst-fail"] = {
        "id": "inst-fail",
        "name": "inspect-a-1111",
        "status": "running",
        "ip": "203.0.113.101",
    }
    server.instances["inst-ok"] = {
        "id": "inst-ok",
        "name": "inspect-b-2222",
        "status": "running",
        "ip": "203.0.113.102",
    }
    server.ssh_keys["key-1"] = {
        "id": "key-1",
        "name": "inspect-a-1111",
        "public_key": "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIA==",
        "fingerprint": "SHA256:dummy",
        "type": "ED25519",
    }

    orig_delete = server._handle_delete_instance

    def flaky_delete(inst_id: str) -> Any:
        if inst_id == "inst-fail":
            return server._error(409, "conflict", "Busy")
        return orig_delete(inst_id)

    monkeypatch.setattr(server, "_handle_delete_instance", flaky_delete)
    _wire_fakes(monkeypatch, server)

    await RuncrateSandboxEnvironment.cli_cleanup(None)
    out = capsys.readouterr().out
    assert "Failed to terminate Runcrate sandbox inspect-a-1111 (inst-fail)" in out
    assert server.instances["inst-fail"]["status"] == "running"
    assert server.instances["inst-ok"]["status"] == "terminated"
    # Orphaned key cleanup is skipped while any inspect-* VM remains active.
    assert "key-1" in server.ssh_keys
