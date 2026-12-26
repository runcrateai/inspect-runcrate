"""Dual-backend (asyncio + trio) tests for anyio compatibility and clean subprocess teardown."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import anyio
import pytest

from inspect_runcrate.client import RuncrateClient
from inspect_runcrate.config import RuncrateSandboxConfig
from inspect_runcrate.remote import RawTransportResult, _run_local_process
from inspect_runcrate.sandbox import RuncrateSandboxEnvironment
from tests.fake_runcrate_server import FakeRuncrateServer


@pytest.mark.parametrize("backend", ["asyncio", "trio"])
def test_anyio_dual_backend_process_client_and_cancel_rollback(
    backend: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        # 1. _run_local_process completes cleanly with stdin/stdout/stderr and closes streams.
        res = await _run_local_process(
            [sys.executable, "-c", "import sys; data = sys.stdin.read(); sys.stdout.write(data)"],
            stdin_bytes=b"hello anyio",
            timeout_sec=10.0,
        )
        assert res.returncode == 0
        assert res.stdout == b"hello anyio"

        # 2. RuncrateClient works cleanly on both asyncio and trio backends.
        server = FakeRuncrateServer()
        async with RuncrateClient(
            api_key=server.api_key,
            api_url="https://www.runcrate.ai/api/v1",
            transport=server.transport(),
        ) as client:
            offers = await client.list_instance_types(gpu_type="H100", gpu_count=1)
            assert len(offers) >= 1

        # 3. Cancelled sample_init tears down VM and SSH key cleanly under both backends.
        async def slow_runner(_framed: bytes, _timeout: float | None) -> RawTransportResult:
            await anyio.sleep(10.0)
            return RawTransportResult(returncode=0, stdout=b"", stderr=b"")

        def client_factory(cfg: RuncrateSandboxConfig) -> RuncrateClient:
            return RuncrateClient(
                api_key=server.api_key,
                api_url=cfg.api_url or "https://www.runcrate.ai/api/v1",
                allow_insecure_http=bool(cfg.allow_insecure_http),
                transport=server.transport(),
            )

        monkeypatch.setattr(
            RuncrateSandboxEnvironment, "_client_factory", staticmethod(client_factory)
        )
        monkeypatch.setattr(
            RuncrateSandboxEnvironment,
            "_framed_runner_factory",
            staticmethod(lambda _inst_id, _cfg: slow_runner),
        )

        cfg = RuncrateSandboxConfig(
            gpu_type="H100",
            gpu_count=1,
            working_dir=str(tmp_path / f"work_{backend}"),
            status_poll_interval_sec=0.1,
            wait_for_runcrate_ready=False,
        )

        cancelled = False
        async with anyio.create_task_group() as tg:

            async def launch_then_cancel() -> None:
                nonlocal cancelled
                try:
                    await RuncrateSandboxEnvironment.sample_init(f"task_{backend}", cfg, {})
                except anyio.get_cancelled_exc_class():
                    cancelled = True
                    raise

            tg.start_soon(launch_then_cancel)
            for _ in range(100):
                if server.instances:
                    break
                await anyio.sleep(0.02)
            assert len(server.instances) == 1
            await anyio.sleep(0.1)
            tg.cancel_scope.cancel()

        assert cancelled
        inst: dict[str, Any] = next(iter(server.instances.values()))
        assert inst["status"] == "terminated"
        assert len(server.ssh_keys) == 0

    anyio.run(scenario, backend=backend)
