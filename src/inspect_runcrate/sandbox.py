"""Inspect AI ``SandboxEnvironment`` backed by Runcrate GPU and CPU VMs."""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, overload
from uuid import uuid4

import anyio
from inspect_ai.util import (
    ExecResult,
    SandboxConnection,
    SandboxEnvironment,
    SandboxEnvironmentConfigType,
    SandboxUnavailableError,
)
from pydantic import BaseModel

from inspect_runcrate.client import (
    RuncrateAPIError,
    RuncrateClient,
    cap_expected_hourly_rate,
    generate_ephemeral_ed25519_keypair,
    load_public_key_for_private_key,
    resolve_api_key,
    select_cheapest_offer,
)
from inspect_runcrate.config import (
    RuncrateSandboxConfig,
    load_sandbox_config,
)
from inspect_runcrate.remote import (
    RUNCRATE_READY_CHECK_CMD,
    FramedRunner,
    RemoteSSHTransport,
)

_lifecycle_state_getter: Callable[[], Any] | None
try:
    from inspect_ai.util._sandbox.lifecycle import (
        sandbox_lifecycle_state as _inspect_lifecycle_state,
    )

    _lifecycle_state_getter = _inspect_lifecycle_state
except ImportError:
    _lifecycle_state_getter = None

logger = logging.getLogger(__name__)

INSTANCE_NAME_PREFIX = "inspect-"
_TERMINAL_FAILURE_STATUSES: frozenset[str] = frozenset({"error", "terminated"})
_RUNNING_STATUSES: frozenset[str] = frozenset({"running"})


def _short_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:10]


def make_instance_name(task_name: str, nonce: str) -> str:
    """Build a Runcrate instance name prefixed with ``inspect-`` (<= 120 chars)."""
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", task_name).strip("-_") or "task"
    raw = f"{INSTANCE_NAME_PREFIX}{slug}-{nonce}"
    if len(raw) <= 120:
        return raw
    return f"{raw[:109].rstrip('-_')}-{_short_hash(raw)}"


def make_ssh_key_name(task_name: str, nonce: str) -> str:
    """Build a workspace SSH key name for an ephemeral Inspect sample key (<= 80 chars)."""
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", task_name).strip("-_") or "task"
    raw = f"{INSTANCE_NAME_PREFIX}{slug}-{nonce}"
    if len(raw) <= 80:
        return raw
    return f"{raw[:69].rstrip('-_')}-{_short_hash(raw)}"


def _extract_ssh_coordinates(
    instance: dict[str, Any],
    *,
    default_user: str,
) -> tuple[str, int, str]:
    """Extract ``(host, port, user)`` from a Runcrate instance payload."""
    ssh_host = instance.get("ssh_host") or instance.get("ip")
    if not isinstance(ssh_host, str) or not ssh_host.strip():
        raise RuntimeError(
            f"Runcrate instance {instance.get('id')!r} is running but has no SSH host or IP."
        )
    raw_port = instance.get("ssh_port")
    port = 22
    if isinstance(raw_port, int) and not isinstance(raw_port, bool) and 1 <= raw_port <= 65535:
        port = raw_port
    raw_user = instance.get("ssh_user")
    user = raw_user.strip() if isinstance(raw_user, str) and raw_user.strip() else default_user
    return ssh_host.strip(), port, user


@dataclass
class _TrackedInstance:
    instance_id: str
    created_ssh_key_id: str | None
    ephemeral_dir: Path | None
    api_url: str | None
    api_key_file: str
    allow_insecure_http: bool
    launch_timeout_sec: float
    launch_mode: Literal["ephemeral", "attach"]
    env: RuncrateSandboxEnvironment | None = None


@dataclass
class _RuncrateLifecycleRegistry:
    """Tracks live Runcrate sandboxes inside one Inspect lifecycle scope."""

    tracked: dict[str, _TrackedInstance] = field(default_factory=dict)


# Fallback registry when sample_init is invoked outside a SandboxLifecycleState scope.
_GLOBAL_REGISTRY = _RuncrateLifecycleRegistry()


def _current_registry() -> _RuncrateLifecycleRegistry:
    if _lifecycle_state_getter is not None:
        state = _lifecycle_state_getter()
        if state is not None:
            reg: _RuncrateLifecycleRegistry = state.get(_RuncrateLifecycleRegistry)
            return reg
    return _GLOBAL_REGISTRY


class RuncrateSandboxEnvironment(SandboxEnvironment):
    """Inspect AI ``SandboxEnvironment`` backed by a Runcrate GPU or CPU virtual machine."""

    # Optional test seam for injecting a custom httpx transport or framed runner.
    _client_factory: Any = None
    _framed_runner_factory: Any = None

    def __init__(
        self,
        *,
        instance_id: str,
        transport: RemoteSSHTransport,
        config: RuncrateSandboxConfig,
        created_ssh_key_id: str | None = None,
        ephemeral_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self._instance_id = instance_id
        self._transport = transport
        self._config = config
        self._created_ssh_key_id = created_ssh_key_id
        self._ephemeral_dir = ephemeral_dir
        self._cleaned_up = False

    @property
    def instance_id(self) -> str:
        """Runcrate instance ID backing this sandbox."""
        return self._instance_id

    @property
    def working_dir(self) -> str:
        """Default working directory inside the VM."""
        return self._config.working_dir

    @classmethod
    def config_files(cls) -> list[str]:
        return ["runcrate.yaml", "runcrate.yml", "runcrate.json"]

    @classmethod
    def config_deserialize(cls, config: dict[str, Any]) -> BaseModel:
        return RuncrateSandboxConfig.model_validate(config)

    @classmethod
    def default_concurrency(cls) -> int | None:
        return 4

    def default_polling_interval(self) -> float:
        return 1.0

    @classmethod
    def _build_client(cls, cfg: RuncrateSandboxConfig) -> RuncrateClient:
        if cls._client_factory is not None:
            client: RuncrateClient = cls._client_factory(cfg)
            return client
        api_key = resolve_api_key(cfg.api_key_file)
        return RuncrateClient(
            api_key=api_key,
            api_url=cfg.api_url,
            allow_insecure_http=bool(cfg.allow_insecure_http),
            http_timeout_sec=cfg.http_timeout_sec,
            launch_timeout_sec=cfg.launch_timeout_sec,
            status_timeout_sec=cfg.status_timeout_sec,
        )

    @classmethod
    async def task_init(cls, task_name: str, config: SandboxEnvironmentConfigType | None) -> None:
        del task_name
        cfg = load_sandbox_config(config)
        # Validate credentials eagerly so missing API keys fail before launching samples.
        if cls._client_factory is None:
            resolve_api_key(cfg.api_key_file)
        if cfg.storage_id and cfg.launch_mode == "ephemeral":
            logger.warning(
                "storage_id=%s is configured on an ephemeral Runcrate sandbox. "
                "Runcrate allows one live instance per storage volume at a time; "
                "run Inspect with --max-sandboxes 1.",
                cfg.storage_id,
            )

    @classmethod
    async def sample_init(
        cls,
        task_name: str,
        config: SandboxEnvironmentConfigType | None,
        metadata: dict[str, str],
    ) -> dict[str, SandboxEnvironment]:
        del metadata
        cfg = load_sandbox_config(config)
        registry = _current_registry()
        client = cls._build_client(cfg)

        instance_id: str | None = None
        launch_name: str | None = None
        created_ssh_key_id: str | None = None
        ephemeral_dir: Path | None = None
        transport: RemoteSSHTransport | None = None

        try:
            async with client:
                if cfg.launch_mode == "attach":
                    assert cfg.instance_id is not None
                    assert cfg.ssh_private_key_path is not None
                    instance_id = cfg.instance_id.strip()
                    private_key_path = Path(cfg.ssh_private_key_path).expanduser()
                    if not private_key_path.is_file():
                        raise FileNotFoundError(
                            f"SSH private key not found for attach mode: {private_key_path}"
                        )
                    instance = await client.get_instance(instance_id)
                    status = str(instance.get("status") or "").lower()
                    if status not in _RUNNING_STATUSES:
                        raise RuntimeError(
                            f"Runcrate instance {instance_id} is in state {status!r}; "
                            "expected 'running' for launch_mode='attach'."
                        )
                    ssh_host, ssh_port, ssh_user = _extract_ssh_coordinates(
                        instance, default_user=cfg.ssh_user
                    )
                else:
                    nonce = uuid4().hex[:8]
                    (
                        ssh_key_id,
                        created_ssh_key_id,
                        private_key_path,
                        ephemeral_dir,
                    ) = await cls._prepare_ssh_key(client, cfg, task_name=task_name, nonce=nonce)
                    launch_payload = await cls._build_launch_payload(
                        client,
                        cfg,
                        task_name=task_name,
                        nonce=nonce,
                        ssh_key_id=ssh_key_id,
                    )
                    launch_name = str(launch_payload["name"])
                    created = await client.create_instance(launch_payload)
                    instance_id = str(created["id"])

                    # Track immediately so cancellation/crash triggers cleanup.
                    registry.tracked[instance_id] = _TrackedInstance(
                        instance_id=instance_id,
                        created_ssh_key_id=created_ssh_key_id,
                        ephemeral_dir=ephemeral_dir,
                        api_url=cfg.api_url,
                        api_key_file=cfg.api_key_file,
                        allow_insecure_http=bool(cfg.allow_insecure_http),
                        launch_timeout_sec=cfg.launch_timeout_sec,
                        launch_mode="ephemeral",
                    )

                    instance = await cls._wait_for_instance_running(
                        client,
                        instance_id,
                        ready_timeout_sec=cfg.ready_timeout_sec,
                        poll_interval_sec=cfg.status_poll_interval_sec,
                    )
                    ssh_host, ssh_port, ssh_user = _extract_ssh_coordinates(
                        instance, default_user=cfg.ssh_user
                    )

                framed_runner: FramedRunner | None = (
                    cls._framed_runner_factory(instance_id, cfg)
                    if cls._framed_runner_factory is not None
                    else None
                )
                transport = RemoteSSHTransport(
                    host=ssh_host,
                    port=ssh_port,
                    user=ssh_user,
                    private_key_path=private_key_path,
                    working_dir=cfg.working_dir,
                    framed_runner=framed_runner,
                )

                await cls._wait_for_ssh_and_setup(
                    transport,
                    wait_for_runcrate_ready=bool(cfg.wait_for_runcrate_ready),
                    timeout_sec=cfg.ssh_connect_timeout_sec,
                    poll_interval_sec=min(cfg.status_poll_interval_sec, 3.0),
                )

                # Guarantee the sample working directory exists before tools run.
                mk = await transport.exec(
                    ["/bin/mkdir", "-p", "--", cfg.working_dir],
                    cwd="/",
                    timeout=30,
                )
                if not mk.success:
                    raise RuntimeError(
                        f"Failed to create working directory {cfg.working_dir!r} on "
                        f"Runcrate instance {instance_id}: {mk.stderr or mk.stdout}"
                    )

                env = cls(
                    instance_id=instance_id,
                    transport=transport,
                    config=cfg,
                    created_ssh_key_id=created_ssh_key_id,
                    ephemeral_dir=ephemeral_dir,
                )
                if cfg.launch_mode == "ephemeral":
                    registry.tracked[instance_id].env = env
                return {"default": env}
        except BaseException:
            try:
                if transport is not None:
                    await transport.close()
            finally:
                if cfg.launch_mode == "ephemeral":
                    if instance_id is None and launch_name is not None:
                        instance_id = await cls._shielded_recover_instance_id(
                            cfg=cfg,
                            launch_name=launch_name,
                        )
                    await cls._best_effort_destroy(
                        cfg=cfg,
                        instance_id=instance_id,
                        created_ssh_key_id=created_ssh_key_id,
                        ephemeral_dir=ephemeral_dir,
                    )
                    if instance_id is not None:
                        registry.tracked.pop(instance_id, None)
            raise

    @classmethod
    async def _shielded_recover_instance_id(
        cls,
        *,
        cfg: RuncrateSandboxConfig,
        launch_name: str,
    ) -> str | None:
        """Check whether an interrupted ``POST /instances`` created a VM server-side."""
        try:
            with anyio.move_on_after(20.0, shield=True):
                async with cls._build_client(cfg) as client:
                    recovered = await client._recover_instance_by_name(launch_name)
                    if recovered is not None and isinstance(recovered.get("id"), str):
                        return str(recovered["id"])
        except Exception as exc:
            logger.debug("Interrupted-launch recovery check failed for %s: %s", launch_name, exc)
        return None

    @classmethod
    async def _prepare_ssh_key(
        cls,
        client: RuncrateClient,
        cfg: RuncrateSandboxConfig,
        *,
        task_name: str,
        nonce: str,
    ) -> tuple[str, str | None, Path, Path | None]:
        """Resolve or create the SSH keypair for an ephemeral VM.

        Returns ``(ssh_key_id, created_ssh_key_id_or_None, private_key_path, ephemeral_dir)``.
        """
        if cfg.ssh_key_id is not None:
            assert cfg.ssh_private_key_path is not None
            private_path = Path(cfg.ssh_private_key_path).expanduser()
            if not private_path.is_file():
                raise FileNotFoundError(f"SSH private key not found: {private_path}")
            return cfg.ssh_key_id.strip(), None, private_path, None

        if cfg.ssh_private_key_path is not None:
            private_path = Path(cfg.ssh_private_key_path).expanduser()
            if not private_path.is_file():
                raise FileNotFoundError(f"SSH private key not found: {private_path}")
            pub_path = (
                Path(cfg.ssh_public_key_path).expanduser()
                if cfg.ssh_public_key_path is not None
                else None
            )
            public_key = load_public_key_for_private_key(private_path, pub_path)
            key_id, created = await client.create_ssh_key(
                name=make_ssh_key_name(task_name, nonce),
                public_key=public_key,
            )
            return key_id, (key_id if created else None), private_path, None

        ephemeral_dir = Path(tempfile.mkdtemp(prefix="inspect-runcrate-key-"))
        try:
            private_path = ephemeral_dir / "id_ed25519"
            public_key = generate_ephemeral_ed25519_keypair(private_path)
            key_id, created = await client.create_ssh_key(
                name=make_ssh_key_name(task_name, nonce),
                public_key=public_key,
            )
        except BaseException:
            shutil.rmtree(ephemeral_dir, ignore_errors=True)
            raise
        return key_id, (key_id if created else None), private_path, ephemeral_dir

    @classmethod
    async def _build_launch_payload(
        cls,
        client: RuncrateClient,
        cfg: RuncrateSandboxConfig,
        *,
        task_name: str,
        nonce: str,
        ssh_key_id: str,
    ) -> dict[str, Any]:
        """Resolve an offer and construct a validated ``POST /api/v1/instances`` payload."""
        name = make_instance_name(task_name, nonce)
        payload: dict[str, Any] = {
            "name": name,
            "ssh_key_id": ssh_key_id,
            "template": cfg.template,
            "include_community": bool(cfg.include_community),
            "include_spot": bool(cfg.include_spot),
            "eea_only": bool(cfg.eea_only),
        }

        if cfg.instance_type_id:
            payload["instance_type_id"] = cfg.instance_type_id
            if cfg.region is not None:
                payload["region"] = cfg.region
            if cfg.max_hourly_rate is not None:
                payload["expected_hourly_rate"] = cap_expected_hourly_rate(
                    cfg.max_hourly_rate, cfg.expected_hourly_rate
                )
            elif cfg.expected_hourly_rate is not None:
                payload["expected_hourly_rate"] = cfg.expected_hourly_rate
        else:
            target_gpu = cfg.resolved_gpu_type()
            target_count = cfg.resolved_gpu_count()
            # Never pass gpu_count=0 to /instances/types (Runcrate requires 1, 2, 4, or 8;
            # omit gpu_count for 0-GPU CPU types).
            raw_offers = await client.list_instance_types(
                gpu_type=target_gpu,
                gpu_count=(target_count if target_count and target_count > 0 else None),
                region=cfg.region,
                include_community=bool(cfg.include_community),
                include_spot=bool(cfg.include_spot),
            )
            # Server-side GET /instances/types already applied Runcrate's regionMatches
            # (prefix codes, cities, countries, and former names); pass region=None here
            # so valid server-matched aliases are never discarded client-side.
            offer = select_cheapest_offer(
                raw_offers,
                gpu_type=target_gpu,
                gpu_count=target_count,
                region=None,
                min_cpu_cores=cfg.cpu_cores,
                min_memory_gb=cfg.memory_gb,
                min_storage_gb=cfg.storage_gb,
                max_hourly_rate=cfg.max_hourly_rate,
                include_community=bool(cfg.include_community),
                include_spot=bool(cfg.include_spot),
                allow_port_mapped=bool(cfg.allow_port_mapped),
                allow_minimum_billed=bool(cfg.allow_minimum_billed),
                eea_only=bool(cfg.eea_only),
            )
            if offer is None:
                raise RuntimeError(
                    "No eligible Runcrate on-demand instance matched "
                    f"gpu_type={target_gpu!r}, gpu_count={target_count!r}, "
                    f"region={cfg.region!r}, eea_only={cfg.eea_only!r}, "
                    f"max_hourly_rate={cfg.max_hourly_rate!r}."
                )
            payload["instance_type_id"] = offer.id
            payload["gpu_type"] = offer.gpu_type
            # Omit gpu_count for 0-GPU CPU offers (Runcrate rejects gpu_count=0).
            if offer.gpu_count > 0:
                payload["gpu_count"] = offer.gpu_count
            if offer.region:
                payload["region"] = offer.region
            elif cfg.region is not None:
                payload["region"] = cfg.region

            if cfg.max_hourly_rate is not None:
                candidate = (
                    min(offer.hourly_rate, cfg.expected_hourly_rate)
                    if cfg.expected_hourly_rate is not None
                    else offer.hourly_rate
                )
                payload["expected_hourly_rate"] = cap_expected_hourly_rate(
                    cfg.max_hourly_rate, candidate
                )
            elif cfg.expected_hourly_rate is not None:
                payload["expected_hourly_rate"] = cfg.expected_hourly_rate
            else:
                payload["expected_hourly_rate"] = offer.hourly_rate

        if cfg.storage_gb is not None:
            payload["storage"] = cfg.storage_gb
        if cfg.storage_id is not None and cfg.storage_id.strip():
            payload["storage_id"] = cfg.storage_id.strip()
        if cfg.max_runtime_minutes is not None:
            payload["max_runtime_minutes"] = cfg.max_runtime_minutes
        if cfg.idle_shutdown_minutes is not None:
            payload["idle_shutdown_minutes"] = cfg.idle_shutdown_minutes
        if cfg.auto_stop_action is not None:
            payload["auto_stop_action"] = cfg.auto_stop_action
        if cfg.env_vars:
            payload["env_vars"] = [
                {"key": key, "value": value} for key, value in cfg.env_vars.items()
            ]
        if cfg.startup_commands:
            payload["startup_commands"] = list(cfg.startup_commands)
        return payload

    @classmethod
    async def _wait_for_instance_running(
        cls,
        client: RuncrateClient,
        instance_id: str,
        *,
        ready_timeout_sec: int,
        poll_interval_sec: float,
    ) -> dict[str, Any]:
        """Poll ``GET /instances/{id}/status`` until running, then fetch full coordinates."""
        deadline = anyio.current_time() + float(ready_timeout_sec)
        last_status = "unknown"
        while True:
            status_payload = await client.get_instance_status(instance_id)
            status = str(status_payload.get("status") or "").lower()
            last_status = status or last_status
            if status in _TERMINAL_FAILURE_STATUSES:
                raise RuntimeError(
                    f"Runcrate instance {instance_id} entered terminal state {status!r}."
                )
            if status in _RUNNING_STATUSES:
                full = await client.get_instance(instance_id)
                full_status = str(full.get("status") or status).lower()
                if full_status in _TERMINAL_FAILURE_STATUSES:
                    raise RuntimeError(
                        f"Runcrate instance {instance_id} entered terminal state {full_status!r}."
                    )
                if full.get("ssh_host") or full.get("ip"):
                    return full
            if anyio.current_time() >= deadline:
                raise TimeoutError(
                    f"Runcrate instance {instance_id} did not become running with SSH access "
                    f"within {ready_timeout_sec}s (last status: {last_status!r})."
                )
            await anyio.sleep(poll_interval_sec)

    @classmethod
    async def _wait_for_ssh_and_setup(
        cls,
        transport: RemoteSSHTransport,
        *,
        wait_for_runcrate_ready: bool,
        timeout_sec: int,
        poll_interval_sec: float,
    ) -> None:
        """Wait until SSH answers and (optionally) Runcrate VM setup finishes."""
        deadline = anyio.current_time() + float(timeout_sec)
        probe = (
            RUNCRATE_READY_CHECK_CMD
            if wait_for_runcrate_ready
            else "command -v /usr/bin/python3 >/dev/null 2>&1"
        )
        last_err = ""
        while True:
            rc, out = await transport.probe_shell(probe, timeout_sec=20.0)
            if rc == 0:
                return
            last_err = out or f"exit {rc}"
            if anyio.current_time() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for SSH/setup readiness on "
                    f"{transport.host}:{transport.port} after {timeout_sec}s "
                    f"(last probe: {last_err})."
                )
            await anyio.sleep(poll_interval_sec)

    @classmethod
    async def _best_effort_destroy(
        cls,
        *,
        cfg: RuncrateSandboxConfig,
        instance_id: str | None,
        created_ssh_key_id: str | None,
        ephemeral_dir: Path | None,
    ) -> None:
        delete_budget = max(cfg.launch_timeout_sec + 15.0, 140.0)
        try:
            if instance_id is not None:
                with anyio.move_on_after(delete_budget, shield=True):
                    async with cls._build_client(cfg) as client:
                        try:
                            status_code, body = await client.delete_instance(instance_id)
                            if status_code == 202:
                                logger.warning(
                                    "Runcrate instance %s scheduled for deferred termination "
                                    "(HTTP 202 minimum paid window): %s",
                                    instance_id,
                                    body,
                                )
                        except RuncrateAPIError as exc:
                            logger.warning(
                                "Failed to delete Runcrate instance %s: %s", instance_id, exc
                            )
            if created_ssh_key_id is not None:
                with anyio.move_on_after(30.0, shield=True):
                    async with cls._build_client(cfg) as client:
                        try:
                            await client.delete_ssh_key(created_ssh_key_id)
                        except RuncrateAPIError as exc:
                            logger.warning(
                                "Failed to delete ephemeral Runcrate SSH key %s: %s",
                                created_ssh_key_id,
                                exc,
                            )
        except Exception as exc:
            logger.warning("Runcrate cleanup client error: %s", exc)
        finally:
            if ephemeral_dir is not None:
                shutil.rmtree(ephemeral_dir, ignore_errors=True)

    async def _cleanup_self(self) -> None:
        if self._cleaned_up:
            return
        self._cleaned_up = True
        registry = _current_registry()
        registry.tracked.pop(self._instance_id, None)
        try:
            await self._transport.close()
        finally:
            if self._config.launch_mode == "ephemeral":
                await self._best_effort_destroy(
                    cfg=self._config,
                    instance_id=self._instance_id,
                    created_ssh_key_id=self._created_ssh_key_id,
                    ephemeral_dir=self._ephemeral_dir,
                )

    @classmethod
    async def sample_cleanup(
        cls,
        task_name: str,
        config: SandboxEnvironmentConfigType | None,
        environments: dict[str, SandboxEnvironment],
        interrupted: bool,
    ) -> None:
        del task_name, config, interrupted
        for env in environments.values():
            if isinstance(env, RuncrateSandboxEnvironment):
                await env._cleanup_self()

    @classmethod
    async def task_cleanup(
        cls,
        task_name: str,
        config: SandboxEnvironmentConfigType | None,
        cleanup: bool,
    ) -> None:
        del task_name, config
        registry = _current_registry()
        remaining = list(registry.tracked.values())
        if not remaining:
            return
        if not cleanup:
            for item in remaining:
                registry.tracked.pop(item.instance_id, None)
                conn_hint = (
                    item.env._transport.ssh_login_command()
                    if item.env is not None
                    else item.instance_id
                )
                print(
                    f"Runcrate sandbox instance {item.instance_id} left running "
                    f"(--no-sandbox-cleanup).\n"
                    f"  Connect: {conn_hint}\n"
                    f"  Cleanup: inspect sandbox cleanup runcrate {item.instance_id}"
                )
            return

        for item in remaining:
            if item.env is not None:
                await item.env._cleanup_self()
            else:
                registry.tracked.pop(item.instance_id, None)
                if item.launch_mode == "ephemeral":
                    cleanup_cfg = RuncrateSandboxConfig(
                        api_url=item.api_url,
                        api_key_file=item.api_key_file,
                        allow_insecure_http=item.allow_insecure_http,
                        launch_timeout_sec=item.launch_timeout_sec,
                    )
                    await cls._best_effort_destroy(
                        cfg=cleanup_cfg,
                        instance_id=item.instance_id,
                        created_ssh_key_id=item.created_ssh_key_id,
                        ephemeral_dir=item.ephemeral_dir,
                    )

    @classmethod
    async def cli_cleanup(cls, id: str | None) -> None:
        # Use defaults directly so unrelated RUNCRATE_SANDBOX_* env vars never break cleanup.
        cfg = RuncrateSandboxConfig()
        async with cls._build_client(cfg) as client:
            if id is not None and id.strip():
                target_id = id.strip()
                status_code, body = await client.delete_instance(target_id)
                print(cls._format_delete_message(target_id, None, status_code, body))
                return

            instances = await client.list_instances(search=INSTANCE_NAME_PREFIX)
            targets = [
                inst
                for inst in instances
                if isinstance(inst.get("id"), str)
                and isinstance(inst.get("name"), str)
                and str(inst["name"]).startswith(INSTANCE_NAME_PREFIX)
                and str(inst.get("status") or "").lower() != "terminated"
            ]
            remaining_active = 0
            if not targets:
                print("No active Inspect Runcrate sandbox instances found.")
            else:
                for inst in targets:
                    inst_id = str(inst["id"])
                    inst_name = str(inst["name"])
                    try:
                        status_code, body = await client.delete_instance(inst_id)
                    except RuncrateAPIError as exc:
                        remaining_active += 1
                        print(
                            f"Failed to terminate Runcrate sandbox {inst_name} ({inst_id}): {exc}"
                        )
                        continue
                    if status_code == 202:
                        remaining_active += 1
                    print(cls._format_delete_message(inst_id, inst_name, status_code, body))

            # Prune orphaned ephemeral inspect-* SSH keys only when no active inspect-* VMs remain.
            if remaining_active == 0:
                keys = await client.list_ssh_keys()
                orphaned_keys = [
                    k
                    for k in keys
                    if isinstance(k.get("id"), str)
                    and isinstance(k.get("name"), str)
                    and str(k["name"]).startswith(INSTANCE_NAME_PREFIX)
                ]
                for key in orphaned_keys:
                    key_id = str(key["id"])
                    try:
                        await client.delete_ssh_key(key_id)
                        print(f"Deleted orphaned Runcrate SSH key {key['name']} ({key_id}).")
                    except RuncrateAPIError as exc:
                        print(f"Failed to delete Runcrate SSH key {key_id}: {exc}")

    @staticmethod
    def _format_delete_message(
        instance_id: str,
        instance_name: str | None,
        status_code: int,
        body: dict[str, Any] | None,
    ) -> str:
        label = f"{instance_name} ({instance_id})" if instance_name else instance_id
        if status_code == 202:
            ends_at = body.get("ends_at") if isinstance(body, dict) else None
            suffix = f" (ends at {ends_at})" if ends_at else ""
            return (
                f"Scheduled deferred termination for Runcrate sandbox {label} "
                f"(HTTP 202 minimum paid window{suffix})."
            )
        if status_code == 404:
            return f"Runcrate sandbox {label} was already terminated (HTTP 404)."
        return f"Terminated Runcrate sandbox {label} (HTTP {status_code})."

    async def exec(
        self,
        cmd: list[str],
        input: str | bytes | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        user: str | None = None,
        timeout: int | None = None,
        timeout_retry: bool = True,
        concurrency: bool = True,
    ) -> ExecResult[str]:
        del concurrency
        if self._cleaned_up:
            raise SandboxUnavailableError(
                f"Runcrate sandbox instance {self._instance_id} has already been cleaned up."
            )
        return await self._transport.exec(
            cmd,
            input=input,
            cwd=cwd,
            env=env,
            user=user,
            timeout=timeout,
            timeout_retry=timeout_retry,
        )

    async def write_file(
        self, file: str, contents: str | bytes, *, user: str | None = None
    ) -> None:
        if self._cleaned_up:
            raise SandboxUnavailableError(
                f"Runcrate sandbox instance {self._instance_id} has already been cleaned up."
            )
        await self._transport.write_file(file, contents, user=user)

    @overload
    async def read_file(
        self, file: str, text: Literal[True] = True, *, user: str | None = None
    ) -> str: ...

    @overload
    async def read_file(
        self, file: str, text: Literal[False], *, user: str | None = None
    ) -> bytes: ...

    async def read_file(
        self, file: str, text: bool = True, *, user: str | None = None
    ) -> str | bytes:
        if self._cleaned_up:
            raise SandboxUnavailableError(
                f"Runcrate sandbox instance {self._instance_id} has already been cleaned up."
            )
        return await self._transport.read_file(file, text=text, user=user)

    async def connection(self, *, user: str | None = None) -> SandboxConnection:
        if self._cleaned_up:
            raise ConnectionError(f"Runcrate sandbox instance {self._instance_id} is not running.")
        return SandboxConnection(
            type="runcrate",
            command=self._transport.ssh_login_command(user=user),
        )
