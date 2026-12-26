"""Configuration model and loader for the Runcrate Inspect AI sandbox provider."""

from __future__ import annotations

import ipaddress
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

DEFAULT_API_URL = "https://www.runcrate.ai/api/v1"
DEFAULT_API_KEY_FILE = "~/.runcrate/api_key"
DEFAULT_TEMPLATE = "ubuntu-devbox"
DEFAULT_WORKING_DIR = "/workspace"
DEFAULT_SSH_USER = "root"

ALLOWED_GPU_COUNTS: frozenset[int] = frozenset({1, 2, 4, 8})
MAX_RUNTIME_MINUTES_MIN = 5
MAX_RUNTIME_MINUTES_MAX = 10080
IDLE_SHUTDOWN_MINUTES_MIN = 5
IDLE_SHUTDOWN_MINUTES_MAX = 1440
MAX_LAUNCH_ENV_VARS = 200
MAX_LAUNCH_ENV_TOTAL_BYTES = 65536
MAX_LAUNCH_ENV_VALUE_BYTES = 32768

_LOCALHOST_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
_ANY_REGIONS: frozenset[str] = frozenset({"", "auto", "any", "global"})
_SSH_USER_PATTERN = re.compile(r"^[A-Za-z0-9._][A-Za-z0-9._-]*$")
_SSH_HOST_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_ENV_KEY_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_RESERVED_ENV_PREFIX = "RUNCRATE_"

CANONICAL_GPU_TYPES: tuple[str, ...] = (
    "B300",
    "B200",
    "H200",
    "H200_nvl",
    "H200_sxm",
    "H100",
    "H100_nvl",
    "GH200",
    "A100_80G",
    "A100",
    "L40S",
    "L40",
    "L4",
    "RTXPro6000",
    "RTX6000Ada",
    "RTX5090",
    "RTX4090",
    "RTX3090",
    "A40",
    "A6000",
    "A5000",
    "A10",
    "A4000",
    "V100",
    "V100_32G",
    "MI355X",
    "MI350X",
    "MI325X",
    "MI300X",
    "MI250X",
    "MI210",
    "CPU",
)

_CANONICAL_BY_UPPER: dict[str, str] = {code.upper(): code for code in CANONICAL_GPU_TYPES}

_GPU_TYPE_ALIASES: dict[str, str] = {
    "B300": "B300",
    "B300288": "B300",
    "B200": "B200",
    "B200180": "B200",
    "B200192": "B200",
    "H200": "H200",
    "H200141": "H200",
    "H200143": "H200",
    "H200SXM": "H200_sxm",
    "H200SXM5": "H200_sxm",
    "H200141SXM": "H200_sxm",
    "H200NVL": "H200_nvl",
    "H200141NVL": "H200_nvl",
    "H200NVL141": "H200_nvl",
    "H100": "H100",
    "H10080": "H100",
    "H100SXM": "H100",
    "H100SXM5": "H100",
    "H100SXM80": "H100",
    "H100SXM580": "H100",
    "H100PCIE": "H100",
    "H100PCIE80": "H100",
    "H10080SXM": "H100",
    "H10080SXM5": "H100",
    "H10080PCIE": "H100",
    "H100NVL": "H100_nvl",
    "H10094NVL": "H100_nvl",
    "H100NVL94": "H100_nvl",
    "GH200": "GH200",
    "A10080": "A100_80G",
    "A100XL": "A100_80G",
    "A10080SXM": "A100_80G",
    "A10080SXM4": "A100_80G",
    "A10080PCIE": "A100_80G",
    "A100SXM480": "A100_80G",
    "A100PCIE80": "A100_80G",
    "A10040": "A100",
    "A10040SXM": "A100",
    "A10040PCIE": "A100",
    "L40S": "L40S",
    "L40S48": "L40S",
    "L40": "L40",
    "L4048": "L40",
    "L4": "L4",
    "L424": "L4",
    "RTXPRO6000": "RTXPro6000",
    "RTXPRO600096": "RTXPro6000",
    "RTXPRO6000BLACKWELL": "RTXPro6000",
    "RTX6000ADA": "RTX6000Ada",
    "RTX6000ADA48": "RTX6000Ada",
    "6000ADA": "RTX6000Ada",
    "RTX5090": "RTX5090",
    "RTX509032": "RTX5090",
    "5090": "RTX5090",
    "RTX4090": "RTX4090",
    "RTX409024": "RTX4090",
    "4090": "RTX4090",
    "RTX3090": "RTX3090",
    "RTX309024": "RTX3090",
    "3090": "RTX3090",
    "A40": "A40",
    "A4048": "A40",
    "A6000": "A6000",
    "RTXA6000": "A6000",
    "RTXA600048": "A6000",
    "A600048": "A6000",
    "A5000": "A5000",
    "RTXA5000": "A5000",
    "RTXA500024": "A5000",
    "A500024": "A5000",
    "A10": "A10",
    "A1024": "A10",
    "A4000": "A4000",
    "RTXA4000": "A4000",
    "RTXA400016": "A4000",
    "A400016": "A4000",
    "V100": "V100",
    "V10016": "V100",
    "V10032": "V100_32G",
    "MI355X": "MI355X",
    "MI355X288": "MI355X",
    "MI350X": "MI350X",
    "MI350X288": "MI350X",
    "MI325X": "MI325X",
    "MI325X256": "MI325X",
    "MI300X": "MI300X",
    "MI300X192": "MI300X",
    "MI250X": "MI250X",
    "MI250X128": "MI250X",
    "MI210": "MI210",
    "MI21064": "MI210",
    "CPU": "CPU",
}


def normalize_gpu_type(value: str) -> str:
    """Normalize a user-supplied GPU type string to Runcrate's canonical code when known."""
    stripped = value.strip()
    if not stripped:
        raise ValueError("gpu_type must not be empty.")
    exact = _CANONICAL_BY_UPPER.get(stripped.upper())
    if exact is not None:
        return exact
    key = re.sub(r"[\s_-]", "", stripped.upper())
    key = re.sub(r"^(?:NVIDIA|AMDINSTINCT|AMD)", "", key)
    key = re.sub(r"^(?:GEFORCE|TESLA)", "", key)
    key = re.sub(r"(\d)(?:GIB|GB|GI|G)(?=$|[A-Z])", r"\1", key)
    return _GPU_TYPE_ALIASES.get(key, stripped)


def normalize_region(region: str | None) -> str | None:
    """Normalize optional region filter, treating empty, ``auto``, ``any``, or ``global`` unset."""
    if region is None:
        return None
    cleaned = region.strip()
    if cleaned.lower() in _ANY_REGIONS:
        return None
    return cleaned


def validate_ssh_user(user: str) -> str:
    """Validate an SSH username against safe POSIX username characters."""
    cleaned = user.strip()
    if not cleaned or not _SSH_USER_PATTERN.fullmatch(cleaned):
        raise ValueError(f"Invalid SSH user: {user!r}")
    return cleaned


def validate_ssh_host(host: str) -> str:
    """Validate an SSH host (IP literal or safe hostname without leading dash)."""
    if any(ch in host for ch in ("\n", "\r", "\x00")):
        raise ValueError(f"Invalid Runcrate SSH host: {host!r}")
    cleaned = host.strip()
    if (
        not cleaned
        or cleaned.startswith("-")
        or "%" in cleaned
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned)
    ):
        raise ValueError(f"Invalid Runcrate SSH host: {host!r}")
    try:
        ipaddress.ip_address(cleaned)
        return cleaned
    except ValueError:
        pass
    if not _SSH_HOST_PATTERN.fullmatch(cleaned):
        raise ValueError(f"Invalid Runcrate SSH host: {host!r}")
    return cleaned


def normalize_api_url(
    api_url: str | None = None,
    *,
    allow_insecure_http: bool = False,
) -> str:
    """Resolve and strictly validate the Runcrate ``/api/v1`` base URL."""
    raw = (
        api_url
        or os.environ.get("RUNCRATE_API_URL")
        or os.environ.get("RUNCRATE_API_BASE_URL")
        or os.environ.get("RUNCRATE_BASE_URL")
        or DEFAULT_API_URL
    ).strip()
    if not raw:
        raw = DEFAULT_API_URL
    parsed = urlparse(raw)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise ValueError(f"Invalid Runcrate API URL: {raw!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Runcrate API URL must not embed credentials.")
    if parsed.params or parsed.query or parsed.fragment:
        raise ValueError(
            "Runcrate API URL must not include path parameters, query parameters, or fragments."
        )
    if parsed.scheme == "http":
        host = (parsed.hostname or "").lower()
        if not allow_insecure_http and host not in _LOCALHOST_HOSTS:
            raise ValueError(
                f"Refusing insecure HTTP Runcrate API URL {raw!r}; use HTTPS "
                "(or set allow_insecure_http=True for local testing)."
            )
    normalized = raw.rstrip("/")
    if not normalized.endswith("/api/v1"):
        normalized = f"{normalized}/api/v1"
    return normalized


class RuncrateSandboxConfig(BaseModel):
    """Configuration for launching or attaching a Runcrate VM sandbox in Inspect AI."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    launch_mode: Literal["ephemeral", "attach"] = Field(
        default="ephemeral",
        description=(
            "Launch a fresh Runcrate VM per sample ('ephemeral') "
            "or reuse an existing VM ('attach')."
        ),
    )
    instance_id: str | None = Field(
        default=None,
        description="Existing Runcrate instance ID (required when launch_mode='attach').",
    )
    gpu_type: str | None = Field(
        default=None,
        description=(
            "Target Runcrate GPU or CPU type (for example H100, L40S, A100_80G, MI300X, or CPU)."
        ),
    )
    gpu_count: int | None = Field(
        default=None,
        description="Number of GPUs per VM (0 for CPU; 1, 2, 4, or 8 for GPU instances).",
    )
    instance_type_id: str | None = Field(
        default=None,
        description="Explicit Runcrate offer slug from GET /api/v1/instances/types.",
    )
    region: str | None = Field(
        default=None,
        description="Optional Runcrate region code filter (omitted when unset or 'global').",
    )
    template: str = Field(
        default=DEFAULT_TEMPLATE,
        min_length=1,
        description="Runcrate OS template slug (default: ubuntu-devbox).",
    )
    cpu_cores: int | None = Field(default=None, ge=1)
    memory_gb: int | None = Field(default=None, ge=1)
    storage_gb: int | None = Field(default=None, ge=1)
    storage_id: str | None = Field(
        default=None,
        description="Optional Runcrate storage volume ID mounted at /workspace.",
    )
    max_hourly_rate: float | None = Field(default=None, gt=0)
    expected_hourly_rate: float | None = Field(default=None, gt=0)
    include_community: StrictBool = Field(default=False)
    include_spot: StrictBool = Field(default=False)
    allow_port_mapped: StrictBool = Field(default=False)
    allow_minimum_billed: StrictBool = Field(default=False)
    eea_only: StrictBool = Field(default=False)
    max_runtime_minutes: int | None = Field(
        default=None,
        ge=MAX_RUNTIME_MINUTES_MIN,
        le=MAX_RUNTIME_MINUTES_MAX,
    )
    idle_shutdown_minutes: int | None = Field(
        default=None,
        ge=IDLE_SHUTDOWN_MINUTES_MIN,
        le=IDLE_SHUTDOWN_MINUTES_MAX,
    )
    auto_stop_action: Literal["terminate", "pause"] | None = Field(default=None)
    env_vars: dict[str, str] = Field(default_factory=dict)
    startup_commands: list[str] = Field(default_factory=list)
    ssh_key_id: str | None = Field(default=None)
    ssh_private_key_path: str | None = Field(default=None)
    ssh_public_key_path: str | None = Field(default=None)
    ssh_user: str = Field(default=DEFAULT_SSH_USER, min_length=1)
    working_dir: str = Field(default=DEFAULT_WORKING_DIR, min_length=1)
    api_url: str | None = Field(default=None)
    api_key_file: str = Field(default=DEFAULT_API_KEY_FILE, min_length=1)
    allow_insecure_http: StrictBool = Field(default=False)
    wait_for_runcrate_ready: StrictBool = Field(default=True)
    ready_timeout_sec: int = Field(default=600, ge=10)
    ssh_connect_timeout_sec: int = Field(default=180, ge=5)
    status_poll_interval_sec: float = Field(default=5.0, ge=0.1)
    http_timeout_sec: float = Field(default=30.0, ge=1.0)
    launch_timeout_sec: float = Field(default=125.0, ge=10.0)
    status_timeout_sec: float = Field(default=65.0, ge=10.0)

    @model_validator(mode="before")
    @classmethod
    def _reject_plaintext_api_key(cls, data: Any) -> Any:
        if isinstance(data, dict) and "api_key" in data:
            raise ValueError(
                "Plaintext 'api_key' is not accepted in RuncrateSandboxConfig so credentials "
                "are never serialized into Inspect evaluation logs. Set RUNCRATE_API_KEY in "
                "your environment or point 'api_key_file' to a 0600 key file."
            )
        return data

    @field_validator("gpu_type")
    @classmethod
    def _validate_gpu_type(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return normalize_gpu_type(value)

    @field_validator("region")
    @classmethod
    def _validate_region(cls, value: str | None) -> str | None:
        return normalize_region(value)

    @field_validator("ssh_user")
    @classmethod
    def _validate_ssh_user_field(cls, value: str) -> str:
        return validate_ssh_user(value)

    @field_validator("working_dir")
    @classmethod
    def _validate_working_dir(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned.startswith("/") or any(ch in cleaned for ch in ("\n", "\r", "\x00")):
            raise ValueError(
                f"working_dir must be a single-line absolute POSIX path; got {value!r}."
            )
        return cleaned

    @field_validator("max_hourly_rate", "expected_hourly_rate")
    @classmethod
    def _validate_finite_rate(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("Hourly rate must be a finite positive number.")
        return value

    @field_validator("env_vars")
    @classmethod
    def _validate_env_vars(cls, value: dict[str, str]) -> dict[str, str]:
        if len(value) > MAX_LAUNCH_ENV_VARS:
            raise ValueError(
                f"env_vars supports at most {MAX_LAUNCH_ENV_VARS} variables; got {len(value)}."
            )
        total_bytes = 0
        for key, val in value.items():
            if not _ENV_KEY_PATTERN.fullmatch(key):
                raise ValueError(f"Invalid env_vars key {key!r}.")
            if key.startswith(_RESERVED_ENV_PREFIX):
                raise ValueError(
                    f"env_vars key {key!r} uses the reserved {_RESERVED_ENV_PREFIX!r} prefix."
                )
            if "\x00" in val:
                raise ValueError(f"env_vars value for {key!r} must not contain NUL bytes.")
            val_bytes = len(val.encode("utf-8"))
            if val_bytes > MAX_LAUNCH_ENV_VALUE_BYTES:
                raise ValueError(
                    f"env_vars value for {key!r} exceeds {MAX_LAUNCH_ENV_VALUE_BYTES} bytes."
                )
            total_bytes += len(key.encode("utf-8")) + val_bytes
        if total_bytes > MAX_LAUNCH_ENV_TOTAL_BYTES:
            raise ValueError(f"Total env_vars size exceeds {MAX_LAUNCH_ENV_TOTAL_BYTES} bytes.")
        return value

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> RuncrateSandboxConfig:
        if self.api_url is not None:
            normalize_api_url(self.api_url, allow_insecure_http=bool(self.allow_insecure_http))

        if self.launch_mode == "attach":
            if not self.instance_id or not self.instance_id.strip():
                raise ValueError("instance_id is required when launch_mode='attach'.")
            if not self.ssh_private_key_path or not self.ssh_private_key_path.strip():
                raise ValueError("ssh_private_key_path is required when launch_mode='attach'.")
        elif self.instance_id is not None and self.instance_id.strip():
            raise ValueError("instance_id may only be set when launch_mode='attach'.")

        if self.ssh_key_id is not None and not self.ssh_key_id.strip():
            raise ValueError("ssh_key_id must not be empty when provided.")
        if self.ssh_key_id is not None and (
            not self.ssh_private_key_path or not self.ssh_private_key_path.strip()
        ):
            raise ValueError("ssh_private_key_path is required when ssh_key_id is specified.")

        if self.auto_stop_action == "pause" and not (self.storage_id and self.storage_id.strip()):
            raise ValueError(
                "auto_stop_action='pause' requires storage_id "
                "(a storage volume attached at launch)."
            )

        if self.gpu_count is not None:
            if self.gpu_count == 0:
                if self.gpu_type is not None and self.gpu_type.upper() != "CPU":
                    raise ValueError(
                        "gpu_count=0 is only valid for CPU instances; "
                        f"got gpu_type={self.gpu_type!r}."
                    )
            elif self.gpu_count not in ALLOWED_GPU_COUNTS:
                raise ValueError(
                    f"Runcrate supports GPU counts in {sorted(ALLOWED_GPU_COUNTS)} "
                    f"(or 0 for CPU); got {self.gpu_count}."
                )
            elif self.gpu_type is not None and self.gpu_type.upper() == "CPU":
                raise ValueError("gpu_type='CPU' cannot be combined with gpu_count > 0.")

        if self.idle_shutdown_minutes is not None and self.launch_mode == "ephemeral":
            if (self.resolved_gpu_type() or "").upper() == "CPU" or self.resolved_gpu_count() == 0:
                raise ValueError(
                    "idle_shutdown_minutes is only supported for GPU instances, not CPU VMs."
                )

        return self

    def __hash__(self) -> int:
        parts: list[Any] = []
        for field_name in type(self).model_fields:
            val = getattr(self, field_name)
            if isinstance(val, dict):
                parts.append((field_name, tuple(sorted(val.items()))))
            elif isinstance(val, list):
                parts.append((field_name, tuple(val)))
            else:
                parts.append((field_name, val))
        return hash(tuple(parts))

    def resolved_gpu_type(self) -> str | None:
        """Return effective GPU/CPU type when ``instance_type_id`` is not pinned."""
        if self.instance_type_id:
            return self.gpu_type
        if self.gpu_type is not None:
            return self.gpu_type
        if self.gpu_count is not None and self.gpu_count > 0:
            return None
        return "CPU"

    def resolved_gpu_count(self) -> int | None:
        """Return effective GPU count (0 for CPU, 1..8 for GPUs, None when pinned)."""
        if self.gpu_count is not None:
            return self.gpu_count
        if self.instance_type_id:
            return None
        gpu = self.resolved_gpu_type()
        if gpu is None:
            return None
        return 0 if gpu.upper() == "CPU" else 1


def load_sandbox_config(
    config: BaseModel | str | None,
) -> RuncrateSandboxConfig:
    """Resolve an Inspect AI sandbox config argument (None, path, or model) into a config."""
    if config is None:
        env_overrides: dict[str, Any] = {}
        env_gpu_type = os.environ.get("RUNCRATE_SANDBOX_GPU_TYPE", "").strip()
        if env_gpu_type:
            env_overrides["gpu_type"] = env_gpu_type
        env_gpu_count = os.environ.get("RUNCRATE_SANDBOX_GPU_COUNT", "").strip()
        if env_gpu_count:
            env_overrides["gpu_count"] = int(env_gpu_count)
        env_instance_type = os.environ.get("RUNCRATE_SANDBOX_INSTANCE_TYPE_ID", "").strip()
        if env_instance_type:
            env_overrides["instance_type_id"] = env_instance_type
        env_region = os.environ.get("RUNCRATE_SANDBOX_REGION", "").strip()
        if env_region:
            env_overrides["region"] = env_region
        env_template = os.environ.get("RUNCRATE_SANDBOX_TEMPLATE", "").strip()
        if env_template:
            env_overrides["template"] = env_template
        env_max_rate = os.environ.get("RUNCRATE_SANDBOX_MAX_HOURLY_RATE", "").strip()
        if env_max_rate:
            env_overrides["max_hourly_rate"] = float(env_max_rate)
        return RuncrateSandboxConfig.model_validate(env_overrides)

    if isinstance(config, RuncrateSandboxConfig):
        return config

    if isinstance(config, BaseModel):
        return RuncrateSandboxConfig.model_validate(config.model_dump())

    if isinstance(config, str):
        path = Path(config).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Runcrate sandbox config file not found: {path}")
        raw_text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            loaded: Any = json.loads(raw_text)
        else:
            loaded = yaml.safe_load(raw_text)
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Runcrate sandbox config file {path} must contain a mapping/object.")
        return RuncrateSandboxConfig.model_validate(loaded)

    raise TypeError(f"Unsupported Runcrate sandbox config type: {type(config).__name__}")
