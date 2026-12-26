"""Tests for RuncrateSandboxConfig validation, file loading, and Inspect entry-point discovery."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from inspect_ai._util.entrypoints import clear_entry_points_state, ensure_entry_points
from inspect_ai.util._sandbox.environment import SandboxEnvironmentSpec
from inspect_ai.util._sandbox.registry import registry_find_sandboxenv
from pydantic import ValidationError

from inspect_runcrate import RuncrateSandboxConfig, RuncrateSandboxEnvironment
from inspect_runcrate.config import load_sandbox_config, normalize_api_url, normalize_gpu_type


def test_entry_point_discovers_runcrate_sandbox() -> None:
    clear_entry_points_state()
    ensure_entry_points()
    cls = registry_find_sandboxenv("runcrate")
    assert cls is RuncrateSandboxEnvironment
    assert cls.config_files() == ["runcrate.yaml", "runcrate.yml", "runcrate.json"]
    assert cls.is_docker_compatible() is False
    assert cls.default_concurrency() == 4


def test_sandbox_spec_deserializes_and_hashes_runcrate_config() -> None:
    clear_entry_points_state()
    ensure_entry_points()
    spec = SandboxEnvironmentSpec.model_validate(
        {
            "type": "runcrate",
            "config": {
                "gpu_type": "H100 80GB SXM5",
                "gpu_count": 1,
                "max_hourly_rate": 3.0,
                "env_vars": {"FOO": "bar", "NUM": "42"},
                "startup_commands": ["echo ready"],
            },
        }
    )
    assert isinstance(spec.config, RuncrateSandboxConfig)
    assert spec.config.gpu_type == "H100"
    assert spec.config.gpu_count == 1
    assert spec.config.max_hourly_rate == 3.0
    # Inspect AI keys caches and bindings on SandboxEnvironmentSpec.
    assert isinstance(hash(spec.config), int)
    assert isinstance(hash(spec), int)
    assert spec in {spec}
    cache: dict[SandboxEnvironmentSpec, str] = {spec: "ok"}
    assert cache[spec] == "ok"


def test_rejects_plaintext_api_key_in_config() -> None:
    with pytest.raises(ValidationError, match="Plaintext 'api_key' is not accepted"):
        RuncrateSandboxConfig.model_validate({"api_key": "rc_live_secret"})


def test_gpu_type_normalization() -> None:
    assert normalize_gpu_type("H100 80GB SXM5") == "H100"
    assert normalize_gpu_type("H100 SXM5 80GB") == "H100"
    assert normalize_gpu_type("H100 NVL") == "H100_nvl"
    assert normalize_gpu_type("H200 SXM") == "H200_sxm"
    assert normalize_gpu_type("H200_sxm") == "H200_sxm"
    assert normalize_gpu_type("H200 143GB") == "H200"
    assert normalize_gpu_type("H200 NVL") == "H200_nvl"
    assert normalize_gpu_type("NVIDIA GeForce RTX 4090") == "RTX4090"
    assert normalize_gpu_type("NVIDIA Tesla V100") == "V100"
    assert normalize_gpu_type("RTX A6000 48GB") == "A6000"
    assert normalize_gpu_type("NVIDIA A100 80GB") == "A100_80G"
    assert normalize_gpu_type("A100") == "A100"
    assert normalize_gpu_type("AMD Instinct MI300X 192GB") == "MI300X"
    assert normalize_gpu_type("MI325X") == "MI325X"
    assert normalize_gpu_type("RTX PRO 6000 Blackwell") == "RTXPro6000"
    assert normalize_gpu_type("L4") == "L4"
    assert normalize_gpu_type("A5000") == "A5000"
    assert normalize_gpu_type("RTX 3090") == "RTX3090"
    assert normalize_gpu_type("cpu") == "CPU"


def test_cross_field_validations() -> None:
    with pytest.raises(ValidationError, match="instance_id is required"):
        RuncrateSandboxConfig(launch_mode="attach")

    with pytest.raises(ValidationError, match="ssh_private_key_path is required"):
        RuncrateSandboxConfig(launch_mode="attach", instance_id="inst-1")

    with pytest.raises(ValidationError, match="may only be set when launch_mode='attach'"):
        RuncrateSandboxConfig(launch_mode="ephemeral", instance_id="inst-1")

    with pytest.raises(ValidationError, match="ssh_private_key_path is required"):
        RuncrateSandboxConfig(ssh_key_id="key-1")

    with pytest.raises(ValidationError, match="requires storage_id"):
        RuncrateSandboxConfig(auto_stop_action="pause")

    with pytest.raises(ValidationError, match="Runcrate supports GPU counts"):
        RuncrateSandboxConfig(gpu_type="H100", gpu_count=3)

    with pytest.raises(ValidationError, match="only valid for CPU"):
        RuncrateSandboxConfig(gpu_type="H100", gpu_count=0)

    with pytest.raises(ValidationError, match="cannot be combined with gpu_count > 0"):
        RuncrateSandboxConfig(gpu_type="CPU", gpu_count=1)

    with pytest.raises(ValidationError, match="reserved 'RUNCRATE_' prefix"):
        RuncrateSandboxConfig(env_vars={"RUNCRATE_SECRET": "x"})

    with pytest.raises(ValidationError, match="working_dir must be a single-line absolute"):
        RuncrateSandboxConfig(working_dir="relative/path")

    with pytest.raises(ValidationError, match="greater than or equal to 5"):
        RuncrateSandboxConfig(max_runtime_minutes=2)

    with pytest.raises(ValidationError, match="idle_shutdown_minutes is only supported for GPU"):
        RuncrateSandboxConfig(gpu_type="CPU", idle_shutdown_minutes=15)

    assert RuncrateSandboxConfig(region="auto").region is None
    assert RuncrateSandboxConfig(region="any").region is None
    assert RuncrateSandboxConfig(region="global").region is None


def test_normalize_api_url_security() -> None:
    assert normalize_api_url("https://www.runcrate.ai") == "https://www.runcrate.ai/api/v1"
    assert normalize_api_url("https://www.runcrate.ai/api/v1/") == "https://www.runcrate.ai/api/v1"
    assert normalize_api_url("http://127.0.0.1:3100") == "http://127.0.0.1:3100/api/v1"

    with pytest.raises(ValueError, match="Refusing insecure HTTP"):
        normalize_api_url("http://api.runcrate.ai")

    with pytest.raises(ValueError, match="must not embed credentials"):
        normalize_api_url("https://user:pass@www.runcrate.ai")

    with pytest.raises(ValueError, match="must not include"):
        normalize_api_url("https://www.runcrate.ai/api/v1?foo=bar")


def test_load_sandbox_config_from_yaml_json_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    yml = tmp_path / "runcrate.yaml"
    yml.write_text("gpu_type: L40S\ngpu_count: 1\nregion: global\n", encoding="utf-8")
    cfg = load_sandbox_config(str(yml))
    assert cfg.gpu_type == "L40S"
    assert cfg.gpu_count == 1
    assert cfg.region is None

    js = tmp_path / "runcrate.json"
    js.write_text(json.dumps({"gpu_type": "CPU", "working_dir": "/work"}), encoding="utf-8")
    cfg_js = load_sandbox_config(str(js))
    assert cfg_js.resolved_gpu_type() == "CPU"
    assert cfg_js.resolved_gpu_count() == 0
    assert cfg_js.working_dir == "/work"

    monkeypatch.setenv("RUNCRATE_SANDBOX_GPU_TYPE", "H200")
    monkeypatch.setenv("RUNCRATE_SANDBOX_GPU_COUNT", "2")
    monkeypatch.setenv("RUNCRATE_SANDBOX_MAX_HOURLY_RATE", "6.5")
    cfg_env = load_sandbox_config(None)
    assert cfg_env.gpu_type == "H200"
    assert cfg_env.gpu_count == 2
    assert cfg_env.max_hourly_rate == 6.5
