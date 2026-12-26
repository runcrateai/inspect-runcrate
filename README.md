# inspect-runcrate

External [Inspect AI](https://inspect.aisi.org.uk/) `SandboxEnvironment` provider for [Runcrate](https://www.runcrate.ai), an AI cloud offering on-demand NVIDIA, AMD, and CPU virtual machines.

`inspect-runcrate` registers the `runcrate` sandbox provider automatically via Python entry points so you can run Inspect AI evaluations directly on dedicated Runcrate GPU or CPU VMs without extra vendor SDKs.

Full setup guide and configuration reference: [Runcrate Inspect AI integration docs](https://www.runcrate.ai/docs/integrations/inspect).

## Features

- **Automatic Inspect AI discovery:** Registers the `runcrate` sandbox type via `[project.entry-points.inspect_ai]` (`--sandbox runcrate` or `sandbox=("runcrate", "runcrate.yaml")`).
- **On-demand GPU and CPU VMs:** Queries live offers from `GET /api/v1/instances/types`, filters out prepaid term-only, port-mapped, and minimum-billed offers by default, enforces CPU/memory/storage/price caps, and selects the lowest hourly rate.
- **Zero-setup ephemeral SSH keys:** Generates a `0600` Ed25519 keypair per sample, uploads it to Runcrate (reusing existing keys on HTTP 409 SHA256 fingerprint match), and deletes only keys it created on teardown.
- **Full Inspect sandbox contract:** Uses a framed binary protocol over multiplexed SSH directly into `/usr/bin/python3` (never resolving wrappers through writable `PATH`), supporting large binary stdin/file transfers, CRLF preservation, `MAX_EXEC_OUTPUT_SIZE` front-truncation, `MAX_READ_FILE_SIZE` enforcement, process-group timeout termination (`SandboxTimeoutError.reason="command"` vs `"no_response"`), user permission enforcement, and `connection()`.
- **Safe credential and lifecycle handling:** Refuses plaintext `api_key` in config models/YAML so secrets never serialize into Inspect eval logs; recovers from ambiguous launch transport failures by unique instance name; cleans up partial-start failures automatically; supports `inspect sandbox cleanup runcrate`; and handles HTTP 202 minimum-paid-window deletes cleanly.
- **Ephemeral and attach modes:** Provision a fresh VM per sample (`launch_mode: ephemeral`, default) or connect to an existing running VM (`launch_mode: attach`, `instance_id: ...`).

## Installation

Install `inspect-runcrate` in the same Python environment as `inspect-ai`:

```bash
pip install inspect-runcrate
```

Or with `uv`:

```bash
uv pip install inspect-runcrate
```

## Authentication

Create an API key in the [Runcrate dashboard](https://www.runcrate.ai/dashboard/api-keys) and configure it via either an environment variable or a `0600` key file:

```bash
# Option 1: environment variable
export RUNCRATE_API_KEY="rc_live_..."

# Option 2: key file
mkdir -p ~/.runcrate
chmod 700 ~/.runcrate
printf '%s\n' 'rc_live_...' > ~/.runcrate/api_key
chmod 600 ~/.runcrate/api_key
```

## Quick Start

### CLI with YAML config

Create `runcrate.yaml` (see [examples/runcrate.yaml](https://github.com/runcrateai/inspect-runcrate/blob/main/examples/runcrate.yaml)):

```yaml
gpu_type: H100
gpu_count: 1
template: ubuntu-devbox
max_hourly_rate: 3.50
max_runtime_minutes: 120
working_dir: /workspace
```

Run an Inspect evaluation with `--sandbox runcrate:runcrate.yaml`:

```bash
inspect eval my_eval.py --sandbox runcrate:runcrate.yaml --max-sandboxes 2
```

For quick CPU evaluations without a config file, use `--sandbox runcrate` directly (or set `RUNCRATE_SANDBOX_GPU_TYPE=L40S` and `RUNCRATE_SANDBOX_GPU_COUNT=1`).

### Python API

```python
from inspect_ai import Task, task
from inspect_ai.util import SandboxEnvironmentSpec
from inspect_runcrate import RuncrateSandboxConfig


@task
def gpu_coding_eval() -> Task:
    return Task(
        sandbox=SandboxEnvironmentSpec(
            type="runcrate",
            config=RuncrateSandboxConfig(
                gpu_type="L40S",
                gpu_count=1,
                max_hourly_rate=1.50,
                max_runtime_minutes=60,
            ),
        ),
        # dataset=..., solver=..., scorer=...
    )
```

### Cleanup

Samples terminate their Runcrate VMs automatically when each sample completes. If an evaluation was interrupted or run with `--no-sandbox-cleanup`, clean up remaining `inspect-` VMs with:

```bash
inspect sandbox cleanup runcrate
# or a specific instance ID:
inspect sandbox cleanup runcrate <instance_id>
```

## Configuration Reference

| Field | Default | Description |
| --- | --- | --- |
| `launch_mode` | `"ephemeral"` | `"ephemeral"` launches and terminates a VM per sample; `"attach"` connects to an existing running VM without terminating it. |
| `instance_id` | `None` | Existing Runcrate instance ID (required when `launch_mode="attach"`). |
| `gpu_type` | `"CPU"` | Target GPU or CPU type (for example `H100`, `H200`, `B200`, `B300`, `L40S`, `A100_80G`, `RTXPro6000`, `MI300X`, or `CPU`). |
| `gpu_count` | `0` (CPU) / `1` (GPU) | Number of GPUs (`0` for CPU; `1`, `2`, `4`, or `8` for GPU VMs). |
| `instance_type_id` | `None` | Explicit offer slug from `GET /api/v1/instances/types` (bypasses automatic offer selection). |
| `region` | `None` | Optional Runcrate region filter (code, prefix, city, or country; omitted when unset, `"auto"`, `"any"`, or `"global"`). |
| `template` | `"ubuntu-devbox"` | Runcrate OS template slug (for example `ubuntu-devbox`, `ubuntu-train`, `ubuntu-inference`). |
| `cpu_cores`, `memory_gb`, `storage_gb` | `None` | Optional minimum CPU cores, memory (GB), and disk (GB) filters (`storage_gb` is also forwarded for resizable root disks). |
| `storage_id` | `None` | Optional Runcrate storage volume ID mounted at `/workspace` (attach only with single-sample concurrency). |
| `max_hourly_rate` | `None` | Hard USD/hr ceiling enforced in offer selection and server-side launch price validation. |
| `expected_hourly_rate` | `None` | Reject launch with HTTP 409 if the live rate rises more than 2% above this value. |
| `include_community` | `false` | Allow community hosts in addition to datacenter GPUs. |
| `include_spot` | `false` | Allow reclaimable spot instances. |
| `allow_port_mapped` | `false` | Allow container/port-mapped offers during automatic selection. |
| `allow_minimum_billed` | `false` | Allow offers with a minimum paid billing window during automatic selection. |
| `eea_only` | `false` | Restrict launches to hosts registered in the European Economic Area. |
| `max_runtime_minutes` | `None` | Hard runtime limit (`5` to `10080` minutes). |
| `idle_shutdown_minutes` | `None` | Idle GPU auto-shutdown threshold (`5` to `1440` minutes; GPU instances only). |
| `auto_stop_action` | `None` | `"terminate"` or `"pause"` (`"pause"` requires `storage_id`). |
| `env_vars` | `{}` | Environment variables injected encrypted at boot and exposed to `exec()` (`RUNCRATE_` prefix is reserved). |
| `startup_commands` | `[]` | Optional shell commands executed during instance boot. |
| `ssh_key_id` | `None` | Existing Runcrate SSH key ID (requires `ssh_private_key_path`). |
| `ssh_private_key_path` | `None` | Local SSH private key path (auto-generates an ephemeral Ed25519 keypair if omitted in ephemeral mode). |
| `ssh_public_key_path` | `None` | Optional public key path matching `ssh_private_key_path`. |
| `ssh_user` | `"root"` | Default SSH username on the VM. |
| `working_dir` | `"/workspace"` | Default per-sample working directory inside the VM. |
| `api_url` | `"https://www.runcrate.ai/api/v1"` | Runcrate API base URL (also reads `RUNCRATE_API_URL` / `RUNCRATE_API_BASE_URL`). |
| `api_key_file` | `"~/.runcrate/api_key"` | Fallback API key file path when `RUNCRATE_API_KEY` is unset. |
| `wait_for_runcrate_ready` | `true` | Wait for Runcrate VM boot setup completion before marking the sample ready. |

## Development

```bash
uv venv --python 3.11
uv pip install -e ".[dev]"
uv run pytest
uv run ruff check src tests
uv run mypy src
```

## License

MIT. See [LICENSE](https://github.com/runcrateai/inspect-runcrate/blob/main/LICENSE).
