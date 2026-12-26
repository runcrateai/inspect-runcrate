"""In-memory mock Runcrate ``/api/v1`` server matching Runcrate's backend contract."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Any
from urllib.parse import unquote

import httpx

from inspect_runcrate.client import (
    gpu_type_answers,
    location_looks_eea,
    openssh_sha256_fingerprint,
    region_matches,
)

_ALLOWED_GPU_COUNTS = frozenset({1, 2, 4, 8})
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_GPU_ONLY_TEMPLATES = frozenset({"ubuntu-train", "ubuntu-inference"})


def _micro_dollars(rate: float) -> int:
    return int((Decimal(str(rate)) * Decimal(1_000_000)).to_integral_value(rounding=ROUND_HALF_UP))


def price_rose_too_far(shown_hourly: float, live_hourly: float) -> bool:
    """Mirror Runcrate's 2% micro-dollar round-half-up launch price check."""
    live_micros = _micro_dollars(live_hourly)
    allowed_micros = int(
        (Decimal(str(shown_hourly)) * Decimal("1.02") * Decimal(1_000_000)).to_integral_value(
            rounding=ROUND_HALF_UP
        )
    )
    return live_micros > allowed_micros


def default_catalog() -> list[dict[str, Any]]:
    """Return a realistic catalog of CPU, GPU, spot, community, term, and port-mapped offers."""
    return [
        {
            "id": "cpu-dc-us-east-4c",
            "gpu_type": "CPU",
            "gpu_count": 0,
            "cpu_cores": 4,
            "memory_gb": 16,
            "storage_gb": 100,
            "region": "us-east-1",
            "location": "Newark, NJ, United States",
            "deployment_type": "vm",
            "host_tier": "datacenter",
            "term_only": False,
            "port_mapped": False,
            "minimum_billed_minutes": 0,
            "hourly_rate": 0.12,
        },
        {
            "id": "h100-dc-us-east-1x-expensive",
            "gpu_type": "H100",
            "gpu_count": 1,
            "cpu_cores": 24,
            "memory_gb": 200,
            "storage_gb": 500,
            "region": "us-east-1",
            "location": "Newark, NJ, United States",
            "deployment_type": "vm",
            "host_tier": "datacenter",
            "term_only": False,
            "port_mapped": False,
            "minimum_billed_minutes": 0,
            "hourly_rate": 2.95,
        },
        {
            "id": "h100-dc-us-east-1x-cheap",
            "gpu_type": "H100",
            "gpu_count": 1,
            "cpu_cores": 16,
            "memory_gb": 128,
            "storage_gb": 250,
            "region": "us-east-1",
            "location": "Newark, NJ, United States",
            "deployment_type": "vm",
            "host_tier": "datacenter",
            "term_only": False,
            "port_mapped": False,
            "minimum_billed_minutes": 0,
            "hourly_rate": 2.10,
        },
        {
            "id": "h100-dc-de-fra-1x",
            "gpu_type": "H100",
            "gpu_count": 1,
            "cpu_cores": 16,
            "memory_gb": 128,
            "storage_gb": 250,
            "region": "de/fra/2",
            "location": "Frankfurt, Germany",
            "deployment_type": "vm",
            "host_tier": "datacenter",
            "term_only": False,
            "port_mapped": False,
            "minimum_billed_minutes": 0,
            "hourly_rate": 2.40,
        },
        {
            "id": "h100-bm-us-east-8x",
            "gpu_type": "H100",
            "gpu_count": 8,
            "cpu_cores": 128,
            "memory_gb": 1024,
            "storage_gb": 4000,
            "region": "us-east-1",
            "location": "Newark, NJ, United States",
            "deployment_type": "baremetal",
            "host_tier": "datacenter",
            "term_only": False,
            "port_mapped": False,
            "minimum_billed_minutes": 0,
            "hourly_rate": 16.00,
        },
        {
            "id": "h200-nvl-dc-us-east-1x",
            "gpu_type": "H200_nvl",
            "gpu_count": 1,
            "cpu_cores": 16,
            "memory_gb": 180,
            "storage_gb": 400,
            "region": "us-east-1",
            "location": "Newark, NJ, United States",
            "deployment_type": "vm",
            "host_tier": "datacenter",
            "term_only": False,
            "port_mapped": False,
            "minimum_billed_minutes": 0,
            "hourly_rate": 2.80,
        },
        {
            "id": "h200-sxm-dc-us-east-1x",
            "gpu_type": "H200",
            "gpu_count": 1,
            "cpu_cores": 24,
            "memory_gb": 240,
            "storage_gb": 500,
            "region": "us-east-1",
            "location": "Newark, NJ, United States",
            "deployment_type": "vm",
            "host_tier": "datacenter",
            "term_only": False,
            "port_mapped": False,
            "minimum_billed_minutes": 0,
            "hourly_rate": 3.40,
        },
        {
            "id": "h100-port-mapped-1x",
            "gpu_type": "H100",
            "gpu_count": 1,
            "cpu_cores": 16,
            "memory_gb": 128,
            "storage_gb": 200,
            "region": "us-east-1",
            "location": "Newark, NJ, United States",
            "deployment_type": "container",
            "host_tier": "datacenter",
            "term_only": False,
            "port_mapped": True,
            "minimum_billed_minutes": 0,
            "hourly_rate": 1.60,
        },
        {
            "id": "h100-term-only-1x",
            "gpu_type": "H100",
            "gpu_count": 1,
            "cpu_cores": 16,
            "memory_gb": 128,
            "storage_gb": 250,
            "region": "us-east-1",
            "location": "Newark, NJ, United States",
            "deployment_type": "vm",
            "host_tier": "datacenter",
            "capacity_tier": "on_demand",
            "term_only": True,
            "port_mapped": False,
            "minimum_billed_minutes": 0,
            "hourly_rate": 1.40,
        },
        {
            "id": "h100-min-billed-1x",
            "gpu_type": "H100",
            "gpu_count": 1,
            "cpu_cores": 16,
            "memory_gb": 128,
            "storage_gb": 250,
            "region": "us-east-1",
            "location": "Newark, NJ, United States",
            "deployment_type": "vm",
            "host_tier": "datacenter",
            "term_only": False,
            "port_mapped": False,
            "minimum_billed_minutes": 60,
            "hourly_rate": 1.75,
        },
        {
            "id": "h100-community-1x",
            "gpu_type": "H100",
            "gpu_count": 1,
            "cpu_cores": 16,
            "memory_gb": 128,
            "storage_gb": 250,
            "region": "us-east-1",
            "location": "Newark, NJ, United States",
            "deployment_type": "vm",
            "host_tier": "community",
            "term_only": False,
            "port_mapped": False,
            "minimum_billed_minutes": 0,
            "hourly_rate": 1.50,
        },
        {
            "id": "h100-spot-1x",
            "gpu_type": "H100",
            "gpu_count": 1,
            "cpu_cores": 16,
            "memory_gb": 128,
            "storage_gb": 250,
            "region": "us-east-1",
            "location": "Newark, NJ, United States",
            "deployment_type": "vm",
            "host_tier": "datacenter",
            "capacity_tier": "spot",
            "term_only": False,
            "port_mapped": False,
            "minimum_billed_minutes": 0,
            "hourly_rate": 1.30,
        },
    ]


@dataclass
class FakeRuncrateServer:
    """In-memory mock backend matching Runcrate's ``/api/v1`` routes."""

    api_key: str = "rc_test_secret_token"
    catalog: list[dict[str, Any]] = field(default_factory=default_catalog)
    instances: dict[str, dict[str, Any]] = field(default_factory=dict)
    ssh_keys: dict[str, dict[str, Any]] = field(default_factory=dict)
    status_polls_before_running: int = 1
    fail_next_launch_with_502_after_creating: bool = False
    fail_next_status_with_error: bool = False
    return_202_on_delete: bool = False
    live_price_overrides: dict[str, float] = field(default_factory=dict)
    transient_get_failures: dict[str, list[tuple[int, dict[str, str]]]] = field(
        default_factory=dict
    )
    requests_log: list[tuple[str, str, dict[str, Any] | None]] = field(default_factory=list)
    _poll_counts: dict[str, int] = field(default_factory=dict)
    _next_instance_seq: int = 1
    _next_key_seq: int = 1

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _error(
        self,
        status: int,
        code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        err_obj: dict[str, Any] = {"code": code, "message": message}
        if details is not None:
            err_obj["details"] = details
        return httpx.Response(status, json={"error": err_obj}, headers=headers)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        body: dict[str, Any] | None = None
        if request.content:
            try:
                body = json.loads(request.content.decode("utf-8"))
            except ValueError:
                return self._error(400, "bad_request", "Invalid JSON")

        path = request.url.path
        self.requests_log.append((request.method, path, body))

        auth = request.headers.get("Authorization", "")
        if auth != f"Bearer {self.api_key}":
            return self._error(401, "unauthorized", "Invalid API key")

        if request.method == "GET":
            queued = self.transient_get_failures.get(path)
            if queued:
                st, hdrs = queued.pop(0)
                code = "rate_limited" if st == 429 else "upstream"
                return self._error(st, code, "Transient", headers=hdrs)

        if path == "/api/v1/instances/types" and request.method == "GET":
            return self._handle_list_types(request)
        if path == "/api/v1/instances" and request.method == "GET":
            return self._handle_list_instances(request)
        if path == "/api/v1/instances" and request.method == "POST":
            return self._handle_create_instance(body or {})
        if (
            path.startswith("/api/v1/instances/")
            and path.endswith("/status")
            and request.method == "GET"
        ):
            inst_id = unquote(path[len("/api/v1/instances/") : -len("/status")])
            return self._handle_instance_status(inst_id)
        if path.startswith("/api/v1/instances/"):
            inst_id = unquote(path[len("/api/v1/instances/") :])
            if request.method == "GET":
                return self._handle_get_instance(inst_id)
            if request.method == "DELETE":
                return self._handle_delete_instance(inst_id)
        if path == "/api/v1/ssh-keys" and request.method == "GET":
            return httpx.Response(
                200,
                json={"data": [self._public_ssh_key(row) for row in self.ssh_keys.values()]},
            )
        if path == "/api/v1/ssh-keys" and request.method == "POST":
            return self._handle_create_ssh_key(body or {})
        if path.startswith("/api/v1/ssh-keys/") and request.method == "DELETE":
            key_id = unquote(path[len("/api/v1/ssh-keys/") :])
            self.ssh_keys.pop(key_id, None)
            return httpx.Response(204)

        return self._error(404, "not_found", f"Unknown endpoint {request.method} {path}")

    def _handle_list_types(self, request: httpx.Request) -> httpx.Response:
        q = request.url.params
        gpu_type = q.get("gpu_type")
        region = q.get("region")
        raw_count = q.get("gpu_count")
        gpu_count: int | None = None
        if raw_count is not None:
            try:
                gpu_count = int(raw_count)
            except ValueError:
                return self._error(400, "bad_request", "gpu_count must be an integer")
            if gpu_count not in _ALLOWED_GPU_COUNTS:
                return self._error(400, "bad_request", f"Unsupported gpu_count: {gpu_count}")

        include_community = q.get("include_community") == "true"
        include_spot = q.get("include_spot") == "true"

        results = []
        for opt in self.catalog:
            if not include_community and opt.get("host_tier") == "community":
                continue
            if not include_spot and opt.get("capacity_tier") == "spot":
                continue
            if gpu_type and not gpu_type_answers(gpu_type, str(opt["gpu_type"])):
                continue
            if region and not region_matches(opt.get("region"), opt.get("location"), region):
                continue
            if gpu_count is not None and opt["gpu_count"] != gpu_count:
                continue
            results.append(dict(opt))
        return httpx.Response(200, json={"data": results})

    def _handle_list_instances(self, request: httpx.Request) -> httpx.Response:
        search = (request.url.params.get("search") or "").strip().lower()
        rows = []
        for inst in self.instances.values():
            if str(inst.get("status") or "").lower() in ("terminated", "error"):
                continue
            if search and search not in str(inst.get("name", "")).lower():
                continue
            rows.append(self._public_instance(inst))
        return httpx.Response(200, json={"data": rows})

    def _handle_create_instance(self, body: dict[str, Any]) -> httpx.Response:
        name = body.get("name")
        if not isinstance(name, str) or not name.strip():
            return self._error(400, "bad_request", "Missing required field: name")
        gpu_type = body.get("gpu_type")
        inst_type_id = body.get("instance_type_id")
        if not gpu_type and not inst_type_id:
            return self._error(400, "bad_request", "Provide gpu_type or instance_type_id")

        if "gpu_count" in body and body["gpu_count"] is not None:
            gc = body["gpu_count"]
            if isinstance(gc, bool) or not isinstance(gc, int) or gc <= 0:
                return self._error(422, "validation_error", "gpu_count must be a positive integer")
            if gc not in _ALLOWED_GPU_COUNTS:
                return self._error(400, "bad_request", f"Unsupported gpu_count: {gc}")

        if "max_runtime_minutes" in body and body["max_runtime_minutes"] is not None:
            mrm = body["max_runtime_minutes"]
            if not isinstance(mrm, int) or mrm < 5 or mrm > 10080:
                return self._error(422, "validation_error", "max_runtime_minutes out of range")
        if "idle_shutdown_minutes" in body and body["idle_shutdown_minutes"] is not None:
            ism = body["idle_shutdown_minutes"]
            if not isinstance(ism, int) or ism < 5 or ism > 1440:
                return self._error(422, "validation_error", "idle_shutdown_minutes out of range")
        if body.get("auto_stop_action") == "pause" and not body.get("storage_id"):
            return self._error(
                422, "validation_error", "auto_stop_action pause requires storage_id"
            )

        if "env_vars" in body and body["env_vars"] is not None:
            evs = body["env_vars"]
            if not isinstance(evs, list):
                return self._error(
                    422, "validation_error", "env_vars must be a list of {key, value}"
                )
            if len(evs) > 200:
                return self._error(422, "validation_error", "env_vars exceeds 200 variables")
            seen_keys: set[str] = set()
            total_env_bytes = 0
            for item in evs:
                if (
                    not isinstance(item, dict)
                    or not isinstance(item.get("key"), str)
                    or not isinstance(item.get("value"), str)
                ):
                    return self._error(422, "validation_error", "Invalid env_vars entry")
                key = item["key"]
                val = item["value"]
                if not _ENV_KEY_RE.fullmatch(key) or key.startswith("RUNCRATE_"):
                    return self._error(
                        422,
                        "validation_error",
                        f"Reserved or invalid env key: {key}",
                    )
                if key in seen_keys:
                    return self._error(422, "validation_error", f"Duplicate env key: {key}")
                seen_keys.add(key)
                val_bytes = len(val.encode("utf-8"))
                if "\x00" in val or val_bytes > 32768:
                    return self._error(422, "validation_error", f"Invalid env value for {key}")
                total_env_bytes += len(key.encode("utf-8")) + val_bytes
            if total_env_bytes > 65536:
                return self._error(422, "validation_error", "env_vars exceeds 65536 bytes")

        eea_only = body.get("eea_only") is True
        offer = None
        if inst_type_id:
            offer = next((o for o in self.catalog if o["id"] == inst_type_id), None)
            if offer is None:
                return self._error(400, "bad_request", f"Unknown instance_type_id: {inst_type_id}")
            if offer.get("term_only"):
                return self._error(
                    409,
                    "conflict",
                    "Offer requires prepaid term_months",
                    details={"reason": "term_required"},
                )
            if eea_only and not location_looks_eea(offer.get("location")):
                return self._error(
                    400,
                    "bad_request",
                    f'Instance type "{inst_type_id}" is outside the European Economic Area, '
                    "and eea_only is set.",
                )
        else:
            req_gc = body.get("gpu_count")
            req_region = body.get("region")
            inc_comm = body.get("include_community") is True
            inc_spot = body.get("include_spot") is True
            candidates = [
                o
                for o in self.catalog
                if gpu_type_answers(str(gpu_type), str(o["gpu_type"]))
                and not o.get("term_only")
                and (inc_comm or o.get("host_tier") != "community")
                and (inc_spot or o.get("capacity_tier") != "spot")
                and (req_gc is None or o["gpu_count"] == req_gc)
                and (
                    not req_region
                    or region_matches(o.get("region"), o.get("location"), str(req_region))
                )
                and (not eea_only or location_looks_eea(o.get("location")))
            ]
            if not candidates:
                return self._error(400, "bad_request", "No matching offer")
            candidates.sort(key=lambda o: o["hourly_rate"])
            offer = candidates[0]

        if offer["gpu_count"] == 0:
            if body.get("idle_shutdown_minutes") is not None:
                return self._error(
                    400,
                    "bad_request",
                    "idle_shutdown_minutes is not supported for CPU instances",
                )
            if str(body.get("template") or "") in _GPU_ONLY_TEMPLATES:
                return self._error(
                    400,
                    "bad_request",
                    f"Template {body.get('template')} requires a GPU instance",
                )

        live_rate = self.live_price_overrides.get(offer["id"], float(offer["hourly_rate"]))
        exp_rate = body.get("expected_hourly_rate")
        if exp_rate is not None:
            if (
                not isinstance(exp_rate, (int, float))
                or not math.isfinite(exp_rate)
                or exp_rate <= 0
            ):
                return self._error(422, "validation_error", "Invalid expected_hourly_rate")
            if price_rose_too_far(float(exp_rate), live_rate):
                return self._error(
                    409,
                    "conflict",
                    f"Live rate {live_rate} exceeds 2% above {exp_rate}",
                    details={
                        "reason": "price_changed",
                        "hourly_rate_usd": live_rate,
                        "expected_hourly_rate_usd": float(exp_rate),
                    },
                )

        inst_id = f"inst-{self._next_instance_seq:04d}"
        self._next_instance_seq += 1
        ip = f"203.0.113.{self._next_instance_seq}"
        port_mapped = bool(offer.get("port_mapped"))
        inst = {
            "id": inst_id,
            "name": name,
            "status": "deploying",
            "gpu_type": offer["gpu_type"],
            "gpu_count": offer["gpu_count"],
            "cpu_cores": offer["cpu_cores"],
            "memory": offer["memory_gb"],
            "storage": offer["storage_gb"],
            "region": offer["region"],
            "ip": None,
            "ssh_host": None,
            "ssh_port": 22022 if port_mapped else 22,
            "deployment_type": offer["deployment_type"],
            "cost_per_hour": live_rate,
            "created_at": f"2026-12-26T10:00:{self._next_instance_seq:02d}Z",
            "_target_ip": ip,
            "_target_ssh_host": "proxy.runcrate.test" if port_mapped else ip,
            "_launch_body": body,
        }
        self.instances[inst_id] = inst
        self._poll_counts[inst_id] = 0

        if self.fail_next_launch_with_502_after_creating:
            self.fail_next_launch_with_502_after_creating = False
            return httpx.Response(502, text="Bad Gateway")

        return httpx.Response(201, json={"data": self._public_instance(inst)})

    @staticmethod
    def _public_instance(inst: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in inst.items() if not k.startswith("_")}

    def _handle_instance_status(self, inst_id: str) -> httpx.Response:
        inst = self.instances.get(inst_id)
        if inst is None:
            return self._error(404, "not_found", "Instance not found")
        if self.fail_next_status_with_error:
            self.fail_next_status_with_error = False
            inst["status"] = "error"
            return httpx.Response(
                200,
                json={"data": {"id": inst_id, "status": "error", "ip": None}},
            )
        count = self._poll_counts.get(inst_id, 0) + 1
        self._poll_counts[inst_id] = count
        if inst["status"] == "deploying" and count >= self.status_polls_before_running:
            inst["status"] = "running"
            inst["ip"] = inst["_target_ip"]
            inst["ssh_host"] = inst["_target_ssh_host"]
        return httpx.Response(
            200,
            json={"data": {"id": inst_id, "status": inst["status"], "ip": inst["ip"]}},
        )

    def _handle_get_instance(self, inst_id: str) -> httpx.Response:
        inst = self.instances.get(inst_id)
        if inst is None:
            return self._error(404, "not_found", "Instance not found")
        return httpx.Response(200, json={"data": self._public_instance(inst)})

    def _handle_delete_instance(self, inst_id: str) -> httpx.Response:
        inst = self.instances.get(inst_id)
        if inst is None:
            return self._error(404, "not_found", "Instance not found")
        if self.return_202_on_delete:
            return httpx.Response(
                202,
                json={
                    "data": {
                        "id": inst_id,
                        "ended": False,
                        "code": "PAID_WINDOW",
                        "paid_until": "2026-12-26T11:00:00Z",
                        "ends_at": "2026-12-26T11:00:00Z",
                        "message": "Instance will terminate at the end of its minimum paid window.",
                    }
                },
            )
        inst["status"] = "terminated"
        return httpx.Response(204)

    @staticmethod
    def _public_ssh_key(row: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in row.items() if not k.startswith("_")}

    def _handle_create_ssh_key(self, body: dict[str, Any]) -> httpx.Response:
        pub = str(body.get("public_key") or "").strip()
        name = str(body.get("name") or "").strip()
        key_type = str(body.get("type") or "RSA")
        if not pub or not name:
            return self._error(400, "bad_request", "name and public_key required")
        fp = openssh_sha256_fingerprint(pub)
        for existing in self.ssh_keys.values():
            if existing["fingerprint"] == fp or existing["name"] == name:
                return self._error(409, "conflict", "SSH key already exists")
        key_id = f"key-{self._next_key_seq:04d}"
        self._next_key_seq += 1
        row = {
            "id": key_id,
            "name": name,
            "fingerprint": fp,
            "type": key_type,
            "createdAt": "2026-12-26T10:00:00Z",
            "lastUsed": None,
            "projectId": "proj-test",
            "_public_key": pub,
        }
        self.ssh_keys[key_id] = row
        return httpx.Response(201, json={"data": self._public_ssh_key(row)})
