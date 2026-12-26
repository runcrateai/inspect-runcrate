"""Async HTTP client and SSH key helpers for the Runcrate ``/api/v1`` API."""

from __future__ import annotations

import base64
import hashlib
import logging
import math
import os
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import anyio
import httpx
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from inspect_runcrate._version import __version__
from inspect_runcrate.config import (
    ALLOWED_GPU_COUNTS,
    DEFAULT_API_KEY_FILE,
    DEFAULT_API_URL,
    normalize_api_url,
    normalize_region,
)

logger = logging.getLogger(__name__)

API_KEY_DASHBOARD_URL = "https://www.runcrate.ai/dashboard/api-keys"
DEFAULT_MAX_RETRIES = 4
DEFAULT_RETRY_BACKOFF_SEC = 1.5
DEFAULT_MAX_RETRY_WAIT_SEC = 15.0

_AMBIGUOUS_GATEWAY_STATUSES: frozenset[int] = frozenset({502, 504})
_RETRYABLE_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504})
_IDEMPOTENT_METHODS: frozenset[str] = frozenset({"GET", "DELETE"})

_GPU_KEY_RE = re.compile(r"[^A-Z0-9]+")
_REGION_TOKEN_RE = re.compile(r"[a-z0-9]+")
_PAREN_CODE_RE = re.compile(r"\s*\([^)]*\)\s*$")
_TRAILING_ZONE_RE = re.compile(r"\s+\d+$")

# US postal state abbreviations guarded against colliding with country codes (for example "ca").
_US_STATE_CODES: frozenset[str] = frozenset(
    {
        "al",
        "ak",
        "az",
        "ar",
        "ca",
        "co",
        "ct",
        "de",
        "dc",
        "fl",
        "ga",
        "hi",
        "id",
        "il",
        "in",
        "ia",
        "ks",
        "ky",
        "la",
        "me",
        "md",
        "ma",
        "mi",
        "mn",
        "ms",
        "mo",
        "mt",
        "ne",
        "nv",
        "nh",
        "nj",
        "nm",
        "ny",
        "nc",
        "nd",
        "oh",
        "ok",
        "or",
        "pa",
        "ri",
        "sc",
        "sd",
        "tn",
        "tx",
        "ut",
        "vt",
        "va",
        "wa",
        "wv",
        "wi",
        "wy",
    }
)

# Matches Runcrate's GPU request matching rules:
# - plain H200 answers with both H200 (SXM) and H200_nvl
# - H200_sxm answers with H200 (SXM) only
_GPU_REQUEST_ANSWERS: dict[str, frozenset[str]] = {
    "H200": frozenset({"H200", "H200NVL"}),
    "H200SXM": frozenset({"H200"}),
}

# EEA member state country names for client-side catalog filtering when eea_only=True.
_EEA_COUNTRY_NAMES: frozenset[str] = frozenset(
    {
        "austria",
        "belgium",
        "bulgaria",
        "croatia",
        "cyprus",
        "czechia",
        "czech republic",
        "denmark",
        "estonia",
        "finland",
        "france",
        "germany",
        "greece",
        "hungary",
        "iceland",
        "ireland",
        "italy",
        "latvia",
        "liechtenstein",
        "lithuania",
        "luxembourg",
        "malta",
        "netherlands",
        "norway",
        "poland",
        "portugal",
        "romania",
        "slovakia",
        "slovenia",
        "spain",
        "sweden",
    }
)


def _gpu_key(gpu_type: str) -> str:
    return _GPU_KEY_RE.sub("", gpu_type.upper())


def gpu_type_answers(requested: str, offered: str) -> bool:
    """Return True if an offered Runcrate ``gpu_type`` satisfies *requested*."""
    wanted = _gpu_key(requested)
    offered_key = _gpu_key(offered)
    allowed = _GPU_REQUEST_ANSWERS.get(wanted)
    if allowed is not None:
        return offered_key in allowed
    return offered_key == wanted


def _fold_ascii(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn").lower()


def _region_tokens(text: str) -> list[str]:
    return _REGION_TOKEN_RE.findall(_fold_ascii(text))


def _normalize_country_tokens(tokens: list[str]) -> list[str]:
    """Normalize common country aliases (USA/United States -> us, UK/United Kingdom -> gb)."""
    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        if (
            i + 3 < n
            and tokens[i] == "united"
            and tokens[i + 1] == "states"
            and tokens[i + 2] == "of"
            and tokens[i + 3] == "america"
        ):
            out.append("us")
            i += 4
        elif i + 1 < n and tokens[i] == "united" and tokens[i + 1] == "states":
            out.append("us")
            i += 2
        elif i + 1 < n and tokens[i] == "united" and tokens[i + 1] == "kingdom":
            out.append("gb")
            i += 2
        elif tokens[i] == "usa":
            out.append("us")
            i += 1
        elif tokens[i] == "uk":
            out.append("gb")
            i += 1
        else:
            out.append(tokens[i])
            i += 1
    return out


def _contains_token_run(haystack: list[str], needle: list[str]) -> bool:
    if not needle:
        return True
    n = len(needle)
    for idx in range(len(haystack) - n + 1):
        if haystack[idx : idx + n] == needle:
            return True
    return False


def _location_us_state_guard(offer_location: str, needle: list[str]) -> bool:
    """Return True if *needle* mentions a US state code from *offer_location* without its city.

    Prevents country code queries such as ``ca`` (Canada) or ``de`` (Germany) from matching
    US locations like ``Los Angeles, CA, United States``.
    """
    parts = [part.strip() for part in offer_location.split(",") if part.strip()]
    if len(parts) < 3:
        return False
    country_norm = _normalize_country_tokens(_region_tokens(parts[-1]))
    if country_norm != ["us"]:
        return False
    state_tokens = _region_tokens(parts[-2])
    if len(state_tokens) != 1 or state_tokens[0] not in _US_STATE_CODES:
        return False
    state = state_tokens[0]
    city_tokens = _region_tokens(parts[0])
    if state in needle and not (city_tokens and _contains_token_run(needle, city_tokens)):
        return True
    return False


def region_matches(
    offer_region: str | None,
    offer_location: str | None,
    wanted: str | None,
) -> bool:
    """Match *wanted* against an offer's region code or location by consecutive tokens."""
    norm = normalize_region(wanted)
    if norm is None:
        return True
    raw_needle = _region_tokens(norm)
    if not raw_needle:
        return True
    norm_needle = _normalize_country_tokens(raw_needle)

    if offer_region:
        reg_raw = _region_tokens(offer_region)
        reg_norm = _normalize_country_tokens(reg_raw)
        if _contains_token_run(reg_raw, raw_needle) or _contains_token_run(reg_norm, norm_needle):
            return True
    if offer_location:
        if _location_us_state_guard(offer_location, raw_needle):
            return False
        loc_raw = _region_tokens(offer_location)
        loc_norm = _normalize_country_tokens(loc_raw)
        if _contains_token_run(loc_raw, raw_needle) or _contains_token_run(loc_norm, norm_needle):
            return True
    return False


def location_looks_eea(location: str | None) -> bool:
    """Return True if a Runcrate display location refers to an EEA member state."""
    if not location:
        return False
    tail = location.rsplit(",", 1)[-1].strip().lower()
    tail = _PAREN_CODE_RE.sub("", tail).strip()
    tail = _TRAILING_ZONE_RE.sub("", tail).strip()
    return tail in _EEA_COUNTRY_NAMES


def _ssh_key_type_from_public_key(public_key: str) -> str:
    """Derive Runcrate's SSH key ``type`` field from an OpenSSH public key line."""
    prefix = public_key.strip().split(maxsplit=1)[0].lower() if public_key.strip() else ""
    if "ed25519" in prefix:
        return "ED25519"
    if "ecdsa" in prefix:
        return "ECDSA"
    return "RSA"


class RuncrateAPIError(RuntimeError):
    """Structured error raised when a Runcrate ``/api/v1`` request fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        details: dict[str, Any] | None = None,
        retry_after: float | None = None,
        outcome_unknown: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.details = details or {}
        self.retry_after = retry_after
        self.outcome_unknown = outcome_unknown


def resolve_api_key(api_key_file: str = DEFAULT_API_KEY_FILE) -> str:
    """Resolve a Runcrate API key from ``RUNCRATE_API_KEY`` or a local key file."""
    env_key = os.environ.get("RUNCRATE_API_KEY", "").strip()
    if env_key:
        return env_key
    key_path = Path(api_key_file).expanduser()
    if key_path.is_file():
        file_key = key_path.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
        raise RuncrateAPIError(
            f"Runcrate API key file {key_path} is empty. Create a key at {API_KEY_DASHBOARD_URL}."
        )
    raise RuncrateAPIError(
        "Runcrate API key not found. Set RUNCRATE_API_KEY or write your key to "
        f"{api_key_file} (create a key at {API_KEY_DASHBOARD_URL})."
    )


def openssh_sha256_fingerprint(public_key: str) -> str:
    """Compute OpenSSH's unpadded ``SHA256:...`` public-key fingerprint."""
    parts = public_key.strip().split()
    if len(parts) < 2:
        raise ValueError("Invalid OpenSSH public key format; expected '<type> <base64> [comment]'.")
    try:
        blob = base64.b64decode(parts[1].encode("ascii"), validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 payload in OpenSSH public key.") from exc
    digest = base64.b64encode(hashlib.sha256(blob).digest()).decode("ascii").rstrip("=")
    return f"SHA256:{digest}"


def generate_ephemeral_ed25519_keypair(private_key_path: Path) -> str:
    """Generate a ``0600`` Ed25519 SSH keypair at *private_key_path* and return the public key."""
    private_key = ed25519.Ed25519PrivateKey.generate()
    private_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.OpenSSH,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_bytes = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.OpenSSH,
        format=serialization.PublicFormat.OpenSSH,
    )
    public_key = f"{public_bytes.decode('ascii')} inspect-runcrate"
    private_key_path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(private_key_path, flags, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, private_bytes)
    finally:
        os.close(fd)
    pub_path = Path(f"{private_key_path}.pub")
    pub_path.write_text(f"{public_key}\n", encoding="utf-8")
    return public_key


def load_public_key_for_private_key(
    private_key_path: Path,
    public_key_path: Path | None = None,
) -> str:
    """Read or derive the OpenSSH public key corresponding to *private_key_path*."""
    if public_key_path is not None:
        text = public_key_path.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"SSH public key file is empty: {public_key_path}")
        return text

    sibling_pub = Path(f"{private_key_path}.pub")
    if sibling_pub.is_file():
        text = sibling_pub.read_text(encoding="utf-8").strip()
        if text:
            return text

    key_bytes = private_key_path.read_bytes()
    private_key: Any
    try:
        private_key = serialization.load_ssh_private_key(key_bytes, password=None)
    except (ValueError, TypeError):
        try:
            private_key = serialization.load_pem_private_key(key_bytes, password=None)
        except Exception as exc:
            raise ValueError(
                f"Could not derive an OpenSSH public key from {private_key_path}; "
                "set ssh_public_key_path or place the matching .pub file alongside the private key."
            ) from exc

    try:
        pub_bytes: bytes = private_key.public_key().public_bytes(
            encoding=serialization.Encoding.OpenSSH,
            format=serialization.PublicFormat.OpenSSH,
        )
    except Exception as exc:
        raise ValueError(
            f"Unsupported SSH key type in {private_key_path}; set ssh_public_key_path."
        ) from exc
    return pub_bytes.decode("ascii")


def cap_expected_hourly_rate(
    max_hourly_rate: float,
    candidate_rate: float | None = None,
) -> float:
    """Compute ``expected_hourly_rate`` enforcing ``max_hourly_rate`` under Runcrate's 2% rule.

    Runcrate rejects a launch with HTTP 409 conflict (``price_changed``) when
    ``Math.round(live * 1e6) > Math.round(expected_hourly_rate * 1.02 * 1e6)``.
    Using 8-decimal precision computes the largest ``expected_hourly_rate`` whose
    +2% rounded ceiling equals ``max_hourly_rate`` without under-flooring unchanged offers.
    """
    max_micros = int(
        (Decimal(str(max_hourly_rate)) * Decimal(1_000_000)).to_integral_value(
            rounding=ROUND_HALF_UP
        )
    )
    cap_e8 = (max_micros * 10_000 + 4_999) // 102
    while cap_e8 > 1:
        allowed_micros = int(
            (Decimal(cap_e8) * Decimal("1.02") / Decimal(100)).to_integral_value(
                rounding=ROUND_HALF_UP
            )
        )
        if allowed_micros <= max_micros:
            break
        cap_e8 -= 1
    cap_rate = float(Decimal(max(cap_e8, 1)) / Decimal(100_000_000))
    if candidate_rate is not None and math.isfinite(candidate_rate) and candidate_rate > 0:
        return min(candidate_rate, cap_rate)
    return cap_rate


def _safe_path_segment(value: str, *, label: str) -> str:
    cleaned = value.strip()
    if (
        not cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned)
    ):
        raise ValueError(f"Invalid {label}: {value!r}")
    return quote(cleaned, safe="")


def _as_dict(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    return {str(k): v for k, v in value.items()}


def _as_str(value: object) -> str | None:
    if isinstance(value, str):
        s = value.strip()
        return s if s else None
    return None


def _as_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _as_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        if math.isfinite(num):
            return num
    return None


@dataclass(frozen=True)
class RuncrateOffer:
    """Normalized offer row returned by ``GET /api/v1/instances/types``."""

    id: str
    gpu_type: str
    gpu_count: int
    cpu_cores: int | None
    memory_gb: float | None
    storage_gb: float | None
    region: str | None
    location: str | None
    deployment_type: str | None
    host_tier: str | None
    capacity_tier: str | None
    term_only: bool
    port_mapped: bool
    minimum_billed_minutes: int
    hourly_rate: float


def parse_offer(raw: dict[str, Any]) -> RuncrateOffer | None:
    """Parse a raw ``GET /api/v1/instances/types`` item into a :class:`RuncrateOffer`."""
    offer_id = _as_str(raw.get("id"))
    gpu_type = _as_str(raw.get("gpu_type"))
    gpu_count = _as_int(raw.get("gpu_count"))
    hourly_rate = _as_float(raw.get("hourly_rate"))
    if (
        offer_id is None
        or gpu_type is None
        or gpu_count is None
        or gpu_count < 0
        or hourly_rate is None
        or hourly_rate <= 0
    ):
        return None
    min_billed = _as_int(raw.get("minimum_billed_minutes")) or 0
    return RuncrateOffer(
        id=offer_id,
        gpu_type=gpu_type,
        gpu_count=gpu_count,
        cpu_cores=_as_int(raw.get("cpu_cores")),
        memory_gb=_as_float(raw.get("memory_gb")),
        storage_gb=_as_float(raw.get("storage_gb")),
        region=_as_str(raw.get("region")),
        location=_as_str(raw.get("location")),
        deployment_type=_as_str(raw.get("deployment_type")),
        host_tier=_as_str(raw.get("host_tier")),
        capacity_tier=_as_str(raw.get("capacity_tier")),
        term_only=raw.get("term_only") is True,
        port_mapped=raw.get("port_mapped") is True,
        minimum_billed_minutes=max(min_billed, 0),
        hourly_rate=hourly_rate,
    )


def select_cheapest_offer(
    raw_offers: Sequence[dict[str, Any]],
    *,
    gpu_type: str | None = None,
    gpu_count: int | None = None,
    region: str | None = None,
    min_cpu_cores: int | None = None,
    min_memory_gb: int | None = None,
    min_storage_gb: int | None = None,
    max_hourly_rate: float | None = None,
    include_community: bool = False,
    include_spot: bool = False,
    allow_port_mapped: bool = False,
    allow_minimum_billed: bool = False,
    eea_only: bool = False,
) -> RuncrateOffer | None:
    """Filter live Runcrate offers to eligible on-demand instances and return the cheapest."""
    norm_region = normalize_region(region)
    eligible: list[RuncrateOffer] = []
    for raw in raw_offers:
        offer = parse_offer(raw)
        if offer is None:
            continue
        if offer.term_only:
            continue
        if not include_community and (offer.host_tier or "").lower() == "community":
            continue
        if not include_spot and (offer.capacity_tier or "").lower() == "spot":
            continue
        if not allow_port_mapped:
            if offer.port_mapped:
                continue
            if offer.deployment_type is not None and offer.deployment_type.lower() == "container":
                continue
        if not allow_minimum_billed and offer.minimum_billed_minutes > 0:
            continue
        if eea_only and not location_looks_eea(offer.location):
            continue
        if gpu_type is not None and not gpu_type_answers(gpu_type, offer.gpu_type):
            continue
        if gpu_count is not None:
            if gpu_count == 0:
                if offer.gpu_count != 0:
                    continue
            else:
                if offer.gpu_count != gpu_count or offer.gpu_type.upper() == "CPU":
                    continue
        if norm_region is not None and not region_matches(
            offer.region, offer.location, norm_region
        ):
            continue
        if min_cpu_cores is not None and (
            offer.cpu_cores is None or offer.cpu_cores < min_cpu_cores
        ):
            continue
        if min_memory_gb is not None and (
            offer.memory_gb is None or offer.memory_gb < min_memory_gb
        ):
            continue
        if min_storage_gb is not None and (
            offer.storage_gb is None or offer.storage_gb < min_storage_gb
        ):
            continue
        if max_hourly_rate is not None and offer.hourly_rate > max_hourly_rate:
            continue
        eligible.append(offer)

    if not eligible:
        return None
    eligible.sort(key=lambda item: (item.hourly_rate, item.id))
    return eligible[0]


def _parse_retry_after(header_val: str | None) -> float | None:
    if not header_val:
        return None
    stripped = header_val.strip()
    if not stripped:
        return None
    try:
        secs = float(stripped)
        return max(secs, 0.0) if math.isfinite(secs) else None
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(stripped)
        now = datetime.now(UTC)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return max((dt - now).total_seconds(), 0.0)
    except Exception:
        return None


class RuncrateClient:
    """Async REST client for the Runcrate ``/api/v1`` API."""

    def __init__(
        self,
        *,
        api_key: str,
        api_url: str | None = None,
        allow_insecure_http: bool = False,
        http_timeout_sec: float = 30.0,
        launch_timeout_sec: float = 125.0,
        status_timeout_sec: float = 65.0,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_sec: float = DEFAULT_RETRY_BACKOFF_SEC,
        max_retry_wait_sec: float = DEFAULT_MAX_RETRY_WAIT_SEC,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("Runcrate API key must not be empty.")
        self._api_url = normalize_api_url(
            api_url or DEFAULT_API_URL,
            allow_insecure_http=allow_insecure_http,
        )
        self._http_timeout = http_timeout_sec
        self._launch_timeout = launch_timeout_sec
        self._status_timeout = status_timeout_sec
        self._max_retries = max(max_retries, 0)
        self._retry_backoff = max(retry_backoff_sec, 0.0)
        self._max_retry_wait = max(max_retry_wait_sec, 0.0)
        self._http = httpx.AsyncClient(
            base_url=self._api_url,
            headers={
                "Authorization": f"Bearer {api_key.strip()}",
                "Accept": "application/json",
                "User-Agent": f"inspect-runcrate/{__version__}",
            },
            timeout=httpx.Timeout(http_timeout_sec),
            follow_redirects=False,
            transport=transport,
        )

    @property
    def api_url(self) -> str:
        """Normalized ``/api/v1`` base URL."""
        return self._api_url

    async def aclose(self) -> None:
        """Close the underlying HTTP connection pool."""
        await self._http.aclose()

    async def __aenter__(self) -> RuncrateClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    @staticmethod
    def _parse_error(response: httpx.Response) -> tuple[str | None, str, dict[str, Any]]:
        code: str | None = None
        message: str | None = None
        details: dict[str, Any] = {}
        try:
            payload = response.json()
        except ValueError:
            payload = None
        parsed = _as_dict(payload)
        if parsed is not None:
            err_obj = _as_dict(parsed.get("error"))
            if err_obj is not None:
                code = _as_str(err_obj.get("code"))
                message = _as_str(err_obj.get("message"))
                raw_details = _as_dict(err_obj.get("details"))
                if raw_details is not None:
                    details = raw_details
            else:
                code = _as_str(parsed.get("code"))
                message = _as_str(parsed.get("message")) or _as_str(parsed.get("error"))
        if message is None:
            text = response.text.strip()
            message = text[:300] if text else (response.reason_phrase or "HTTP error")
        return code, message, details

    @staticmethod
    def _unwrap_data(payload: object) -> object:
        parsed = _as_dict(payload)
        if parsed is not None and "data" in parsed:
            return parsed["data"]
        return payload

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        timeout_sec: float | None = None,
        allowed_statuses: frozenset[int] = frozenset({200, 201}),
    ) -> httpx.Response:
        upper_method = method.upper()
        can_retry_transport = upper_method in _IDEMPOTENT_METHODS
        timeout = httpx.Timeout(timeout_sec if timeout_sec is not None else self._http_timeout)

        attempt = 0
        while True:
            try:
                response = await self._http.request(
                    upper_method,
                    path,
                    params=params,
                    json=json_body,
                    timeout=timeout,
                )
            except httpx.RequestError as exc:
                if can_retry_transport and attempt < self._max_retries:
                    delay = min(self._retry_backoff * (2**attempt), self._max_retry_wait)
                    attempt += 1
                    await anyio.sleep(delay)
                    continue
                raise RuncrateAPIError(
                    f"Runcrate API request {upper_method} {path} failed: {exc}",
                    status_code=None,
                    outcome_unknown=True,
                ) from exc

            if 300 <= response.status_code < 400:
                raise RuncrateAPIError(
                    f"Runcrate API returned unexpected redirect ({response.status_code}) "
                    f"for {upper_method} {path}.",
                    status_code=response.status_code,
                    outcome_unknown=False,
                )

            if response.status_code in allowed_statuses:
                return response

            retry_after = _parse_retry_after(response.headers.get("Retry-After"))
            code, message, details = self._parse_error(response)

            should_retry = False
            if response.status_code == 429:
                # Retry bounded 429s on idempotent reads/deletes only when Retry-After fits.
                if (
                    can_retry_transport
                    and attempt < self._max_retries
                    and (retry_after is None or retry_after <= self._max_retry_wait)
                ):
                    should_retry = True
            elif response.status_code in _RETRYABLE_STATUSES:
                if (
                    can_retry_transport
                    and attempt < self._max_retries
                    and (retry_after is None or retry_after <= self._max_retry_wait)
                ):
                    should_retry = True

            if should_retry:
                delay = (
                    retry_after
                    if retry_after is not None
                    else min(self._retry_backoff * (2**attempt), self._max_retry_wait)
                )
                attempt += 1
                await anyio.sleep(delay)
                continue

            outcome_unknown = response.status_code in _AMBIGUOUS_GATEWAY_STATUSES and code is None
            code_suffix = f" [{code}]" if code is not None else ""
            raise RuncrateAPIError(
                f"Runcrate API {upper_method} {path} failed with HTTP {response.status_code}"
                f"{code_suffix}: {message}",
                status_code=response.status_code,
                code=code,
                details=details,
                retry_after=retry_after,
                outcome_unknown=outcome_unknown,
            )

    def _decode_json(self, response: httpx.Response, *, context: str) -> object:
        try:
            return response.json()
        except ValueError as exc:
            raise RuncrateAPIError(
                f"Runcrate API returned invalid JSON for {context}.",
                status_code=response.status_code,
            ) from exc

    async def list_instance_types(
        self,
        *,
        gpu_type: str | None = None,
        gpu_count: int | None = None,
        region: str | None = None,
        include_community: bool = False,
        include_spot: bool = False,
    ) -> list[dict[str, Any]]:
        """List available on-demand GPU/CPU instance types from ``GET /api/v1/instances/types``."""
        params: dict[str, str] = {}
        if gpu_type is not None and gpu_type.strip():
            params["gpu_type"] = gpu_type.strip()
        if gpu_count is not None and gpu_count != 0:
            if gpu_count not in ALLOWED_GPU_COUNTS:
                raise ValueError(
                    f"Runcrate supports gpu_count in {sorted(ALLOWED_GPU_COUNTS)}; got {gpu_count}."
                )
            params["gpu_count"] = str(gpu_count)
        norm_region = normalize_region(region)
        if norm_region is not None:
            params["region"] = norm_region
        if include_community:
            params["include_community"] = "true"
        if include_spot:
            params["include_spot"] = "true"

        response = await self._request(
            "GET",
            "/instances/types",
            params=params or None,
            allowed_statuses=frozenset({200}),
        )
        data = self._unwrap_data(self._decode_json(response, context="GET /instances/types"))
        if not isinstance(data, list):
            raise RuncrateAPIError(
                "Runcrate GET /instances/types returned a non-list payload.",
                status_code=response.status_code,
            )
        return [item for raw in data if (item := _as_dict(raw)) is not None]

    async def list_instances(self, *, search: str | None = None) -> list[dict[str, Any]]:
        """List workspace instances via ``GET /api/v1/instances``."""
        params = {"search": search.strip()} if search and search.strip() else None
        response = await self._request(
            "GET",
            "/instances",
            params=params,
            allowed_statuses=frozenset({200}),
        )
        data = self._unwrap_data(self._decode_json(response, context="GET /instances"))
        if not isinstance(data, list):
            raise RuncrateAPIError(
                "Runcrate GET /instances returned a non-list payload.",
                status_code=response.status_code,
            )
        return [item for raw in data if (item := _as_dict(raw)) is not None]

    async def create_instance(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Launch an instance via ``POST /api/v1/instances`` with ambiguous-outcome recovery."""
        try:
            response = await self._request(
                "POST",
                "/instances",
                json_body=payload,
                timeout_sec=self._launch_timeout,
                allowed_statuses=frozenset({200, 201}),
            )
        except RuncrateAPIError as exc:
            if not exc.outcome_unknown:
                raise
            unique_name = _as_str(payload.get("name"))
            if unique_name is None:
                raise
            logger.debug(
                "POST /instances returned ambiguous outcome; checking for existing instance %r",
                unique_name,
            )
            recovered = await self._recover_instance_by_name(unique_name)
            if recovered is not None:
                return recovered
            raise

        data = _as_dict(self._unwrap_data(self._decode_json(response, context="POST /instances")))
        if data is None or _as_str(data.get("id")) is None:
            raise RuncrateAPIError(
                "Runcrate POST /instances did not return an instance ID.",
                status_code=response.status_code,
            )
        return data

    async def _recover_instance_by_name(self, name: str) -> dict[str, Any] | None:
        try:
            instances = await self.list_instances(search=name)
        except RuncrateAPIError:
            return None
        matches = [
            inst
            for inst in instances
            if _as_str(inst.get("name")) == name
            and _as_str(inst.get("id")) is not None
            and (_as_str(inst.get("status")) or "").lower() != "terminated"
        ]
        if not matches:
            return None
        matches.sort(key=lambda inst: _as_str(inst.get("created_at")) or "", reverse=True)
        return matches[0]

    async def get_instance(self, instance_id: str) -> dict[str, Any]:
        """Fetch full instance metadata via ``GET /api/v1/instances/{id}``."""
        seg = _safe_path_segment(instance_id, label="instance_id")
        response = await self._request(
            "GET",
            f"/instances/{seg}",
            allowed_statuses=frozenset({200}),
        )
        data = _as_dict(
            self._unwrap_data(self._decode_json(response, context=f"GET /instances/{seg}"))
        )
        if data is None:
            raise RuncrateAPIError(
                f"Runcrate GET /instances/{instance_id} returned a non-object payload.",
                status_code=response.status_code,
            )
        return data

    async def get_instance_status(self, instance_id: str) -> dict[str, Any]:
        """Poll live provider status via ``GET /api/v1/instances/{id}/status``."""
        seg = _safe_path_segment(instance_id, label="instance_id")
        response = await self._request(
            "GET",
            f"/instances/{seg}/status",
            timeout_sec=self._status_timeout,
            allowed_statuses=frozenset({200}),
        )
        data = _as_dict(
            self._unwrap_data(self._decode_json(response, context=f"GET /instances/{seg}/status"))
        )
        if data is None:
            raise RuncrateAPIError(
                f"Runcrate GET /instances/{instance_id}/status returned a non-object payload.",
                status_code=response.status_code,
            )
        return data

    async def delete_instance(self, instance_id: str) -> tuple[int, dict[str, Any] | None]:
        """Terminate an instance via ``DELETE /api/v1/instances/{id}``.

        Returns ``(status_code, data)``. Handles ``200``, ``202`` (deferred minimum paid
        window), ``204``, and ``404`` (already gone) cleanly.
        """
        seg = _safe_path_segment(instance_id, label="instance_id")
        response = await self._request(
            "DELETE",
            f"/instances/{seg}",
            timeout_sec=self._launch_timeout,
            allowed_statuses=frozenset({200, 202, 204, 404}),
        )
        if response.status_code in (200, 202) and response.content:
            try:
                parsed = _as_dict(self._unwrap_data(response.json()))
            except ValueError:
                parsed = None
            return response.status_code, parsed
        return response.status_code, None

    async def list_ssh_keys(self) -> list[dict[str, Any]]:
        """List registered workspace SSH keys via ``GET /api/v1/ssh-keys``."""
        response = await self._request(
            "GET",
            "/ssh-keys",
            allowed_statuses=frozenset({200}),
        )
        data = self._unwrap_data(self._decode_json(response, context="GET /ssh-keys"))
        if not isinstance(data, list):
            raise RuncrateAPIError(
                "Runcrate GET /ssh-keys returned a non-list payload.",
                status_code=response.status_code,
            )
        return [item for raw in data if (item := _as_dict(raw)) is not None]

    async def create_ssh_key(self, *, name: str, public_key: str) -> tuple[str, bool]:
        """Upload an SSH public key, reusing an existing key by SHA256 fingerprint on 409."""
        cleaned_key = public_key.strip()
        key_type = _ssh_key_type_from_public_key(cleaned_key)
        try:
            response = await self._request(
                "POST",
                "/ssh-keys",
                json_body={"name": name, "public_key": cleaned_key, "type": key_type},
                allowed_statuses=frozenset({200, 201}),
            )
        except RuncrateAPIError as exc:
            if exc.status_code != 409:
                raise
            expected_fp = openssh_sha256_fingerprint(cleaned_key)
            existing = await self.list_ssh_keys()
            for entry in existing:
                entry_fp = _as_str(entry.get("fingerprint"))
                entry_id = _as_str(entry.get("id"))
                if (
                    entry_fp is not None
                    and entry_id is not None
                    and entry_fp.rstrip("=") == expected_fp
                ):
                    return entry_id, False
            raise RuncrateAPIError(
                "Runcrate POST /ssh-keys returned 409 conflict, but no existing key matched "
                f"fingerprint {expected_fp}.",
                status_code=409,
                code=exc.code,
            ) from exc

        data = _as_dict(self._unwrap_data(self._decode_json(response, context="POST /ssh-keys")))
        key_id = _as_str(data.get("id")) if data is not None else None
        if key_id is None:
            raise RuncrateAPIError(
                "Runcrate POST /ssh-keys did not return an SSH key ID.",
                status_code=response.status_code,
            )
        return key_id, True

    async def delete_ssh_key(self, key_id: str) -> None:
        """Delete a workspace SSH key via ``DELETE /api/v1/ssh-keys/{id}``."""
        seg = _safe_path_segment(key_id, label="ssh_key_id")
        await self._request(
            "DELETE",
            f"/ssh-keys/{seg}",
            allowed_statuses=frozenset({200, 204, 404}),
        )
