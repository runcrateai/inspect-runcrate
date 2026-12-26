"""Unit tests for RuncrateClient, offer selection, pricing, retries, and SSH key helpers."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from inspect_runcrate.client import (
    RuncrateAPIError,
    RuncrateClient,
    cap_expected_hourly_rate,
    generate_ephemeral_ed25519_keypair,
    load_public_key_for_private_key,
    openssh_sha256_fingerprint,
    region_matches,
    resolve_api_key,
    select_cheapest_offer,
)
from tests.fake_runcrate_server import FakeRuncrateServer, default_catalog, price_rose_too_far


def test_select_cheapest_offer_filters_defaults_and_opt_ins() -> None:
    offers = default_catalog()

    # Default H100 x1 excludes term-only, port-mapped, community, spot, and min-billed offers.
    chosen = select_cheapest_offer(offers, gpu_type="H100", gpu_count=1)
    assert chosen is not None
    assert chosen.id == "h100-dc-us-east-1x-cheap"

    # Region prefix / place matching selects EU offer (de/fra -> de/fra/2, Frankfurt -> Germany).
    eu_prefix = select_cheapest_offer(offers, gpu_type="H100", gpu_count=1, region="de/fra")
    assert eu_prefix is not None
    assert eu_prefix.id == "h100-dc-de-fra-1x"
    eu_city = select_cheapest_offer(offers, gpu_type="H100", gpu_count=1, region="Frankfurt")
    assert eu_city is not None
    assert eu_city.id == "h100-dc-de-fra-1x"

    # eea_only filters out US offers even without an explicit region.
    eea = select_cheapest_offer(offers, gpu_type="H100", gpu_count=1, eea_only=True)
    assert eea is not None
    assert eea.id == "h100-dc-de-fra-1x"

    # Plain H200 matches both H200_nvl and H200 (cheapest wins), while H200_sxm selects SXM only.
    h200_any = select_cheapest_offer(offers, gpu_type="H200", gpu_count=1)
    assert h200_any is not None and h200_any.id == "h200-nvl-dc-us-east-1x"
    h200_sxm = select_cheapest_offer(offers, gpu_type="H200_sxm", gpu_count=1)
    assert h200_sxm is not None and h200_sxm.id == "h200-sxm-dc-us-east-1x"

    # Resource floor picks the 24-core offer.
    big = select_cheapest_offer(offers, gpu_type="H100", gpu_count=1, min_cpu_cores=20)
    assert big is not None
    assert big.id == "h100-dc-us-east-1x-expensive"

    # Price cap rejects offers above ceiling.
    assert select_cheapest_offer(offers, gpu_type="H100", gpu_count=1, max_hourly_rate=2.0) is None

    # Opt-in flags enable minimum-billed, port-mapped, community, and spot offers.
    min_b = select_cheapest_offer(offers, gpu_type="H100", gpu_count=1, allow_minimum_billed=True)
    assert min_b is not None and min_b.id == "h100-min-billed-1x"

    pm = select_cheapest_offer(offers, gpu_type="H100", gpu_count=1, allow_port_mapped=True)
    assert pm is not None and pm.id == "h100-port-mapped-1x"

    comm = select_cheapest_offer(offers, gpu_type="H100", gpu_count=1, include_community=True)
    assert comm is not None and comm.id == "h100-community-1x"

    spot = select_cheapest_offer(offers, gpu_type="H100", gpu_count=1, include_spot=True)
    assert spot is not None and spot.id == "h100-spot-1x"

    # Dedicated baremetal hosts (port_mapped=False) are eligible by default.
    bm = select_cheapest_offer(offers, gpu_type="H100", gpu_count=8)
    assert bm is not None and bm.id == "h100-bm-us-east-8x"

    # CPU (gpu_count=0) selects the CPU VM cleanly.
    cpu = select_cheapest_offer(offers, gpu_type="CPU", gpu_count=0)
    assert cpu is not None and cpu.id == "cpu-dc-us-east-4c"


def test_region_matches_diacritics_country_aliases_and_us_state_guard() -> None:
    # US state guard prevents 'ca' (Canada) from matching California.
    assert not region_matches("us-west-1", "Los Angeles, CA, United States", "ca")
    assert region_matches("us-west-1", "Los Angeles, CA, United States", "Los Angeles, CA")
    assert region_matches("ca-east-1", "Montreal, Canada", "ca")

    # Country aliases (USA/United States/United States of America -> us, UK/United Kingdom -> gb).
    assert region_matches("us-east-1", "US East 1", "USA")
    assert region_matches("us-east-1", "US East 1", "United States")
    assert region_matches("us-east-1", "US East 1", "United States of America")
    assert region_matches("gb/lhr/1", "London, United Kingdom", "UK")
    assert region_matches("gb/lhr/1", "London", "United Kingdom")

    # Diacritic folding matches accented Nordic/European cities.
    assert region_matches("is-north-1", "Blönduós, Iceland", "Blonduos")
    assert region_matches("pl-gdansk-1", "Gdańsk, Poland", "Gdansk")
    assert region_matches("is-west-1", "Reykjavík, Iceland", "Reykjavik")


def test_cap_expected_hourly_rate_respects_two_percent_tolerance() -> None:
    for rate in (0.12, 1.50, 2.00, 2.10, 3.50, 9.99):
        capped = cap_expected_hourly_rate(rate, candidate_rate=rate)
        # Unchanged offer equal to max_hourly_rate MUST NOT be rejected as price_changed.
        assert not price_rose_too_far(capped, rate), (rate, capped)
        # Any increase even by $0.000001 above max_hourly_rate MUST be rejected.
        assert price_rose_too_far(capped, round(rate + 0.000001, 6)), (rate, capped)
    assert cap_expected_hourly_rate(3.00, candidate_rate=2.10) == 2.10


def test_ephemeral_keypair_and_fingerprint(tmp_path: Path) -> None:
    priv = tmp_path / "id_ed25519"
    pub = generate_ephemeral_ed25519_keypair(priv)
    assert (priv.stat().st_mode & 0o777) == 0o600
    assert pub.startswith("ssh-ed25519 ")
    fp = openssh_sha256_fingerprint(pub)
    assert fp.startswith("SHA256:")
    assert not fp.endswith("=")
    assert load_public_key_for_private_key(priv) == pub

    # Derivation works even without sibling .pub file.
    Path(f"{priv}.pub").unlink()
    derived = load_public_key_for_private_key(priv)
    assert openssh_sha256_fingerprint(derived) == fp


def test_resolve_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RUNCRATE_API_KEY", raising=False)
    kf = tmp_path / "api_key"
    kf.write_text("rc_live_from_file\n", encoding="utf-8")
    assert resolve_api_key(str(kf)) == "rc_live_from_file"

    monkeypatch.setenv("RUNCRATE_API_KEY", "rc_live_from_env")
    assert resolve_api_key(str(kf)) == "rc_live_from_env"

    monkeypatch.delenv("RUNCRATE_API_KEY", raising=False)
    with pytest.raises(RuncrateAPIError, match="not found"):
        resolve_api_key(str(tmp_path / "missing"))


async def test_client_ssh_key_409_reuses_existing_fingerprint(tmp_path: Path) -> None:
    server = FakeRuncrateServer()
    priv = tmp_path / "id_ed25519"
    pub = generate_ephemeral_ed25519_keypair(priv)

    async with RuncrateClient(
        api_key=server.api_key,
        api_url="https://www.runcrate.ai/api/v1",
        transport=server.transport(),
    ) as client:
        key_id_1, created_1 = await client.create_ssh_key(name="k1", public_key=pub)
        assert created_1 is True
        assert server.ssh_keys[key_id_1]["type"] == "ED25519"
        key_id_2, created_2 = await client.create_ssh_key(name="k2", public_key=pub)
        assert created_2 is False
        assert key_id_2 == key_id_1


async def test_client_recovers_ambiguous_502_launch_without_duplicate() -> None:
    server = FakeRuncrateServer(fail_next_launch_with_502_after_creating=True)
    async with RuncrateClient(
        api_key=server.api_key,
        api_url="https://www.runcrate.ai/api/v1",
        transport=server.transport(),
    ) as client:
        inst = await client.create_instance(
            {
                "name": "inspect-recover-test-1234",
                "instance_type_id": "h100-dc-us-east-1x-cheap",
                "gpu_type": "H100",
                "gpu_count": 1,
            }
        )
        assert inst["name"] == "inspect-recover-test-1234"
        assert len(server.instances) == 1
        post_calls = [
            r for r in server.requests_log if r[0] == "POST" and r[1] == "/api/v1/instances"
        ]
        assert len(post_calls) == 1


async def test_client_retries_idempotent_get_and_fails_fast_on_large_retry_after() -> None:
    server = FakeRuncrateServer(
        transient_get_failures={
            "/api/v1/instances": [(429, {"Retry-After": "0"}), (503, {})],
        }
    )
    async with RuncrateClient(
        api_key=server.api_key,
        api_url="https://www.runcrate.ai/api/v1",
        retry_backoff_sec=0.01,
        max_retry_wait_sec=1.0,
        transport=server.transport(),
    ) as client:
        rows = await client.list_instances()
        assert rows == []

    server.transient_get_failures["/api/v1/instances"] = [(429, {"Retry-After": "120"})]
    async with RuncrateClient(
        api_key=server.api_key,
        api_url="https://www.runcrate.ai/api/v1",
        retry_backoff_sec=0.01,
        max_retry_wait_sec=1.0,
        transport=server.transport(),
    ) as client:
        with pytest.raises(RuncrateAPIError) as exc_info:
            await client.list_instances()
        assert exc_info.value.status_code == 429
        assert exc_info.value.retry_after == 120.0


async def test_client_rejects_redirects_and_path_traversal() -> None:
    def redirect_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "https://evil.example/api"})

    async with RuncrateClient(
        api_key="rc_test",
        api_url="https://www.runcrate.ai/api/v1",
        transport=httpx.MockTransport(redirect_handler),
    ) as client:
        with pytest.raises(RuncrateAPIError, match="unexpected redirect"):
            await client.list_instances()

        with pytest.raises(ValueError, match="Invalid instance_id"):
            await client.get_instance("../other")


async def test_client_cpu_list_omits_gpu_count_zero() -> None:
    server = FakeRuncrateServer()
    async with RuncrateClient(
        api_key=server.api_key,
        api_url="https://www.runcrate.ai/api/v1",
        transport=server.transport(),
    ) as client:
        offers = await client.list_instance_types(gpu_type="CPU", gpu_count=0)
        assert len(offers) == 1
        assert offers[0]["id"] == "cpu-dc-us-east-4c"
