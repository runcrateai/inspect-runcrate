"""Conformance tests for RemoteSSHTransport and REMOTE_RUNNER_SCRIPT."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from inspect_ai.util import (
    OutputLimitExceededError,
    SandboxTimeoutError,
    SandboxUnavailableError,
    SandboxUserUnsupportedError,
)
from inspect_ai.util._sandbox.limits import (
    override_max_exec_output_size,
    override_max_read_file_size,
)

from inspect_runcrate.config import RuncrateSandboxConfig
from inspect_runcrate.remote import (
    _MAX_CONTROL_PATH_BYTES,
    REMOTE_RUNNER_SCRIPT,
    RUNCRATE_READY_CHECK_CMD,
    RawTransportResult,
    RemoteSSHTransport,
    _create_short_control_dir,
    _encode_frame,
)
from inspect_runcrate.sandbox import RuncrateSandboxEnvironment


async def _local_framed_runner(
    framed_stdin: bytes,
    transport_timeout_sec: float | None,
) -> RawTransportResult:
    """Execute REMOTE_RUNNER_SCRIPT locally to exercise the framed wire protocol end-to-end."""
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
def local_sandbox(tmp_path: Path) -> RuncrateSandboxEnvironment:
    work_dir = tmp_path / "workspace"
    work_dir.mkdir()
    cfg = RuncrateSandboxConfig(working_dir=str(work_dir))
    transport = RemoteSSHTransport(
        host="203.0.113.10",
        port=22,
        user="root",
        working_dir=str(work_dir),
        use_control_master=False,
        framed_runner=_local_framed_runner,
    )
    return RuncrateSandboxEnvironment(
        instance_id="inst-local-test",
        transport=transport,
        config=cfg,
    )


async def test_read_write_text_utf8_binary_and_crlf(
    local_sandbox: RuncrateSandboxEnvironment,
) -> None:
    expected_utf = "line1\r\nline2\n✨🚀"
    await local_sandbox.write_file("nested/dir/hello.txt", expected_utf)
    assert await local_sandbox.read_file("nested/dir/hello.txt", text=True) == expected_utf

    raw_bytes = b"\x00\xff\xc3\x28\r\nraw"
    await local_sandbox.write_file("bin.dat", raw_bytes)
    assert await local_sandbox.read_file("bin.dat", text=False) == raw_bytes

    with pytest.raises(UnicodeDecodeError):
        await local_sandbox.read_file("bin.dat", text=True)


async def test_file_errors_and_read_limit(
    local_sandbox: RuncrateSandboxEnvironment,
) -> None:
    with pytest.raises(FileNotFoundError):
        await local_sandbox.read_file("does_not_exist.txt")

    await local_sandbox.exec(["mkdir", "adir"])
    with pytest.raises(IsADirectoryError):
        await local_sandbox.read_file("adir")
    with pytest.raises(IsADirectoryError):
        await local_sandbox.write_file("adir", "nope")

    await local_sandbox.write_file("big.bin", b"A" * 2048)
    with override_max_read_file_size(1024):
        with pytest.raises(OutputLimitExceededError):
            await local_sandbox.read_file("big.bin", text=False)


async def test_exec_input_binary_shell_special_and_eof(
    local_sandbox: RuncrateSandboxEnvironment,
) -> None:
    # Special characters round-trip verbatim without shell interpretation.
    special = "$HOME `id` $(uname) 'single' \"double\" \\backslash\nline2"
    res = await local_sandbox.exec(["cat"], input=special)
    assert res.success
    assert res.stdout == special

    # Empty string is non-None and closes stdin cleanly.
    empty = await local_sandbox.exec(["cat"], input="")
    assert empty.success and empty.stdout == ""

    # Binary stdin including NULs and invalid UTF-8 round-trips to file cleanly.
    payload = b"\x00\x01\xc3\x28\xffhello\r\n"
    w = await local_sandbox.exec(["sh", "-c", "cat > stdin_bin.dat"], input=payload)
    assert w.success
    assert await local_sandbox.read_file("stdin_bin.dat", text=False) == payload

    # input=None provides immediate EOF without hanging.
    eof_res = await local_sandbox.exec(["cat"], timeout=5)
    assert eof_res.success and eof_res.stdout == ""


async def test_exec_large_argv_and_front_truncation(
    local_sandbox: RuncrateSandboxEnvironment,
) -> None:
    chunk = "x" * 16384
    args = [chunk] * 16  # 256 KiB argv over framed JSON stdin
    res = await local_sandbox.exec(["printf", "%s", *args])
    assert res.success
    assert res.stdout == chunk * 16

    # Output above MAX_EXEC_OUTPUT_SIZE is front-truncated (trailing bytes kept).
    with override_max_exec_output_size(100):
        out_res = await local_sandbox.exec(
            [sys.executable, "-c", "print('A' * 300 + 'TAIL_END', end='')"]
        )
    assert out_res.success
    assert len(out_res.stdout.encode("utf-8")) == 100
    assert out_res.stdout.endswith("TAIL_END")

    # Multi-byte UTF-8 front truncation must stay <= MAX_EXEC_OUTPUT_SIZE after decode.
    with override_max_exec_output_size(100):
        utf_res = await local_sandbox.exec([sys.executable, "-c", "print('😀' * 40 + 'Z', end='')"])
    assert utf_res.success
    assert len(utf_res.stdout.encode("utf-8")) <= 100
    assert utf_res.stdout.endswith("Z")


async def test_exec_loads_runcrate_secrets_env_with_override_precedence(
    tmp_path: Path,
) -> None:
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    secrets_path = tmp_path / "secrets.env"
    secrets_path.write_text(
        "# keys: MY_SECRET QUOTED MULTILINE OVERRIDE_ME\n"
        "export MY_SECRET='val_from_boot'\n"
        "export QUOTED='don'\\''t expand $HOME'\n"
        "export MULTILINE='line1\nline2'\n"
        "export OVERRIDE_ME='boot_val'\n"
        "# end\n",
        encoding="utf-8",
    )
    os.chmod(secrets_path, 0o600)

    transport = RemoteSSHTransport(
        host="203.0.113.15",
        working_dir=str(work_dir),
        use_control_master=False,
        framed_runner=_local_framed_runner,
        secrets_file=str(secrets_path),
    )
    res = await transport.exec(
        [
            sys.executable,
            "-c",
            (
                "import json, os; "
                "print(json.dumps({k: os.environ.get(k) for k in "
                "('MY_SECRET', 'QUOTED', 'MULTILINE', 'OVERRIDE_ME')}))"
            ),
        ],
        env={"OVERRIDE_ME": "call_val"},
    )
    assert res.success
    import json

    parsed = json.loads(res.stdout)
    assert parsed == {
        "MY_SECRET": "val_from_boot",
        "QUOTED": "don't expand $HOME",
        "MULTILINE": "line1\nline2",
        "OVERRIDE_ME": "call_val",
    }


async def test_retry_preserves_explicit_timeout_and_rejects_bool_port(tmp_path: Path) -> None:
    seen_timeouts: list[float | None] = []

    async def flaky_long(framed: bytes, timeout: float | None) -> RawTransportResult:
        seen_timeouts.append(timeout)
        if len(seen_timeouts) == 1:
            raise SandboxTimeoutError("no response", reason="no_response")
        return await _local_framed_runner(framed, timeout)

    transport = RemoteSSHTransport(
        host="203.0.113.16",
        working_dir=str(tmp_path),
        use_control_master=False,
        framed_runner=flaky_long,
    )
    res = await transport.exec(["echo", "ok"], timeout=300, timeout_retry=True)
    assert res.success
    assert seen_timeouts == [330.0, 330.0]

    with pytest.raises(ValueError, match="Invalid SSH port"):
        RemoteSSHTransport(host="203.0.113.16", port=True)  # type: ignore[arg-type]


async def test_runcrate_ready_check_covers_native_vm_and_container_topologies(
    tmp_path: Path,
) -> None:
    # Verify RUNCRATE_READY_CHECK_CMD gates non-container VMs on /var/lib/runcrate/setup-complete
    # even when /etc/systemd/system/runcrate-launch.service does not exist.
    assert "elif [ ! -f /.dockerenv ]; then" in RUNCRATE_READY_CHECK_CMD
    assert "[ -f /var/lib/runcrate/setup-complete ]" in RUNCRATE_READY_CHECK_CMD
    proc = await asyncio.create_subprocess_exec(
        "/bin/sh",
        "-n",
        "-c",
        RUNCRATE_READY_CHECK_CMD,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, err = await proc.communicate()
    assert proc.returncode == 0, err.decode("utf-8", errors="replace")

    # Simulate native VM (no runcrate-launch.service, no /.dockerenv) via path substitution.
    fake_root = tmp_path / "root"
    (fake_root / "var/lib/runcrate").mkdir(parents=True)
    (fake_root / "etc/systemd/system").mkdir(parents=True)
    patched = (
        RUNCRATE_READY_CHECK_CMD.replace(
            "/etc/systemd/system", str(fake_root / "etc/systemd/system")
        )
        .replace("/var/lib/runcrate", str(fake_root / "var/lib/runcrate"))
        .replace("/.dockerenv", str(fake_root / ".dockerenv"))
        .replace("/usr/bin/python3", sys.executable)
    )
    # 1. Native VM before setup-complete -> fails (rc != 0)
    p1 = await asyncio.create_subprocess_exec("/bin/sh", "-c", patched)
    assert await p1.wait() != 0
    # 2. Native VM after setup-complete -> succeeds (rc == 0)
    (fake_root / "var/lib/runcrate/setup-complete").write_text("ok", encoding="utf-8")
    p2 = await asyncio.create_subprocess_exec("/bin/sh", "-c", patched)
    assert await p2.wait() == 0
    # 3. Synchronous full-env container (/.dockerenv without runcrate-launch.service) -> succeeds
    (fake_root / "var/lib/runcrate/setup-complete").unlink()
    (fake_root / ".dockerenv").write_text("", encoding="utf-8")
    p3 = await asyncio.create_subprocess_exec("/bin/sh", "-c", patched)
    assert await p3.wait() == 0
    # 4. Container with runcrate-launch.service before setup-complete -> fails
    (fake_root / "etc/systemd/system/runcrate-launch.service").write_text("", encoding="utf-8")
    p4 = await asyncio.create_subprocess_exec("/bin/sh", "-c", patched)
    assert await p4.wait() != 0


async def test_mid_stream_truncation_and_nonzero_ssh_exit_raise_unavailable(
    tmp_path: Path,
) -> None:
    # Truncated read_file body (header promises 10 bytes, stream drops after 4 bytes).
    short_read_frame = _encode_frame({"ok": True, "body_len": 10}, b"abcd")

    async def truncated_read(_framed: bytes, _timeout: float | None) -> RawTransportResult:
        return RawTransportResult(returncode=0, stdout=short_read_frame, stderr=b"")

    t_read = RemoteSSHTransport(
        host="203.0.113.21",
        working_dir=str(tmp_path),
        use_control_master=False,
        framed_runner=truncated_read,
    )
    with pytest.raises(SandboxUnavailableError, match="truncated or malformed read_file"):
        await t_read.read_file("a.txt", text=False)

    # Non-zero SSH exit (255) AFTER header bytes arrived must raise SandboxUnavailableError.
    good_exec_frame = _encode_frame(
        {"ok": True, "returncode": 0, "timed_out": False, "stdout_len": 5, "stderr_len": 0},
        b"hello",
    )

    async def dropped_exec(_framed: bytes, _timeout: float | None) -> RawTransportResult:
        return RawTransportResult(
            returncode=255, stdout=good_exec_frame, stderr=b"Connection reset"
        )

    t_exec = RemoteSSHTransport(
        host="203.0.113.22",
        working_dir=str(tmp_path),
        use_control_master=False,
        framed_runner=dropped_exec,
    )
    with pytest.raises(SandboxUnavailableError, match="exit 255"):
        await t_exec.exec(["echo", "hello"])

    # Truncated exec body with rc=0 must also raise SandboxUnavailableError.
    short_exec_frame = _encode_frame(
        {"ok": True, "returncode": 0, "timed_out": False, "stdout_len": 10, "stderr_len": 0},
        b"hel",
    )

    async def short_exec(_framed: bytes, _timeout: float | None) -> RawTransportResult:
        return RawTransportResult(returncode=0, stdout=short_exec_frame, stderr=b"")

    t_short = RemoteSSHTransport(
        host="203.0.113.23",
        working_dir=str(tmp_path),
        use_control_master=False,
        framed_runner=short_exec,
    )
    with pytest.raises(SandboxUnavailableError, match="truncated or malformed exec"):
        await t_short.exec(["echo", "hello"])


def test_control_path_falls_back_to_tmp_when_tmpdir_is_too_long(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil
    import tempfile

    long_tmp = tmp_path / ("a" * 80)
    long_tmp.mkdir(parents=True)
    monkeypatch.setattr(tempfile, "tempdir", str(long_tmp))
    ctrl_dir, ctrl_path = _create_short_control_dir()
    try:
        assert len(str(ctrl_path).encode("utf-8")) <= _MAX_CONTROL_PATH_BYTES
        assert str(ctrl_path).startswith("/tmp/")
    finally:
        shutil.rmtree(ctrl_dir, ignore_errors=True)


def test_can_user_read_path_checks_ancestor_traverse_bits(tmp_path: Path) -> None:
    # Execute REMOTE_RUNNER_SCRIPT's can_user_read_path directly on a 0644 file inside a 0700 dir.
    ns: dict[str, object] = {}
    exec(compile(REMOTE_RUNNER_SCRIPT, "<runner>", "exec"), ns)
    can_read = ns["can_user_read_path"]
    assert callable(can_read)

    secret_dir = tmp_path / "restricted"
    secret_dir.mkdir(mode=0o700)
    os.chmod(secret_dir, 0o700)
    secret_file = secret_dir / "secrets.env"
    secret_file.write_text("export X='1'\n", encoding="utf-8")
    os.chmod(secret_file, 0o644)

    # Non-owner uid 65534 cannot traverse a 0700 ancestor directory even if file is 0644.
    assert can_read(str(secret_file), 65534, {65534}) is False
    # Root (uid 0) can still read it.
    assert can_read(str(secret_file), 0, {0}) is True


async def test_handle_exec_maps_preexec_setuid_eperm_to_user_unsupported(tmp_path: Path) -> None:
    import errno as errno_mod
    import pwd
    import subprocess as sp_mod

    ns: dict[str, Any] = {}
    exec(compile(REMOTE_RUNNER_SCRIPT, "<runner>", "exec"), ns)

    captured: list[tuple[dict[str, Any], bytes]] = []
    ns["write_resp"] = lambda meta, body=b"": captured.append((meta, body))
    ns["os"] = type(
        "FakeOS",
        (),
        {
            "environ": dict(os.environ),
            "geteuid": staticmethod(lambda: 0),
            "getegid": staticmethod(lambda: 0),
            "getgroups": staticmethod(lambda: [0]),
            "getgrouplist": staticmethod(lambda _name, gid: [gid]),
            "path": os.path,
            "stat": os.stat,
        },
    )()
    fake_pw = pwd.struct_passwd(("nobody", "x", 65534, 65534, "", "/nonexistent", "/bin/false"))
    ns["resolve_user"] = lambda _spec: fake_pw

    # 1. Pre-exec setgroups/setuid EPERM (filename is None) -> user_unsupported.
    def popen_eperm(*_args: Any, **_kwargs: Any) -> Any:
        raise PermissionError(errno_mod.EPERM, "Operation not permitted")

    ns["subprocess"] = type(
        "FakeSubprocess", (), {"PIPE": sp_mod.PIPE, "DEVNULL": sp_mod.DEVNULL, "Popen": popen_eperm}
    )()
    ns["handle_exec"]({"cmd": ["id"], "working_dir": str(tmp_path), "user": "nobody"}, b"")
    assert captured[-1][0]["ok"] is False
    assert captured[-1][0]["error_kind"] == "user_unsupported"

    # 2. Non-executable file EACCES (filename is set) -> permission_error.
    def popen_eacces(*_args: Any, **_kwargs: Any) -> Any:
        raise PermissionError(errno_mod.EACCES, "Permission denied", "/etc/passwd")

    ns["subprocess"] = type(
        "FakeSubprocess",
        (),
        {"PIPE": sp_mod.PIPE, "DEVNULL": sp_mod.DEVNULL, "Popen": popen_eacces},
    )()
    ns["handle_exec"]({"cmd": ["/etc/passwd"], "working_dir": str(tmp_path), "user": "nobody"}, b"")
    assert captured[-1][0]["ok"] is False
    assert captured[-1][0]["error_kind"] == "permission_error"


async def test_exec_timeout_kills_process_group_and_preserves_exit_124(
    local_sandbox: RuncrateSandboxEnvironment,
) -> None:
    # Command exiting 124 on its own must NOT raise SandboxTimeoutError.
    r124 = await local_sandbox.exec(["sh", "-c", "exit 124"], timeout=10)
    assert not r124.success
    assert r124.returncode == 124

    # Real timeout raises SandboxTimeoutError(reason="command") and kills child process group.
    marker = f"inspect_runcrate_pgid_test_{os.getpid()}"
    with pytest.raises(SandboxTimeoutError) as exc_info:
        await local_sandbox.exec(
            ["sh", "-c", f"sleep 30 #{marker} & sleep 30 #{marker}; wait"],
            timeout=1,
        )
    assert exc_info.value.reason == "command"

    await asyncio.sleep(0.2)
    ps_check = await local_sandbox.exec(
        ["sh", "-c", f"ps -eo command | grep -F {marker} | grep -v grep || true"]
    )
    assert ps_check.stdout.strip() == ""


async def test_exec_env_cwd_permission_and_missing_cmd(
    local_sandbox: RuncrateSandboxEnvironment,
) -> None:
    # Env propagation and relative/absolute cwd.
    await local_sandbox.write_file("sub/marker.txt", "ok")
    res = await local_sandbox.exec(
        ["sh", "-c", 'printf \'%s|%s\' "$FOO" "$(cat marker.txt)"'],
        cwd="sub",
        env={"FOO": "bar_val"},
    )
    assert res.success
    assert res.stdout == "bar_val|ok"

    # Missing executable returns failed ExecResult (not SandboxUnavailableError).
    missing = await local_sandbox.exec(["nonexistent_binary_xyz_12345"])
    assert not missing.success
    assert missing.returncode == 127

    # Non-executable file raises PermissionError.
    await local_sandbox.write_file("noexec.sh", "#!/bin/sh\necho hi\n")
    noexec_path = Path(local_sandbox.working_dir) / "noexec.sh"
    noexec_path.chmod(0o644)
    with pytest.raises(PermissionError):
        await local_sandbox.exec([str(noexec_path)])


async def test_transport_no_response_retry_and_unavailable_error(tmp_path: Path) -> None:
    calls = 0

    async def flaky_runner(framed: bytes, timeout: float | None) -> RawTransportResult:
        nonlocal calls
        calls += 1
        if calls < 2:
            raise SandboxTimeoutError("no response", reason="no_response")
        return await _local_framed_runner(framed, timeout)

    transport = RemoteSSHTransport(
        host="203.0.113.11",
        working_dir=str(tmp_path),
        use_control_master=False,
        framed_runner=flaky_runner,
    )
    res = await transport.exec(["echo", "ok"], timeout=10, timeout_retry=True)
    assert res.success and res.stdout.strip() == "ok"
    assert calls == 2

    # When timeout_retry=False, no_response fails immediately.
    calls = 0
    with pytest.raises(SandboxTimeoutError) as exc_info:
        await transport.exec(["echo", "ok"], timeout=10, timeout_retry=False)
    assert exc_info.value.reason == "no_response"
    assert calls == 1

    # Transport exit 255 without stdout raises SandboxUnavailableError.
    async def dead_ssh(_framed: bytes, _timeout: float | None) -> RawTransportResult:
        return RawTransportResult(returncode=255, stdout=b"", stderr=b"Connection refused")

    dead_transport = RemoteSSHTransport(
        host="203.0.113.12",
        working_dir=str(tmp_path),
        use_control_master=False,
        framed_runner=dead_ssh,
    )
    with pytest.raises(SandboxUnavailableError, match="Connection refused"):
        await dead_transport.exec(["echo", "hi"])


async def test_user_unsupported_when_non_root_requests_other_user(
    local_sandbox: RuncrateSandboxEnvironment,
) -> None:
    if os.geteuid() == 0:
        pytest.skip("Only applies when test process is non-root")
    with pytest.raises(SandboxUserUnsupportedError):
        await local_sandbox.exec(["whoami"], user="root")
    with pytest.raises(SandboxUserUnsupportedError):
        await local_sandbox.write_file("x.txt", "a", user="root")
    with pytest.raises(SandboxUserUnsupportedError):
        await local_sandbox.read_file("x.txt", user="root")
