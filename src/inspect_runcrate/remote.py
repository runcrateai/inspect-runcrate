"""Framed SSH transport and remote Python execution helper for Runcrate VMs.

All ``exec``, ``read_file``, and ``write_file`` calls communicate over a length-prefixed
binary framing protocol with ``/usr/bin/python3`` invoked by absolute path on the remote
VM. This avoids shell quoting bugs, avoids ``ARG_MAX`` limits on large ``cmd`` lists,
supports arbitrary binary stdin and file transfers (including NUL bytes and CRLF), kills
entire process groups cleanly on command timeout, and enforces Inspect AI's user
switching, file size, and output truncation contracts.
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import shlex
import shutil
import struct
import subprocess
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anyio
from anyio import BrokenResourceError, ClosedResourceError
from anyio.abc import ByteReceiveStream, ByteSendStream
from inspect_ai.util import (
    ExecResult,
    OutputLimitExceededError,
    SandboxEnvironmentLimits,
    SandboxTimeoutError,
    SandboxUnavailableError,
    SandboxUserUnsupportedError,
)

from inspect_runcrate.config import validate_ssh_host, validate_ssh_user

logger = logging.getLogger(__name__)

# Grace window added on top of command timeout for host-side SSH transport wait.
_TRANSPORT_TIMEOUT_GRACE_SEC = 30.0
_DEFAULT_FILE_OP_TIMEOUT_SEC = 180.0
_MAX_TRANSPORT_RETRIES = 2
_RETRY_TIMEOUT_CAPS_SEC: tuple[float, float] = (60.0, 30.0)
# macOS sun_path is 104 bytes (103 + NUL); OpenSSH muxserver appends ".<16 chars>" (+17 bytes),
# leaving 86 bytes max. Cap at 80 bytes for headroom.
_MAX_CONTROL_PATH_BYTES = 80

# Executed via `/usr/bin/python3 -c <REMOTE_RUNNER>` over SSH (never resolved via PATH).
# Protocol:
#   stdin:  4-byte big-endian uint32 header_len | UTF-8 JSON header | raw payload bytes
#   stdout: 4-byte big-endian uint32 resp_len   | UTF-8 JSON resp   | raw body bytes
REMOTE_RUNNER_SCRIPT = r"""
import collections
import errno
import fcntl
import json
import os
import posixpath
import pwd
import selectors
import shlex
import signal
import stat
import struct
import subprocess
import sys
import time

def read_exact(stream, n):
    chunks = []
    rem = n
    while rem > 0:
        c = stream.read(rem)
        if not c:
            raise EOFError("unexpected EOF on framed stdin")
        chunks.append(c)
        rem -= len(c)
    return b"".join(chunks)

def write_resp(meta, body=b""):
    hdr = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    out = sys.stdout.buffer
    out.write(struct.pack(">I", len(hdr)))
    out.write(hdr)
    if body:
        out.write(body)
    out.flush()

def write_exec_err(returncode, msg):
    write_resp(
        {
            "ok": True,
            "returncode": returncode,
            "timed_out": False,
            "stdout_len": 0,
            "stderr_len": len(msg),
        },
        msg,
    )

def write_fail(kind, message):
    write_resp({"ok": False, "error_kind": kind, "error": message})

class TailBuf:
    def __init__(self, limit):
        self.limit = limit
        self.parts = collections.deque()
        self.size = 0
        self.truncated = False

    def append(self, data):
        if not data:
            return
        if self.limit <= 0:
            self.truncated = True
            return
        if len(data) >= self.limit:
            self.parts.clear()
            self.parts.append(data[-self.limit:])
            self.size = self.limit
            self.truncated = True
            return
        self.parts.append(data)
        self.size += len(data)
        while self.size > self.limit:
            self.truncated = True
            excess = self.size - self.limit
            head = self.parts[0]
            if len(head) <= excess:
                self.parts.popleft()
                self.size -= len(head)
            else:
                self.parts[0] = head[excess:]
                self.size -= excess

    def getbytes(self):
        raw = b"".join(self.parts)
        if self.truncated and raw:
            # Drop up to 3 leading UTF-8 continuation bytes left by a mid-char cut.
            skip = 0
            bound = min(len(raw), 3)
            while skip < bound and 0x80 <= raw[skip] <= 0xBF:
                skip += 1
            if skip:
                raw = raw[skip:]
        return raw

def resolve_user(user_spec):
    if user_spec.isdecimal():
        return pwd.getpwuid(int(user_spec))
    return pwd.getpwnam(user_spec)

def drop_to_user_for_file(user_spec):
    if user_spec is None:
        return None
    try:
        pw = resolve_user(user_spec)
    except KeyError:
        return ("user_unsupported", f"Unknown user: {user_spec!r}")
    euid = os.geteuid()
    if euid != 0:
        if pw.pw_uid != euid:
            return ("user_unsupported", f"Sandbox cannot access files as user {user_spec!r}")
        return None
    if pw.pw_uid != 0:
        try:
            groups = os.getgrouplist(pw.pw_name, pw.pw_gid)
            os.setgroups(groups)
            os.setgid(pw.pw_gid)
            os.setuid(pw.pw_uid)
        except PermissionError:
            return ("user_unsupported", f"Sandbox cannot switch to user {user_spec!r}")
    return None

def _has_mode_bit(st, target_uid, target_gids, u_bit, g_bit, o_bit):
    if target_uid == 0:
        return True
    mode = st.st_mode
    if st.st_uid == target_uid:
        return bool(mode & u_bit)
    if st.st_gid in target_gids:
        return bool(mode & g_bit)
    return bool(mode & o_bit)

def can_user_read_path(path, target_uid, target_gids):
    try:
        real = os.path.realpath(path)
        st = os.stat(real)
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    if target_uid == 0:
        return True
    # Verify execute (traverse) permission on every ancestor directory.
    cur = posixpath.dirname(real)
    while cur:
        try:
            dir_st = os.stat(cur)
        except OSError:
            return False
        if not _has_mode_bit(
            dir_st, target_uid, target_gids, stat.S_IXUSR, stat.S_IXGRP, stat.S_IXOTH
        ):
            return False
        parent = posixpath.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return _has_mode_bit(st, target_uid, target_gids, stat.S_IRUSR, stat.S_IRGRP, stat.S_IROTH)

def load_runcrate_secrets(path, target_uid, target_gids):
    if not path or not can_user_read_path(path, target_uid, target_gids):
        return {}
    try:
        with open(path, "r", encoding="utf-8", newline="") as fh:
            text = fh.read()
    except OSError:
        return {}
    loaded = {}
    lex = shlex.shlex(text, posix=True)
    lex.whitespace_split = True
    lex.commenters = "#"
    try:
        tokens = list(lex)
    except ValueError:
        return {}
    idx = 0
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if tok == "export" and idx + 1 < n:
            assign = tokens[idx + 1]
            if "=" in assign:
                k, v = assign.split("=", 1)
                if k:
                    loaded[k] = v
            idx += 2
        else:
            idx += 1
    return loaded

def resolve_path(working_dir, raw_path):
    if posixpath.isabs(raw_path):
        return raw_path
    return posixpath.join(working_dir, raw_path)

def handle_exec(req, stdin_bytes):
    cmd = req["cmd"]
    if not cmd:
        write_exec_err(1, b"empty command\n")
        return
    working_dir = req["working_dir"]
    cwd = req.get("cwd")
    eff_cwd = working_dir if cwd is None else resolve_path(working_dir, cwd)
    env_in = req.get("env") or {}
    user_spec = req.get("user")
    timeout = req.get("timeout")
    max_out = int(req.get("max_output_size", 10 * 1024 * 1024))
    has_input = bool(req.get("has_input", False))
    secrets_file = req.get("secrets_file", "/etc/runcrate/secrets.env")

    eff_env = dict(os.environ)
    popen_kwargs = {}
    euid = os.geteuid()
    target_uid = euid
    target_gids = set(os.getgroups()) | {os.getegid()}
    if user_spec is not None:
        try:
            pw = resolve_user(user_spec)
        except KeyError:
            if euid != 0:
                write_fail("user_unsupported", f"Unknown user: {user_spec!r}")
                return
            write_exec_err(1, f"unknown user: {user_spec}\n".encode("utf-8"))
            return
        if euid != 0:
            if pw.pw_uid != euid:
                write_fail(
                    "user_unsupported",
                    f"Sandbox cannot execute as user {user_spec!r}",
                )
                return
        elif pw.pw_uid != 0:
            groups = os.getgrouplist(pw.pw_name, pw.pw_gid)
            popen_kwargs["user"] = pw.pw_uid
            popen_kwargs["group"] = pw.pw_gid
            popen_kwargs["extra_groups"] = groups
            target_uid = pw.pw_uid
            target_gids = set(groups) | {pw.pw_gid}
            eff_env["HOME"] = pw.pw_dir
            eff_env["USER"] = pw.pw_name
            eff_env["LOGNAME"] = pw.pw_name

    # Load Runcrate boot env/secrets (from /etc/runcrate/secrets.env) when readable by target_uid.
    for k, v in load_runcrate_secrets(secrets_file, target_uid, target_gids).items():
        eff_env[k] = v

    for k, v in env_in.items():
        eff_env[str(k)] = str(v)

    if not os.path.exists(eff_cwd):
        write_exec_err(1, f"working directory does not exist: {eff_cwd}\n".encode("utf-8"))
        return
    if not os.path.isdir(eff_cwd):
        write_exec_err(1, f"working directory is not a directory: {eff_cwd}\n".encode("utf-8"))
        return

    stdin_arg = subprocess.PIPE if has_input else subprocess.DEVNULL
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=stdin_arg,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=eff_cwd,
            env=eff_env,
            start_new_session=True,
            close_fds=True,
            **popen_kwargs,
        )
    except PermissionError as exc:
        if "user" in popen_kwargs and exc.errno == errno.EPERM and exc.filename is None:
            write_fail(
                "user_unsupported",
                f"Sandbox cannot execute as user {user_spec!r}: {exc}",
            )
            return
        write_fail("permission_error", str(exc))
        return
    except FileNotFoundError:
        write_exec_err(127, f"{cmd[0]}: command not found\n".encode("utf-8"))
        return
    except OSError as exc:
        if "user" in popen_kwargs and exc.errno == errno.EPERM and exc.filename is None:
            write_fail(
                "user_unsupported",
                f"Sandbox cannot execute as user {user_spec!r}: {exc}",
            )
            return
        if exc.errno in (errno.EACCES, errno.EPERM):
            write_fail("permission_error", str(exc))
            return
        write_exec_err(126, f"{cmd[0]}: {exc}\n".encode("utf-8"))
        return

    sel = selectors.DefaultSelector()
    stdout_buf = TailBuf(max_out)
    stderr_buf = TailBuf(max_out)

    def set_nonblocking(fd):
        fl = fcntl.fcntl(fd, fcntl.F_GETFL)
        fcntl.fcntl(fd, fcntl.F_SETFL, fl | os.O_NONBLOCK)

    assert proc.stdout is not None and proc.stderr is not None
    set_nonblocking(proc.stdout.fileno())
    set_nonblocking(proc.stderr.fileno())
    sel.register(proc.stdout, selectors.EVENT_READ, ("stdout", stdout_buf))
    sel.register(proc.stderr, selectors.EVENT_READ, ("stderr", stderr_buf))

    stdin_view = memoryview(stdin_bytes)
    stdin_off = 0
    if has_input and proc.stdin is not None:
        if len(stdin_view) == 0:
            try:
                proc.stdin.close()
            except OSError:
                pass
        else:
            set_nonblocking(proc.stdin.fileno())
            sel.register(proc.stdin, selectors.EVENT_WRITE, ("stdin", None))

    deadline = (time.monotonic() + float(timeout)) if timeout is not None else None
    timed_out = False

    def kill_pgroup():
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except OSError:
            pass
        grace_end = time.monotonic() + 0.5
        while time.monotonic() < grace_end:
            if proc.poll() is not None:
                break
            time.sleep(0.02)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            pass

    try:
        while sel.get_map():
            wait_s = None
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    timed_out = True
                    kill_pgroup()
                    break
                wait_s = min(rem, 0.25)
            events = sel.select(timeout=wait_s)
            for key, _mask in events:
                kind, target = key.data
                if kind == "stdin":
                    fobj = key.fileobj
                    try:
                        chunk = stdin_view[stdin_off : stdin_off + 65536]
                        written = os.write(fobj.fileno(), chunk)
                        stdin_off += written
                        if stdin_off >= len(stdin_view):
                            sel.unregister(fobj)
                            fobj.close()
                    except BlockingIOError:
                        pass
                    except (BrokenPipeError, OSError):
                        sel.unregister(fobj)
                        try:
                            fobj.close()
                        except OSError:
                            pass
                else:
                    fobj = key.fileobj
                    try:
                        data = os.read(fobj.fileno(), 65536)
                    except BlockingIOError:
                        continue
                    except OSError:
                        data = b""
                    if not data:
                        sel.unregister(fobj)
                        try:
                            fobj.close()
                        except OSError:
                            pass
                    else:
                        target.append(data)

        if not timed_out and proc.poll() is None:
            while proc.poll() is None:
                if deadline is not None and time.monotonic() >= deadline:
                    timed_out = True
                    kill_pgroup()
                    break
                time.sleep(0.01)

        if timed_out:
            # Drain any already-buffered bytes quickly without blocking.
            for key in list(sel.get_map().values()):
                kind, target = key.data
                fobj = key.fileobj
                if kind in ("stdout", "stderr"):
                    try:
                        while True:
                            data = os.read(fobj.fileno(), 65536)
                            if not data:
                                break
                            target.append(data)
                    except (BlockingIOError, OSError):
                        pass
                try:
                    sel.unregister(fobj)
                except Exception:
                    pass
                try:
                    fobj.close()
                except OSError:
                    pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
        else:
            proc.wait()
    finally:
        sel.close()

    out_b = stdout_buf.getbytes()
    err_b = stderr_buf.getbytes()
    raw_rc = proc.returncode if not timed_out else None
    if raw_rc is not None and raw_rc < 0:
        raw_rc = 128 + abs(raw_rc)
    write_resp(
        {
            "ok": True,
            "returncode": raw_rc,
            "timed_out": timed_out,
            "stdout_len": len(out_b),
            "stderr_len": len(err_b),
        },
        out_b + err_b,
    )

def handle_write(req, payload):
    err = drop_to_user_for_file(req.get("user"))
    if err is not None:
        write_fail(err[0], err[1])
        return
    target = resolve_path(req["working_dir"], req["file"])
    try:
        if os.path.isdir(target):
            write_fail("is_a_directory", f"Is a directory: {target}")
            return
        parent = posixpath.dirname(target)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(target, "wb") as fh:
            fh.write(payload)
        write_resp({"ok": True})
    except IsADirectoryError as exc:
        write_fail("is_a_directory", str(exc))
    except PermissionError as exc:
        write_fail("permission_error", str(exc))
    except OSError as exc:
        if exc.errno == errno.EISDIR:
            write_fail("is_a_directory", str(exc))
        elif exc.errno in (errno.EACCES, errno.EPERM):
            write_fail("permission_error", str(exc))
        else:
            write_fail("os_error", str(exc))

def handle_read(req):
    err = drop_to_user_for_file(req.get("user"))
    if err is not None:
        write_fail(err[0], err[1])
        return
    target = resolve_path(req["working_dir"], req["file"])
    limit = int(req.get("max_read_size", 100 * 1024 * 1024))
    try:
        st = os.stat(target)
        if os.path.isdir(target):
            write_fail("is_a_directory", f"Is a directory: {target}")
            return
        if st.st_size > limit:
            write_fail("output_limit_exceeded", "file exceeds max read size")
            return
        parts = []
        remaining = limit + 1
        with open(target, "rb") as fh:
            req_sz = st.st_size + 1
            while remaining > 0:
                size = min(remaining, req_sz)
                chunk = fh.read(size)
                if not chunk:
                    break
                parts.append(chunk)
                remaining -= len(chunk)
                if len(chunk) < size:
                    break
                req_sz = 1024 * 1024
        if remaining <= 0:
            write_fail("output_limit_exceeded", "file exceeds max read size")
            return
        data = b"".join(parts)
        write_resp({"ok": True, "body_len": len(data)}, data)
    except FileNotFoundError as exc:
        write_fail("file_not_found", str(exc))
    except IsADirectoryError as exc:
        write_fail("is_a_directory", str(exc))
    except PermissionError as exc:
        write_fail("permission_error", str(exc))
    except OSError as exc:
        if exc.errno == errno.ENOENT:
            write_fail("file_not_found", str(exc))
        elif exc.errno == errno.EISDIR:
            write_fail("is_a_directory", str(exc))
        elif exc.errno in (errno.EACCES, errno.EPERM):
            write_fail("permission_error", str(exc))
        else:
            write_fail("os_error", str(exc))

def main():
    inp = sys.stdin.buffer
    raw_len = read_exact(inp, 4)
    hdr_len = struct.unpack(">I", raw_len)[0]
    req = json.loads(read_exact(inp, hdr_len).decode("utf-8"))
    payload_len = int(req.get("payload_len", 0))
    payload = read_exact(inp, payload_len) if payload_len > 0 else b""
    op = req["op"]
    if op == "exec":
        handle_exec(req, payload)
    elif op == "write":
        handle_write(req, payload)
    elif op == "read":
        handle_read(req)
    else:
        write_fail("os_error", f"Unknown op: {op!r}")

if __name__ == "__main__":
    main()
""".strip()

# Runcrate VM boot-readiness check across all 4 runtime variants:
#  1) native cloud-init/SSH-bootstrapped VM (without runcrate-launch.service): setup-complete
#  2) systemd-wrapped VM (with runcrate-launch.service): != activating + setup-complete
#  3) bare-Ubuntu NVIDIA driver bootstrap: runcrate-nvidia.service terminal (active|failed)
#  4) container with systemctl shim (/.dockerenv + runcrate-launch.service) vs
#     synchronous full-env container (/.dockerenv without runcrate-launch.service)
RUNCRATE_READY_CHECK_CMD = (
    "if [ -f /etc/systemd/system/runcrate-launch.service ]; then "
    "  if command -v systemctl >/dev/null 2>&1; then "
    '    [ "$(systemctl is-active runcrate-launch.service 2>/dev/null || true)" '
    '!= "activating" ] || exit 1; '
    "  fi; "
    "  [ -f /var/lib/runcrate/setup-complete ] || exit 1; "
    "elif [ ! -f /.dockerenv ]; then "
    "  [ -f /var/lib/runcrate/setup-complete ] || exit 1; "
    "fi; "
    "[ ! -f /run/runcrate-user-startup.sh ] || exit 1; "
    "if [ -f /etc/systemd/system/runcrate-nvidia.service ] && "
    "command -v systemctl >/dev/null 2>&1; then "
    "  st=$(systemctl is-active runcrate-nvidia.service 2>/dev/null || true); "
    '  case "$st" in active|failed) ;; *) exit 1 ;; esac; '
    "fi; "
    "command -v /usr/bin/python3 >/dev/null 2>&1"
)


@dataclass(frozen=True)
class RawTransportResult:
    """Raw subprocess result from invoking the framed remote runner."""

    returncode: int
    stdout: bytes
    stderr: bytes


# Async callable taking (framed_stdin_bytes, transport_timeout_sec) -> RawTransportResult
FramedRunner = Callable[[bytes, float | None], Awaitable[RawTransportResult]]


def _encode_frame(header: dict[str, Any], payload: bytes = b"") -> bytes:
    header_with_len = dict(header)
    header_with_len["payload_len"] = len(payload)
    raw_hdr = json.dumps(header_with_len, separators=(",", ":")).encode("utf-8")
    return struct.pack(">I", len(raw_hdr)) + raw_hdr + payload


def _decode_frame(raw_stdout: bytes) -> tuple[dict[str, Any], bytes]:
    if len(raw_stdout) < 4:
        raise SandboxUnavailableError(
            "Runcrate sandbox returned truncated framed output (missing response header)."
        )
    hdr_len = struct.unpack(">I", raw_stdout[:4])[0]
    if len(raw_stdout) < 4 + hdr_len:
        raise SandboxUnavailableError(
            "Runcrate sandbox returned truncated framed output (incomplete header)."
        )
    try:
        meta = json.loads(raw_stdout[4 : 4 + hdr_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SandboxUnavailableError(
            f"Runcrate sandbox returned malformed framed header: {exc}"
        ) from exc
    if not isinstance(meta, dict):
        raise SandboxUnavailableError("Runcrate sandbox returned non-object framed header.")
    return meta, raw_stdout[4 + hdr_len :]


def _trim_utf8_tail(text: str, max_bytes: int) -> str:
    """Guarantee ``len(text.encode('utf-8')) <= max_bytes`` by front-truncating at char boundary."""
    if max_bytes <= 0:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    start = len(encoded) - max_bytes
    while start < len(encoded) and 0x80 <= encoded[start] <= 0xBF:
        start += 1
    return encoded[start:].decode("utf-8", errors="ignore")


def _raise_structured_error(meta: dict[str, Any], *, context: str) -> None:
    kind = str(meta.get("error_kind") or "os_error")
    msg = str(meta.get("error") or f"Runcrate sandbox {context} failed")
    if kind == "file_not_found":
        raise FileNotFoundError(msg)
    if kind == "is_a_directory":
        raise IsADirectoryError(msg)
    if kind == "permission_error":
        raise PermissionError(msg)
    if kind == "user_unsupported":
        raise SandboxUserUnsupportedError(msg)
    if kind == "output_limit_exceeded":
        raise OutputLimitExceededError(
            limit_str=SandboxEnvironmentLimits.MAX_READ_FILE_SIZE_STR,
            truncated_output=None,
        )
    raise RuntimeError(f"Runcrate sandbox {context} error: {msg}")


async def _read_all(stream: ByteReceiveStream | None, sink: io.BytesIO) -> None:
    if stream is None:
        return
    try:
        async for chunk in stream:
            sink.write(chunk)
    except ClosedResourceError:
        pass


async def _write_all(stream: ByteSendStream | None, payload: bytes | None) -> None:
    if stream is None:
        return
    try:
        if payload:
            await stream.send(payload)
    except (BrokenResourceError, ClosedResourceError, BrokenPipeError, ConnectionResetError):
        pass
    finally:
        with contextlib.suppress(Exception):
            await stream.aclose()


def _close_asyncio_pipe_transports(proc: Any) -> None:
    transport = getattr(proc, "_transport", None)
    if transport is None:
        return
    get_pipe = getattr(transport, "get_pipe_transport", None)
    if not callable(get_pipe):
        return
    for fd in (0, 1, 2):
        pipe = get_pipe(fd)
        if pipe is not None:
            with contextlib.suppress(Exception):
                pipe.close()


async def _run_local_process(
    args: list[str],
    *,
    stdin_bytes: bytes | None,
    timeout_sec: float | None,
) -> RawTransportResult:
    """Run a local subprocess via ``anyio`` with guaranteed stream/transport cleanup."""
    proc = await anyio.open_process(
        args,
        stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    out_buf = io.BytesIO()
    err_buf = io.BytesIO()
    try:
        with anyio.fail_after(timeout_sec):
            async with anyio.create_task_group() as tg:
                tg.start_soon(_read_all, proc.stdout, out_buf)
                tg.start_soon(_read_all, proc.stderr, err_buf)
                if stdin_bytes is not None:
                    tg.start_soon(_write_all, proc.stdin, stdin_bytes)
            rc = await proc.wait()
            return RawTransportResult(
                returncode=rc,
                stdout=out_buf.getvalue(),
                stderr=err_buf.getvalue(),
            )
    finally:
        with anyio.move_on_after(5.0, shield=True):
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError, OSError):
                    proc.kill()
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    with contextlib.suppress(Exception):
                        await stream.aclose()
            _close_asyncio_pipe_transports(proc)
            if proc.returncode is None:
                with contextlib.suppress(Exception):
                    await proc.wait()


def _create_short_control_dir() -> tuple[Path, Path]:
    """Create a 0700 directory whose ``cm`` socket stays under macOS/Linux UNIX_PATH_MAX."""
    ctrl_dir = Path(tempfile.mkdtemp(prefix="irc-"))
    os.chmod(ctrl_dir, 0o700)
    ctrl_path = ctrl_dir / "cm"
    if len(str(ctrl_path).encode("utf-8")) <= _MAX_CONTROL_PATH_BYTES:
        return ctrl_dir, ctrl_path
    shutil.rmtree(ctrl_dir, ignore_errors=True)
    ctrl_dir = Path(tempfile.mkdtemp(prefix="irc-", dir="/tmp"))
    os.chmod(ctrl_dir, 0o700)
    return ctrl_dir, ctrl_dir / "cm"


class RemoteSSHTransport:
    """Async SSH transport speaking the framed binary protocol to a Runcrate VM."""

    def __init__(
        self,
        *,
        host: str,
        port: int = 22,
        user: str = "root",
        private_key_path: Path | None = None,
        working_dir: str = "/workspace",
        use_control_master: bool = True,
        framed_runner: FramedRunner | None = None,
        secrets_file: str = "/etc/runcrate/secrets.env",
    ) -> None:
        self._host = validate_ssh_host(host)
        if isinstance(port, bool) or not isinstance(port, int) or port < 1 or port > 65535:
            raise ValueError(f"Invalid SSH port: {port!r}")
        self._port = port
        self._user = validate_ssh_user(user)
        self._private_key_path = private_key_path
        self._working_dir = working_dir
        self._framed_runner = framed_runner
        self._secrets_file = secrets_file
        self._control_dir: Path | None = None
        self._control_path: Path | None = None
        if use_control_master and framed_runner is None:
            self._control_dir, self._control_path = _create_short_control_dir()

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    @property
    def user(self) -> str:
        return self._user

    @property
    def working_dir(self) -> str:
        return self._working_dir

    def _escaped_control_path(self) -> str:
        assert self._control_path is not None
        # Escape '%' so OpenSSH does not interpret ControlPath tokens.
        return str(self._control_path).replace("%", "%%")

    def _base_ssh_args(self) -> list[str]:
        ssh_bin = shutil.which("ssh") or "ssh"
        args = [
            ssh_bin,
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ConnectTimeout=15",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "LogLevel=ERROR",
            "-p",
            str(self._port),
        ]
        if self._private_key_path is not None:
            args.extend(["-i", str(self._private_key_path), "-o", "IdentitiesOnly=yes"])
        if self._control_path is not None:
            args.extend(
                [
                    "-o",
                    "ControlMaster=auto",
                    "-o",
                    "ControlPersist=60",
                    "-o",
                    f"ControlPath={self._escaped_control_path()}",
                ]
            )
        return args

    def ssh_login_command(self, *, user: str | None = None) -> str:
        """Build an ``ssh`` command string for :meth:`SandboxEnvironment.connection`."""
        login_user = validate_ssh_user(user) if user is not None else self._user
        parts = ["ssh"]
        if self._private_key_path is not None:
            parts.extend(["-i", shlex.quote(str(self._private_key_path))])
        if self._port != 22:
            parts.extend(["-p", str(self._port)])
        parts.append(f"{login_user}@{self._host}")
        return " ".join(parts)

    async def probe_shell(self, shell_cmd: str, *, timeout_sec: float = 20.0) -> tuple[int, str]:
        """Run a lightweight non-framed readiness probe command over SSH."""
        if self._framed_runner is not None:
            res = await self.exec(
                ["/bin/sh", "-c", shell_cmd],
                cwd="/",
                timeout=int(timeout_sec),
            )
            return res.returncode, res.stderr or res.stdout

        args = [
            *self._base_ssh_args(),
            "-T",
            "--",
            f"{self._user}@{self._host}",
            shell_cmd,
        ]
        try:
            raw = await _run_local_process(args, stdin_bytes=None, timeout_sec=timeout_sec)
        except TimeoutError:
            return 124, "SSH probe timed out"
        output = (raw.stderr or raw.stdout).decode("utf-8", errors="replace").strip()
        return raw.returncode, output

    async def _invoke_framed(
        self,
        framed_input: bytes,
        *,
        transport_timeout_sec: float | None,
    ) -> RawTransportResult:
        if self._framed_runner is not None:
            return await self._framed_runner(framed_input, transport_timeout_sec)

        remote_cmd = f"/usr/bin/python3 -c {shlex.quote(REMOTE_RUNNER_SCRIPT)}"
        args = [
            *self._base_ssh_args(),
            "-T",
            "--",
            f"{self._user}@{self._host}",
            remote_cmd,
        ]
        try:
            return await _run_local_process(
                args,
                stdin_bytes=framed_input,
                timeout_sec=transport_timeout_sec,
            )
        except TimeoutError as exc:
            raise SandboxTimeoutError(
                f"Runcrate SSH transport did not respond within {transport_timeout_sec}s",
                reason="no_response",
            ) from exc

    async def exec(
        self,
        cmd: list[str],
        *,
        input: str | bytes | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        user: str | None = None,
        timeout: int | None = None,
        timeout_retry: bool = True,
    ) -> ExecResult[str]:
        """Execute *cmd* inside the remote Runcrate VM."""
        has_input = input is not None
        if isinstance(input, str):
            payload = input.encode("utf-8")
        elif isinstance(input, bytes):
            payload = input
        else:
            payload = b""

        max_output_size = SandboxEnvironmentLimits.MAX_EXEC_OUTPUT_SIZE
        header: dict[str, Any] = {
            "op": "exec",
            "cmd": list(cmd),
            "working_dir": self._working_dir,
            "cwd": cwd,
            "env": dict(env) if env else {},
            "user": user,
            "timeout": timeout,
            "max_output_size": max_output_size,
            "has_input": has_input,
            "secrets_file": self._secrets_file,
        }
        framed = _encode_frame(header, payload)

        base_transport_timeout = (
            float(timeout) + _TRANSPORT_TIMEOUT_GRACE_SEC if timeout is not None else None
        )
        attempts = (_MAX_TRANSPORT_RETRIES + 1) if timeout_retry else 1
        raw: RawTransportResult | None = None
        for idx in range(attempts):
            if base_transport_timeout is not None:
                # Never shrink host timeout below the explicit command timeout + grace.
                t_timeout: float | None = base_transport_timeout
            elif idx == 0:
                t_timeout = None
            else:
                t_timeout = _RETRY_TIMEOUT_CAPS_SEC[min(idx - 1, len(_RETRY_TIMEOUT_CAPS_SEC) - 1)]
            try:
                raw = await self._invoke_framed(framed, transport_timeout_sec=t_timeout)
                break
            except SandboxTimeoutError as exc:
                if exc.reason == "no_response" and idx + 1 < attempts:
                    logger.debug(
                        "Retrying Runcrate sandbox exec after SSH transport no_response (%d/%d)",
                        idx + 1,
                        attempts - 1,
                    )
                    continue
                raise

        assert raw is not None
        if raw.returncode != 0:
            err_msg = raw.stderr.decode("utf-8", errors="replace").strip()
            raise SandboxUnavailableError(
                f"Runcrate SSH exec transport failed (exit {raw.returncode}): {err_msg}"
            )

        meta, body = _decode_frame(raw.stdout)
        if not meta.get("ok"):
            _raise_structured_error(meta, context="exec")

        stdout_len = int(meta.get("stdout_len", 0))
        stderr_len = int(meta.get("stderr_len", 0))
        if stdout_len < 0 or stderr_len < 0 or len(body) != stdout_len + stderr_len:
            raise SandboxUnavailableError(
                "Runcrate sandbox returned truncated or malformed exec frame body "
                f"(expected {stdout_len + stderr_len} bytes, got {len(body)})."
            )
        stdout_text = _trim_utf8_tail(
            body[:stdout_len].decode("utf-8", errors="replace"),
            max_output_size,
        )
        stderr_text = _trim_utf8_tail(
            body[stdout_len : stdout_len + stderr_len].decode("utf-8", errors="replace"),
            max_output_size,
        )

        if meta.get("timed_out"):
            partial = "\n".join(part for part in (stdout_text, stderr_text) if part)
            raise SandboxTimeoutError(
                f"Command timed out after {timeout} seconds",
                truncated_output=partial or None,
                reason="command",
            )

        returncode = int(meta.get("returncode", 1))
        return ExecResult(
            success=(returncode == 0),
            returncode=returncode,
            stdout=stdout_text,
            stderr=stderr_text,
        )

    async def write_file(
        self,
        file: str,
        contents: str | bytes,
        *,
        user: str | None = None,
    ) -> None:
        """Write text or binary contents to *file* on the remote VM."""
        payload = contents.encode("utf-8") if isinstance(contents, str) else contents
        framed = _encode_frame(
            {
                "op": "write",
                "file": file,
                "working_dir": self._working_dir,
                "user": user,
            },
            payload,
        )
        raw = await self._invoke_framed(framed, transport_timeout_sec=_DEFAULT_FILE_OP_TIMEOUT_SEC)
        if raw.returncode != 0:
            err_msg = raw.stderr.decode("utf-8", errors="replace").strip()
            raise SandboxUnavailableError(
                f"Runcrate SSH write_file transport failed (exit {raw.returncode}): {err_msg}"
            )
        meta, _ = _decode_frame(raw.stdout)
        if not meta.get("ok"):
            _raise_structured_error(meta, context="write_file")

    async def read_file(
        self,
        file: str,
        *,
        text: bool = True,
        user: str | None = None,
    ) -> str | bytes:
        """Read *file* from the VM, enforcing ``MAX_READ_FILE_SIZE`` and CRLF preservation."""
        framed = _encode_frame(
            {
                "op": "read",
                "file": file,
                "working_dir": self._working_dir,
                "user": user,
                "max_read_size": SandboxEnvironmentLimits.MAX_READ_FILE_SIZE,
            }
        )
        raw = await self._invoke_framed(framed, transport_timeout_sec=_DEFAULT_FILE_OP_TIMEOUT_SEC)
        if raw.returncode != 0:
            err_msg = raw.stderr.decode("utf-8", errors="replace").strip()
            raise SandboxUnavailableError(
                f"Runcrate SSH read_file transport failed (exit {raw.returncode}): {err_msg}"
            )
        meta, body = _decode_frame(raw.stdout)
        if not meta.get("ok"):
            _raise_structured_error(meta, context="read_file")
        body_len = int(meta.get("body_len", -1))
        if body_len < 0 or len(body) != body_len:
            raise SandboxUnavailableError(
                "Runcrate sandbox returned truncated or malformed read_file frame body "
                f"(expected {body_len} bytes, got {len(body)})."
            )
        data = body[:body_len]
        if text:
            return data.decode("utf-8")
        return data

    async def close(self) -> None:
        """Close any multiplexed SSH ControlMaster socket and clean up its temp directory."""
        ctrl_path = self._control_path
        ctrl_dir = self._control_dir
        self._control_path = None
        self._control_dir = None
        try:
            if ctrl_path is not None and ctrl_path.exists():
                ssh_bin = shutil.which("ssh") or "ssh"
                escaped_path = str(ctrl_path).replace("%", "%%")
                with anyio.move_on_after(5.0, shield=True):
                    with contextlib.suppress(Exception):
                        await _run_local_process(
                            [
                                ssh_bin,
                                "-O",
                                "exit",
                                "-o",
                                f"ControlPath={escaped_path}",
                                "--",
                                f"{self._user}@{self._host}",
                            ],
                            stdin_bytes=None,
                            timeout_sec=5.0,
                        )
        finally:
            if ctrl_dir is not None:
                shutil.rmtree(ctrl_dir, ignore_errors=True)
