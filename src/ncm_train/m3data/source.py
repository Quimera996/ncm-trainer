"""Where train-ready files are read from: a local folder, or a remote host over ONE SSH ControlMaster.

`SshSource` never opens a connection of its own: every command is a multiplexed session on the given ControlMaster
socket (`ControlMaster=no`, `ProxyCommand=false`, `BatchMode=yes`), so without a live master it fails instead of
connecting. The master is the caller's (open it once for the whole session, e.g.
`ssh -o ControlMaster=yes -o ControlPath=... -o ServerAliveInterval=30 -N -f host`, and close it with `-O exit`).
The remote login shell may not be bash: every command is a bash script sent on stdin (`bash -s`). Remote reads run
under `nice -n 19 ionice -c3` and only read (`cat`, `test`, and the read server below).

sshd allows 10 sessions per connection by default (`MaxSessions`), and a merge reads one stream per language (21
for code). So streams share ONE session: a small read-only server (`MUX_SERVER`, python3 on the remote, sent on
stdin) opens the files and answers block requests (`open`, `read`, `close`) one at a time; each `MuxStream` asks for
blocks of `MUX_BLOCK` bytes. Small reads (`read_bytes`, `exists`) run as their own short sessions, one at a time."""

from __future__ import annotations

import shlex
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO, Protocol


class SourceError(RuntimeError):
    pass


class Source(Protocol):
    def read_bytes(self, relpath: str) -> bytes: ...

    def open_stream(self, relpath: str) -> RemoteStream | BinaryIO: ...

    def exists(self, relpath: str) -> bool: ...

    def describe(self, relpath: str = "") -> str: ...


class LocalSource:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser()

    def path(self, relpath: str) -> Path:
        return self.root / relpath

    def read_bytes(self, relpath: str) -> bytes:
        return self.path(relpath).read_bytes()

    def open_stream(self, relpath: str) -> BinaryIO:
        return open(self.path(relpath), "rb")

    def exists(self, relpath: str) -> bool:
        return self.path(relpath).is_file()

    def describe(self, relpath: str = "") -> str:
        return str(self.path(relpath))


WAIT_SECONDS = 30  # after its pipes are closed, a remote command gets this long to end before it is killed
SCRIPT_SECONDS = 300  # a short remote command (cat of a small file, test -f)


class StderrDrain:
    """Reads a process's stderr in a thread (so a chatty process never blocks on a full pipe); keeps the last 64 KB."""

    def __init__(self, stream) -> None:
        self.data = bytearray()
        self.thread = None
        if stream is not None:
            self.thread = threading.Thread(target=self._run, args=(stream,), name="stderr-drain", daemon=True)
            self.thread.start()

    def _run(self, stream) -> None:
        for block in iter(lambda: stream.read(4096), b""):
            self.data += block
            del self.data[:-65536]

    def text(self) -> str:
        if self.thread is not None:
            self.thread.join(timeout=1)
        return self.data.decode(errors="replace").strip()


def end_process(process, timeout: float = WAIT_SECONDS) -> int:
    """Close the pipes we hold, wait up to `timeout`, then kill. Returns the exit code."""
    for pipe in (getattr(process, "stdin", None), getattr(process, "stdout", None)):
        if pipe is not None:
            try:
                pipe.close()
            except OSError:
                pass
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        return process.wait(timeout=timeout)


class RemoteStream:
    """The stdout of one remote `cat`, read like a file; `close` waits for the command and raises on failure."""

    def __init__(self, process: subprocess.Popen, what: str) -> None:
        self.process = process
        self.what = what
        self.closed = False
        self.stderr = StderrDrain(process.stderr)

    def read(self, n: int = -1) -> bytes:
        return self.process.stdout.read(n)  # type: ignore[union-attr]

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        code = end_process(self.process)
        if code not in (0, -13, 141):  # SIGPIPE when the reader stopped early is not an error
            raise SourceError(f"remote read of {self.what} failed (exit {code}): {self.stderr.text()}")

    def __enter__(self) -> RemoteStream:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


MUX_BLOCK = 4 << 20
MUX_SERVER = r"""
import os, sys
inp, out = sys.stdin.buffer, sys.stdout.buffer
files = {}
for line in iter(inp.readline, b""):
    cmd, _, arg = line.rstrip(b"\n").partition(b" ")
    try:
        if cmd == b"open":
            key, _, path = arg.partition(b" ")
            files[key] = open(os.fsdecode(path), "rb")
            out.write(b"0\n")
        elif cmd == b"read":
            key, _, n = arg.partition(b" ")
            data = files[key].read(int(n))
            out.write(b"%d\n" % len(data) + data)
        elif cmd == b"close":
            files.pop(arg).close()
            out.write(b"0\n")
        else:
            out.write(b"E unknown command\n")
    except Exception as error:
        out.write(b"E " + repr(error).encode().replace(b"\n", b" ") + b"\n")
    out.flush()
"""


class MuxError(SourceError):
    pass


class MuxSession:
    """One remote read server; requests are serialised by a lock (one request in flight)."""

    def __init__(self, popen: Callable, cmd: list[str], what: str, nice: str = "nice -n 19 ionice -c3") -> None:
        script = ("SCRIPT=$(cat <<'NCM_MUX_EOF'\n" + MUX_SERVER + "\nNCM_MUX_EOF\n)\n"
                  f'exec {nice} python3 -u -c "$SCRIPT"\n')
        self.process = popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        self.stderr = StderrDrain(self.process.stderr)
        self.process.stdin.write(script.encode())
        self.process.stdin.flush()
        self.what = what
        self.lock = threading.Lock()
        self.next_key = 0
        self.closed = False

    def _readline(self) -> bytes:
        line = self.process.stdout.readline()
        if not line:
            raise MuxError(f"the remote read server on {self.what} ended: {self.stderr.text()}")
        return line

    def _read_exact(self, n: int) -> bytes:
        parts, want = [], n
        while want:
            block = self.process.stdout.read(want)
            if not block:
                raise MuxError(f"the remote read server on {self.what} ended mid-block")
            parts.append(block)
            want -= len(block)
        return b"".join(parts)

    def request(self, line: str) -> bytes:
        with self.lock:
            if self.closed:
                raise MuxError("the remote read server is closed")
            self.process.stdin.write(line.encode() + b"\n")
            self.process.stdin.flush()
            head = self._readline()
            if head.startswith(b"E "):
                raise MuxError(f"{self.what}: {line.split(' ', 1)[0]}: {head[2:].decode(errors='replace').strip()}")
            n = int(head)
            return self._read_exact(n) if line.startswith("read ") else b""

    def open(self, path: str) -> MuxStream:
        if "\n" in path:
            raise SourceError(f"{path!r}: a path with a newline")
        with self.lock:
            key = str(self.next_key)
            self.next_key += 1
        self.request(f"open {key} {path}")
        return MuxStream(self, key, f"{self.what}:{path}")

    def close(self) -> None:
        with self.lock:
            if self.closed:
                return
            self.closed = True
        end_process(self.process)


class MuxStream:
    def __init__(self, session: MuxSession, key: str, what: str) -> None:
        self.session = session
        self.key = key
        self.what = what
        self.closed = False

    def read(self, n: int = -1) -> bytes:
        if self.closed:
            return b""
        return self.session.request(f"read {self.key} {MUX_BLOCK if n is None or n < 0 else min(n, MUX_BLOCK)}")

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            if not self.session.closed:
                self.session.request(f"close {self.key}")


class SshSource:
    """Read-only access to `root` on `host` through an existing ControlMaster socket (`control_path`)."""

    def __init__(
        self,
        host: str,
        control_path: str | Path,
        root: str,
        run: Callable = subprocess.run,
        popen: Callable = subprocess.Popen,
        check_master: bool = True,
        mux: bool = True,
        nice: str = "nice -n 19 ionice -c3",
    ) -> None:
        self.host = host
        self.mux = mux
        self.nice = nice
        self._session: MuxSession | None = None
        self._session_lock = threading.Lock()
        self.control_path = str(Path(control_path).expanduser())
        self.root = root.rstrip("/")
        self._run = run
        self._popen = popen
        if check_master and not self.master_alive():
            raise SourceError(
                f"no live SSH ControlMaster at {self.control_path} for {host}: open one first (the reader never opens "
                f"a connection of its own)"
            )

    def client_cmd(self) -> list[str]:
        return [
            "ssh", "-S", self.control_path,
            "-o", "ControlMaster=no", "-o", "ProxyCommand=false", "-o", "BatchMode=yes",
            self.host, "bash", "-s",
        ]

    def master_alive(self) -> bool:
        cmd = ["ssh", "-S", self.control_path, "-O", "check", self.host]
        return self._run(cmd, capture_output=True, text=True, timeout=60).returncode == 0

    def remote_path(self, relpath: str) -> str:
        if relpath.startswith("/") or ".." in Path(relpath).parts:
            raise SourceError(f"{relpath}: not a relative path inside the root")
        return f"{self.root}/{relpath}" if relpath else self.root

    def _script(self, script: str, timeout: float = SCRIPT_SECONDS) -> bytes:
        try:
            result = self._run(self.client_cmd(), input=script.encode(), capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired as error:
            raise SourceError(f"remote command on {self.host} timed out after {timeout}s") from error
        if result.returncode != 0:
            raise SourceError(f"remote command failed on {self.host} (exit {result.returncode}): "
                              f"{result.stderr.decode(errors='replace').strip()}")
        return result.stdout

    def read_bytes(self, relpath: str) -> bytes:
        return self._script(f"exec {self.nice} cat -- {shlex.quote(self.remote_path(relpath))}\n")

    def exists(self, relpath: str) -> bool:
        out = self._script(f"test -f {shlex.quote(self.remote_path(relpath))} && echo yes || echo no\n")
        return out.strip() == b"yes"

    def open_stream(self, relpath: str) -> RemoteStream | MuxStream:
        path = self.remote_path(relpath)
        if self.mux:
            with self._session_lock:
                if self._session is None or self._session.closed:
                    self._session = MuxSession(self._popen, self.client_cmd(), self.host, self.nice)
            return self._session.open(path)
        process = self._popen(self.client_cmd(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, bufsize=1 << 20)
        process.stdin.write(f"exec {self.nice} cat -- {shlex.quote(path)}\n".encode())
        process.stdin.close()
        return RemoteStream(process, f"{self.host}:{path}")

    def describe(self, relpath: str = "") -> str:
        return f"{self.host}:{self.remote_path(relpath)}"

    def close(self) -> None:
        """End the shared read session (the ControlMaster stays: it is the caller's)."""
        with self._session_lock:
            if self._session is not None:
                self._session.close()
                self._session = None


def source_from(location: str, control_path: str | None = None) -> LocalSource | SshSource:
    """`host:/abs/path` (with `control_path`) is an SshSource; anything else a local folder."""
    if ":" in location and not Path(location).exists() and location.split(":", 1)[1].startswith("/"):
        host, root = location.split(":", 1)
        if not control_path:
            raise SourceError(f"{location}: a remote root needs --control-path (an open SSH ControlMaster socket)")
        return SshSource(host, control_path, root)
    return LocalSource(location)
