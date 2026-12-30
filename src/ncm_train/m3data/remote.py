"""Uploading the packed output to a remote host over ONE SSH ControlMaster, part by part, so the full output never
has to fit the local disk: copy (rsync) -> size + SHA-256 checked on the remote -> recorded in a ledger -> local copy
deleted.

* `SshRemote.open` starts the ControlMaster connection or reuses a live one at the same ControlPath (`close` ends it
  either way). Every command and every rsync is a multiplexed session on it: clients run with `ControlMaster=no` and
  `ProxyCommand=false`, so without the master they fail instead of connecting. A dropped master is re-opened at most
  `max_reconnects` times, each as one attempt after `reconnect_wait_seconds` (>= 10 min: sshd may lock out a client
  that opens many short connections); then the run stops (it resumes from the ledger). A copy or script cut by a
  dropped master runs once more after that reconnect.
* Every script runs as `bash -s` with the script on stdin (the login shell may not be bash), with a timeout.
* rsync runs on the remote as `nice -n 19 ionice -c3 rsync` (`rsync_path`) with `--bwlimit` and `--timeout`; its
  temporary files are in the destination folder. Every remote path (the destination and all below it) is a plain
  `/name/name/...` of at least two parts ([A-Za-z0-9._-], no `.` / `..`), so nothing needs quoting in the remote shell
  or in rsync's target; the destination must be outside `/tmp`, `/var/tmp`, `/dev/shm` and the configured
  `forbidden` prefixes; the host is a plain `[user@]host`.
* `close` ends the master only if `open` started it; a stale socket file (no live master) is removed before a master
  is opened, so ssh never falls back to an untracked plain connection.
* `MemoryWatch` asks for the remote's MemAvailable every `monitor_seconds` (>= 60 from the command line) over the same
  connection; below `pause_below_mb` the running copy is stopped (SIGSTOP) and no new one starts until it is above
  `resume_above_mb`. After three failed checks in a row, or a pause longer than `max_pause_seconds` (30 min), the
  watch gives up: the stopped copy is resumed and killed, so the upload fails with the error (rerun to resume).
* A copy whose remote size / SHA-256 differ is deleted on the remote and copied again comparing by content (rsync's
  size + time quick check would skip a same-size bad copy); a second mismatch stops the run."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import queue
import re
import shlex
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path, PurePosixPath

ALWAYS_FORBIDDEN = ("/tmp", "/var/tmp", "/dev/shm")
SCRIPT_TIMEOUT = 600  # seconds for one remote script (sha256sum of a part is the slowest)
RSYNC_TIMEOUT = 300  # rsync --timeout: no data for this long ends the copy
MIN_MONITOR_SECONDS = 60  # the remote memory check runs at most once a minute
MIN_RECONNECT_SECONDS = 600  # and a dropped master is re-opened after >= 10 min
MAX_PAUSE_SECONDS = 1800  # copies paused this long for low remote memory stop the run (resumable)
# Remote paths are only plain folder names: no quoting is ever needed in the remote shell or in rsync's target
SAFE_PATH = re.compile(r"^/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)+$")
SAFE_NAME = re.compile(r"^[a-z0-9_-]+$")  # a split or stream name
SAFE_HOST = re.compile(r"^[A-Za-z0-9._@-]+$")


class RemoteError(RuntimeError):
    pass


@dataclasses.dataclass
class RemoteSettings:
    host: str
    dest: str  # absolute remote folder: <dest>/<split>/<stream>/pass-N/
    control_path: str
    identity: str | None = None
    known_hosts: str | None = None
    bwlimit_kbps: int = 12000
    rsync_path: str = "nice -n 19 ionice -c3 rsync"
    pause_below_mb: int = 1000
    resume_above_mb: int = 1500
    monitor_seconds: float = 60
    max_reconnects: int = 3
    reconnect_wait_seconds: float = 600
    forbidden: tuple[str, ...] = ()

    def check(self) -> None:
        if not SAFE_HOST.match(self.host) or self.host.startswith("-"):
            raise RemoteError(f"remote host {self.host!r}: not a plain [user@]host")
        safe_path(self.dest, "remote dest")
        dest = PurePosixPath(self.dest)
        for prefix in (*ALWAYS_FORBIDDEN, *self.forbidden):
            p = PurePosixPath(prefix)
            if dest == p or p in dest.parents:
                raise RemoteError(f"remote dest {self.dest} is under {prefix}, which this tool never writes to")
        if self.monitor_seconds < MIN_MONITOR_SECONDS:
            raise RemoteError(f"monitor_seconds {self.monitor_seconds} < {MIN_MONITOR_SECONDS}")
        if self.reconnect_wait_seconds < MIN_RECONNECT_SECONDS:
            raise RemoteError(f"reconnect_wait_seconds {self.reconnect_wait_seconds} < {MIN_RECONNECT_SECONDS}")


def safe_path(path: str, what: str = "remote path") -> str:
    """An absolute path of at least two plain parts ([A-Za-z0-9._-]), none of them '.' or '..'."""
    if not SAFE_PATH.match(path) or any(part in (".", "..") for part in path.split("/")[1:]):
        raise RemoteError(f"{what} {path!r}: only /plain/folder/names are allowed ([A-Za-z0-9._-], two parts or more)")
    return path


def safe_name(name: str, what: str) -> str:
    if not SAFE_NAME.match(name):
        raise RemoteError(f"{what} {name!r}: only [a-z0-9_-] is allowed")
    return name


def check_remote_path(settings: RemoteSettings, path: str) -> None:
    """Every path written or deleted is a safe path inside dest."""
    safe_path(path)
    p, dest = PurePosixPath(path), PurePosixPath(settings.dest)
    if not (p == dest or dest in p.parents):
        raise RemoteError(f"{path}: outside the remote dest {settings.dest}")


class SshRemote:
    def __init__(self, settings: RemoteSettings, log=print, run=subprocess.run, popen=subprocess.Popen,
                 sleep=time.sleep) -> None:
        settings.check()
        self.s = dataclasses.replace(settings, control_path=str(Path(settings.control_path).expanduser()))
        self.log = log
        self._run = run
        self._popen = popen
        self._sleep = sleep
        self.opened_master = False
        self.reconnects = 0
        self.lock = threading.Lock()

    # commands -------------------------------------------------------------------------------
    def master_cmd(self) -> list[str]:
        cmd = ["ssh"]
        if self.s.identity:
            cmd += ["-i", str(Path(self.s.identity).expanduser()), "-o", "IdentitiesOnly=yes"]
        if self.s.known_hosts:
            cmd += ["-o", f"UserKnownHostsFile={Path(self.s.known_hosts).expanduser()}",
                    "-o", "StrictHostKeyChecking=yes"]
        return cmd + ["-o", "ControlMaster=yes", "-o", f"ControlPath={self.s.control_path}",
                      "-o", "ControlPersist=no", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6",
                      "-N", "-f", self.s.host]

    def client_opts(self) -> list[str]:
        return ["-S", self.s.control_path, "-o", "ControlMaster=no", "-o", "ProxyCommand=false",
                "-o", "BatchMode=yes"]

    def rsync_cmd(self, local: Path, remote_dir: str, checksum: bool = False) -> list[str]:
        # the target is a checked plain path: not shell-quoted (rsync >= 3.2.4 protects its args itself)
        return ["rsync", "-a", *(["--checksum"] if checksum else []), "--partial", f"--bwlimit={self.s.bwlimit_kbps}",
                f"--timeout={RSYNC_TIMEOUT}", f"--rsync-path={self.s.rsync_path}",
                "-e", " ".join(["ssh", *self.client_opts()]),
                "--", str(local), f"{self.s.host}:{safe_path(remote_dir)}/"]

    # connection -----------------------------------------------------------------------------
    def alive(self) -> bool:
        cmd = ["ssh", "-S", self.s.control_path, "-O", "check", self.s.host]
        return self._run(cmd, capture_output=True, text=True, timeout=60).returncode == 0

    def _remove_stale_socket(self) -> None:
        """A socket file without a live master would make `ssh -o ControlMaster=yes` fall back to a plain
        connection nobody closes: remove it first."""
        socket = Path(self.s.control_path)
        if socket.exists():
            self.log(f"m3 upload: removing the stale control socket {socket}")
            socket.unlink()

    def open(self) -> None:
        with self.lock:
            if self.alive():
                self.log("m3 upload: reusing the live SSH master connection (it stays open at the end)")
                return
            if not self.s.identity or not self.s.known_hosts:
                raise RemoteError("no live SSH master: an identity and a known_hosts file are needed to open one")
            self._remove_stale_socket()
            result = self._run(self.master_cmd(), capture_output=True, text=True, timeout=120)
            if result.returncode != 0 or not self.alive():
                raise RemoteError(f"could not open the SSH master connection: {result.stderr.strip()}")
            self.opened_master = True

    def ensure(self) -> None:
        with self.lock:
            if self.alive():
                return
            if self.reconnects >= self.s.max_reconnects or not self.s.identity or not self.s.known_hosts:
                raise RemoteError("the SSH master connection dropped (reconnects used up, or none possible)")
            self.reconnects += 1
            self.log(f"m3 upload: master connection gone; one reconnect in {self.s.reconnect_wait_seconds}s "
                     f"(attempt {self.reconnects}/{self.s.max_reconnects})")
            self._sleep(self.s.reconnect_wait_seconds)
            self._remove_stale_socket()
            result = self._run(self.master_cmd(), capture_output=True, text=True, timeout=120)
            if result.returncode != 0 or not self.alive():
                raise RemoteError(f"could not re-open the SSH master connection: {result.stderr.strip()}")
            self.opened_master = True

    def close(self) -> None:
        """End the master only if this code opened it (a reused master is the caller's)."""
        if self.opened_master:
            self._run(["ssh", "-S", self.s.control_path, "-O", "exit", self.s.host], capture_output=True, text=True,
                      timeout=60)
            self.opened_master = False

    # operations -----------------------------------------------------------------------------
    def bash(self, script: str, timeout: float = SCRIPT_TIMEOUT) -> str:
        """Run an idempotent script (read, mkdir -p, rm -f) on the remote; once more after a reconnect."""
        self.ensure()
        cmd = ["ssh", *self.client_opts(), self.s.host, "bash", "-s"]
        try:
            result = self._run(cmd, input=script, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as error:
            raise RemoteError(f"remote script timed out after {timeout}s") from error
        if result.returncode != 0 and not self.alive():
            self.ensure()
            result = self._run(cmd, input=script, capture_output=True, text=True, timeout=timeout)
        if result.returncode != 0:
            raise RemoteError(f"remote script failed ({result.returncode}): {result.stderr.strip()[:500]}")
        return result.stdout

    def mem_available_mb(self) -> int:
        return int(self.bash("awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo\n", timeout=60).strip())

    def ensure_dir(self, remote_dir: str) -> None:
        check_remote_path(self.s, remote_dir)
        self.bash(f"set -e\nmkdir -p {shlex.quote(remote_dir)}\n")

    def put(self, local: Path, remote_dir: str, on_start: Callable, checksum: bool = False) -> None:
        check_remote_path(self.s, remote_dir)
        self.ensure()
        cmd = self.rsync_cmd(local, remote_dir, checksum)
        code, err = self._run_rsync(cmd, on_start)
        if code != 0 and not self.alive():
            self.ensure()
            code, err = self._run_rsync(cmd, on_start)
        if code != 0:
            raise RemoteError(f"rsync {local.name} failed ({code}): {err.decode(errors='replace')[:500]}")

    def _run_rsync(self, cmd: list[str], on_start) -> tuple[int, bytes]:
        process = self._popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        on_start(process)
        try:
            _, err = process.communicate()
        finally:
            on_start(None)
        return process.returncode, err

    def stat_sha256(self, remote_path: str) -> tuple[int, str]:
        check_remote_path(self.s, remote_path)
        q = shlex.quote(remote_path)
        out = self.bash(f"set -eo pipefail\nstat -c %s {q}\nnice -n 19 ionice -c3 sha256sum {q} | cut -d' ' -f1\n")
        words = out.split()
        if len(words) != 2:
            raise RemoteError(f"{remote_path}: unexpected stat / sha256sum output {words}")
        return int(words[0]), words[1]

    def delete(self, remote_path: str) -> None:
        check_remote_path(self.s, remote_path)
        self.bash(f"rm -f {shlex.quote(remote_path)}\n")


class MemoryWatch:
    """Polls the remote's MemAvailable every `interval` seconds; pauses copies while it is low."""

    def __init__(self, remote, pause_below_mb: int, resume_above_mb: int, interval: float, log=print,
                 max_pause_seconds: float = MAX_PAUSE_SECONDS, clock=time.monotonic) -> None:
        if interval < MIN_MONITOR_SECONDS:
            raise RemoteError(f"memory check interval {interval} < {MIN_MONITOR_SECONDS} s")
        self.remote = remote
        self.max_pause = max_pause_seconds
        self.clock = clock
        self.paused_since: float | None = None
        self.pause_below = pause_below_mb
        self.resume_above = resume_above_mb
        self.interval = interval
        self.log = log
        self.resumed = threading.Event()
        self.resumed.set()
        self.stop = threading.Event()
        self.process: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.pauses = 0
        self.error: BaseException | None = None

    @property
    def paused(self) -> bool:
        return not self.resumed.is_set()

    def set_process(self, process) -> None:
        with self.lock:
            self.process = process
            if process is not None and self.paused:
                self._signal(signal.SIGSTOP)

    def _signal(self, sig: int) -> None:
        if self.process is not None and self.process.poll() is None:
            try:
                os.kill(self.process.pid, sig)
            except ProcessLookupError:
                pass

    def fail(self, error: BaseException) -> None:
        """Stop for good: the running copy is resumed and killed (so its put fails and the error surfaces), and
        every later wait raises."""
        with self.lock:
            self.error = error
            self._signal(signal.SIGCONT)
            self._signal(signal.SIGKILL)
            self.resumed.set()

    def tick(self) -> None:
        mb = self.remote.mem_available_mb()
        with self.lock:
            if not self.paused and mb < self.pause_below:
                self.resumed.clear()
                self.pauses += 1
                self.paused_since = self.clock()
                self._signal(signal.SIGSTOP)
                self.log(f"m3 upload: remote MemAvailable {mb} MB < {self.pause_below}: copies paused")
            elif self.paused and mb > self.resume_above:
                self.resumed.set()
                self.paused_since = None
                self._signal(signal.SIGCONT)
                self.log(f"m3 upload: remote MemAvailable {mb} MB: copies resumed")

    def run(self) -> None:
        failures = 0
        while not self.stop.is_set():
            try:
                self.tick()
                failures = 0
            except Exception as error:  # noqa: BLE001 - three in a row stop the uploads
                failures += 1
                self.log(f"m3 upload: memory check failed ({failures}/3): {error}")
                if failures >= 3:
                    self.fail(error)
                    return
            if self.paused_since is not None and self.clock() - self.paused_since > self.max_pause:
                self.fail(RemoteError(f"copies paused for low remote memory for over {self.max_pause:.0f} s"))
                return
            self.stop.wait(self.interval)

    def start(self) -> None:
        self.thread = threading.Thread(target=self.run, name="m3-memory-watch", daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.stop.set()
        with self.lock:
            self._signal(signal.SIGCONT)
        self.resumed.set()
        if self.thread is not None:
            self.thread.join(timeout=5)

    def wait_resumed(self) -> None:
        while not self.resumed.wait(timeout=1):
            if self.stop.is_set():
                return
        if self.error is not None:
            raise RemoteError(f"the remote memory watch stopped the upload: {self.error}")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


class UploadLedger:
    """remote path -> {bytes, sha256} of every copy verified on the remote (a local JSON file)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.lock = threading.Lock()
        self.data = {"version": 1, "files": {}}
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text())
                assert isinstance(self.data.get("files"), dict)
            except (ValueError, AssertionError, AttributeError) as error:
                raise RemoteError(f"the upload ledger {self.path} is unreadable ({error}); move it away to verify "
                                  f"every remote file again") from error

    def verified(self, remote_path: str, size: int, sha256: str) -> bool:
        entry = self.data["files"].get(remote_path)
        return entry is not None and entry["bytes"] == size and entry["sha256"] == sha256

    def record(self, remote_path: str, size: int, sha256: str) -> None:
        with self.lock:
            self.data["files"][remote_path] = {"bytes": size, "sha256": sha256,
                                               "verified_at": time.strftime("%Y-%m-%d %H:%M:%S")}
            self._save()

    def forget(self, remote_path: str) -> None:
        with self.lock:
            if self.data["files"].pop(remote_path, None) is not None:
                self._save()

    def _save(self) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "w") as fh:
            fh.write(json.dumps(self.data, indent=1) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)


def push_verified(remote, watch: MemoryWatch | None, local: Path, remote_dir: str, size: int, sha256: str,
                  log) -> None:
    target = f"{remote_dir.rstrip('/')}/{local.name}"
    for attempt in (1, 2):
        if watch is not None:
            watch.wait_resumed()
        remote.put(local, remote_dir, watch.set_process if watch is not None else (lambda _: None),
                   checksum=attempt == 2)
        got = remote.stat_sha256(target)
        if got == (size, sha256):
            return
        log(f"m3 upload: {target}: remote size / SHA-256 {got} differ from local ({size}, {sha256})")
        if attempt == 2:
            raise RemoteError(f"{target}: verification failed twice")
        remote.delete(target)


class Uploader:
    """Copies files in a background thread, one job at a time (the queue holds one more): each file is copied,
    verified on the remote, recorded in the ledger and then, for `delete=True` jobs, deleted locally."""

    def __init__(self, remote, ledger: UploadLedger, watch: MemoryWatch | None = None, log=print) -> None:
        self.remote = remote
        self.ledger = ledger
        self.watch = watch
        self.log = log
        self.queue: queue.Queue = queue.Queue(maxsize=1)
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, name="m3-uploader", daemon=True)
        self.bytes_sent = 0
        self.files_sent = 0
        self.dirs: set[str] = set()
        self.aborted = False
        self.thread.start()

    def uploaded(self, remote_dir: str, name: str, size: int, sha256: str) -> bool:
        return self.ledger.verified(f"{remote_dir.rstrip('/')}/{name}", size, sha256)

    def _run(self) -> None:
        while True:
            job = self.queue.get()
            try:
                if job is None:
                    return
                if self.error is None and not self.aborted:
                    self._upload(*job)
            except BaseException as error:  # noqa: BLE001 - handed to the producer
                self.error = error
            finally:
                self.queue.task_done()

    def _upload(self, files: list[Path], remote_dir: str, delete: bool) -> None:
        if remote_dir not in self.dirs:
            self.remote.ensure_dir(remote_dir)
            self.dirs.add(remote_dir)
        for local in files:
            size, sha = local.stat().st_size, file_sha256(local)
            if not self.uploaded(remote_dir, local.name, size, sha):
                push_verified(self.remote, self.watch, local, remote_dir, size, sha, self.log)
                self.ledger.record(f"{remote_dir.rstrip('/')}/{local.name}", size, sha)
                self.bytes_sent += size
                self.files_sent += 1
            if delete:
                local.unlink()

    def put(self, files: list[Path], remote_dir: str, delete: bool) -> None:
        while True:
            self.raise_error()
            try:
                self.queue.put((list(files), remote_dir, delete), timeout=1)
                return
            except queue.Full:
                continue

    def delete_remote(self, remote_dir: str, names: list[str]) -> None:
        """Delete remote files now (in the caller's thread) and forget them in the ledger: a stale manifest goes
        first when a pass is packed again with another fingerprint."""
        for name in names:
            path = f"{remote_dir.rstrip('/')}/{name}"
            self.remote.delete(path)
            self.ledger.forget(path)

    def abort(self) -> None:
        """After a fatal error: jobs still queued are dropped, not uploaded."""
        self.aborted = True

    def drain(self) -> None:
        self.queue.join()
        self.raise_error()

    def raise_error(self) -> None:
        if self.error is not None:
            raise RemoteError(f"upload failed: {self.error}") from self.error

    def close(self) -> None:
        if self.thread.is_alive():
            self.queue.put(None)
            self.thread.join()
