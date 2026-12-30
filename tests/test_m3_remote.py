"""Uploading packed parts: verified copies, ledger, local delete, memory pauses, reconnect rules (fake remote only)."""

from __future__ import annotations

import json
import signal
import subprocess
from pathlib import Path

import pytest

from m3fixtures import FakeRemote
from ncm_train.m3data.remote import (
    MemoryWatch,
    RemoteError,
    RemoteSettings,
    SshRemote,
    Uploader,
    UploadLedger,
    file_sha256,
)

DEST = "/data/packed"


def settings(**kw) -> RemoteSettings:
    return RemoteSettings(**({"host": "user@host", "dest": DEST, "control_path": "/tmp/ctl", "identity": "/k",
                              "known_hosts": "/kh"} | kw))


@pytest.mark.parametrize("dest", ["/tmp/x", "/var/tmp/a", "/dev/shm/a", "relative/x", "/data/../tmp", "/srv/scratch/p",
                                  "//tmp/x", "/", "/data", "/data/a b", "/data/a;rm", "/data/$(id)", "/data/./x",
                                  "/data/x/", "/data/`id`"])
def test_forbidden_destinations(dest):
    with pytest.raises(RemoteError):
        SshRemote(settings(dest=dest, forbidden=("/srv/scratch",)), run=lambda *a, **k: None)


def test_commands_use_the_master_only():
    r = SshRemote(settings(), run=lambda *a, **k: None)
    cmd = r.rsync_cmd(Path("/x/part-00000.prev.npy"), f"{DEST}/train/code/pass-0")
    assert "--bwlimit=12000" in cmd and "--rsync-path=nice -n 19 ionice -c3 rsync" in cmd and "--partial" in cmd
    assert "ControlMaster=no" in cmd[cmd.index("-e") + 1] and "ProxyCommand=false" in cmd[cmd.index("-e") + 1]
    assert cmd[-1] == f"user@host:{DEST}/train/code/pass-0/"
    assert "ServerAliveInterval=30" in r.master_cmd()
    with pytest.raises(RemoteError, match="outside"):
        r.ensure_dir("/data/other")
    with pytest.raises(RemoteError, match="plain"):
        r.delete(f"{DEST}/../x")


class FakeSsh:
    """subprocess.run for SshRemote: a master that is alive or not, scripts that succeed or time out."""

    def __init__(self, alive: list[bool], open_ok: bool = True, timeout: bool = False):
        self.alive = list(alive)
        self.open_ok = open_ok
        self.timeout = timeout
        self.calls: list[list[str]] = []

    def __call__(self, cmd, input=None, capture_output=False, text=False, timeout=None):
        self.calls.append(cmd)
        if "-O" in cmd and "check" in cmd:
            ok = self.alive.pop(0) if len(self.alive) > 1 else self.alive[0]
            return subprocess.CompletedProcess(cmd, 0 if ok else 255, "", "")
        if "ControlMaster=yes" in cmd:
            if self.open_ok:
                self.alive = [True]
            return subprocess.CompletedProcess(cmd, 0 if self.open_ok else 255, "", "refused")
        if self.timeout:
            raise subprocess.TimeoutExpired(cmd, timeout)
        return subprocess.CompletedProcess(cmd, 0, "1234\n", "")


def test_reconnect_waits_and_is_limited():
    sleeps: list[float] = []
    fake = FakeSsh([True])
    r = SshRemote(settings(max_reconnects=2, reconnect_wait_seconds=600), run=fake, sleep=sleeps.append)
    r.open()
    assert r.mem_available_mb() == 1234
    fake.alive = [False]
    assert r.mem_available_mb() == 1234  # one reconnect after 600 s
    assert sleeps == [600]
    fake.alive, fake.open_ok = [False], False
    with pytest.raises(RemoteError):
        r.mem_available_mb()
    assert sleeps == [600, 600]
    with pytest.raises(RemoteError, match="used up"):
        r.mem_available_mb()  # max_reconnects reached: no third attempt
    assert sleeps == [600, 600]


def test_script_timeout_is_an_error():
    r = SshRemote(settings(), run=FakeSsh([True], timeout=True), sleep=lambda s: None)
    with pytest.raises(RemoteError, match="timed out"):
        r.bash("true\n", timeout=1)


def test_no_master_and_no_key_is_refused():
    r = SshRemote(settings(identity=None), run=FakeSsh([False]), sleep=lambda s: None)
    with pytest.raises(RemoteError, match="identity"):
        r.open()


def make_files(tmp_path, n=3):
    files = []
    for i in range(n):
        f = tmp_path / f"part-{i:05d}.prev.npy"
        f.write_bytes(bytes([i]) * (100 + i))
        files.append(f)
    return files


def test_upload_verifies_records_and_deletes(tmp_path):
    remote = FakeRemote(tmp_path / "remote")
    ledger = UploadLedger(tmp_path / "ledger.json")
    up = Uploader(remote, ledger, log=lambda *_: None)
    (tmp_path / "local").mkdir()
    files = make_files(tmp_path / "local")
    shas = {f.name: file_sha256(f) for f in files}
    remote.corrupt_next.add(files[1].name)  # a same-size bad copy: deleted, copied again by content
    up.put(files, f"{DEST}/test/code/pass-0", delete=True)
    up.drain()
    up.close()
    assert not any(f.exists() for f in files)
    for name, sha in shas.items():
        assert file_sha256(remote._path(f"{DEST}/test/code/pass-0/{name}")) == sha
        assert ledger.verified(f"{DEST}/test/code/pass-0/{name}", remote._path(f"{DEST}/test/code/pass-0/{name}")
                               .stat().st_size, sha)
    assert remote.checksum_puts == [files[1].name] and len(remote.deleted) == 1
    assert json.loads((tmp_path / "ledger.json").read_text())["files"]


def test_a_second_bad_copy_stops_the_upload(tmp_path):
    remote = FakeRemote(tmp_path / "remote")
    up = Uploader(remote, UploadLedger(tmp_path / "ledger.json"), log=lambda *_: None)
    (tmp_path / "l").mkdir()
    files = make_files(tmp_path / "l", 1)
    remote.corrupt_always.add(files[0].name)
    up.put(files, f"{DEST}/x", delete=True)
    with pytest.raises(RemoteError, match="failed twice"):
        up.drain()
    up.close()
    assert files[0].exists()  # nothing is deleted locally without a verified copy


def test_ledger_skips_verified_copies(tmp_path):
    remote = FakeRemote(tmp_path / "remote")
    ledger = UploadLedger(tmp_path / "ledger.json")
    (tmp_path / "l").mkdir()
    files = make_files(tmp_path / "l", 2)
    up = Uploader(remote, ledger, log=lambda *_: None)
    up.put(files, f"{DEST}/x", delete=False)
    up.drain()
    n = len(remote.puts)
    up.put(files, f"{DEST}/x", delete=False)
    up.drain()
    up.close()
    assert len(remote.puts) == n and up.files_sent == 2


class Proc:
    pid = 0

    def poll(self):
        return None


def test_memory_watch_pauses_and_resumes(monkeypatch):
    remote = FakeRemote(Path("/nonexistent"), memory=[5000, 900, 1200, 1600])
    signals = []
    monkeypatch.setattr("os.kill", lambda pid, sig: signals.append(sig))
    watch = MemoryWatch(remote, 1000, 1500, interval=60, log=lambda *_: None)
    watch.set_process(Proc())
    watch.tick()
    assert not watch.paused
    watch.tick()
    assert watch.paused and watch.pauses == 1
    watch.tick()
    assert watch.paused  # 1200 is not above 1500
    watch.tick()
    assert not watch.paused
    assert signals == [signal.SIGSTOP, signal.SIGCONT]


def test_rsync_target_is_a_plain_unquoted_path():
    r = SshRemote(settings(), run=lambda *a, **k: None)
    cmd = r.rsync_cmd(Path("/x/a.npy"), f"{DEST}/train/code/pass-1")
    assert cmd[-3:] == ["--", "/x/a.npy", f"user@host:{DEST}/train/code/pass-1/"] and "--timeout=300" in cmd
    with pytest.raises(RemoteError):
        r.rsync_cmd(Path("/x/a.npy"), f"{DEST}/train/code name")


@pytest.mark.parametrize("host", ["-oProxyCommand=evil", "user@host;id", "a b"])
def test_bad_hosts(host):
    with pytest.raises(RemoteError, match="host"):
        SshRemote(settings(host=host), run=lambda *a, **k: None)


def test_slow_checks_are_enforced():
    with pytest.raises(RemoteError, match="monitor_seconds"):
        SshRemote(settings(monitor_seconds=5), run=lambda *a, **k: None)
    with pytest.raises(RemoteError, match="reconnect_wait_seconds"):
        SshRemote(settings(reconnect_wait_seconds=60), run=lambda *a, **k: None)
    with pytest.raises(RemoteError, match="interval"):
        MemoryWatch(FakeRemote(Path("/x")), 1000, 1500, interval=5)


def test_a_reused_master_stays_open_and_a_stale_socket_is_removed(tmp_path):
    fake = FakeSsh([True])
    r = SshRemote(settings(control_path=str(tmp_path / "ctl")), run=fake, sleep=lambda s: None)
    r.open()
    r.close()
    assert not any("exit" in c for c in fake.calls)  # not ours: not ended
    socket = tmp_path / "ctl"
    socket.write_text("")  # a socket file left by a dead master
    fake = FakeSsh([False])
    r = SshRemote(settings(control_path=str(socket)), run=fake, sleep=lambda s: None)
    r.open()
    assert not socket.exists()  # removed before the new master was opened
    r.close()
    assert any("exit" in c for c in fake.calls)  # ours: ended


def test_corrupt_ledger_is_a_clear_error(tmp_path):
    (tmp_path / "ledger.json").write_text("{not json")
    with pytest.raises(RemoteError, match="unreadable"):
        UploadLedger(tmp_path / "ledger.json")
    ledger = UploadLedger(tmp_path / "ok.json")
    ledger.record(f"{DEST}/a", 1, "x")
    ledger.forget(f"{DEST}/a")
    assert not UploadLedger(tmp_path / "ok.json").verified(f"{DEST}/a", 1, "x")


class StoppingRemote(FakeRemote):
    """put runs a real child process (as rsync would) and waits for it; memory checks fail on demand."""

    def __init__(self, root, memory):
        super().__init__(root, memory)
        self.fail_checks = False
        self.started = __import__("threading").Event()
        self.child = None

    def mem_available_mb(self):
        if self.fail_checks:
            raise RemoteError("no answer")
        return super().mem_available_mb()

    def put(self, local, remote_dir, on_start, checksum=False):
        self.child = subprocess.Popen(["sleep", "60"])
        on_start(self.child)
        self.started.set()
        code = self.child.wait()
        on_start(None)
        if code != 0:
            raise RemoteError(f"rsync {local.name} failed ({code})")


@pytest.mark.parametrize("cause", ["checks", "ceiling"])
def test_a_stopped_copy_is_resumed_and_killed_when_the_watch_gives_up(tmp_path, monkeypatch, cause):
    import time

    import ncm_train.m3data.remote as remote_mod

    monkeypatch.setattr(remote_mod, "MIN_MONITOR_SECONDS", 0)
    remote = StoppingRemote(tmp_path / "remote", memory=[5000])
    now = [0.0]
    watch = MemoryWatch(remote, 1000, 1500, interval=0.05, log=lambda *_: None, max_pause_seconds=100,
                        clock=lambda: now[0])
    up = Uploader(remote, UploadLedger(tmp_path / "ledger.json"), watch, log=lambda *_: None)
    (tmp_path / "l").mkdir()
    files = make_files(tmp_path / "l", 1)
    up.put(files, f"{DEST}/x", delete=True)
    assert remote.started.wait(5)
    remote.memory = [500]  # low memory: the running copy is stopped
    watch.tick()
    assert watch.paused
    watch.start()
    time.sleep(0.2)
    assert remote.child.poll() is None  # stopped, not ended
    if cause == "checks":
        remote.fail_checks = True  # three failed checks
    else:
        now[0] = 1000.0  # paused longer than the ceiling
    with pytest.raises(RemoteError):
        up.drain()
    assert remote.child.poll() is not None  # the stopped child was resumed and killed
    watch.close()
    up.close()
    assert files[0].exists()


def test_abort_drops_queued_jobs(tmp_path):
    remote = FakeRemote(tmp_path / "remote")
    up = Uploader(remote, UploadLedger(tmp_path / "ledger.json"), log=lambda *_: None)
    up.abort()
    (tmp_path / "l").mkdir()
    up.put(make_files(tmp_path / "l", 2), f"{DEST}/x", delete=True)
    up.drain()
    up.close()
    assert remote.puts == []
