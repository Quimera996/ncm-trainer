"""scripts/m3_gpu_test/host_setup_hf.sh on CPU: the downloader against a local stand-in for the Hub (tree API with
pagination and file ids, resolve URLs with ranges, a token check, a CDN redirect), and the dry run of the full setup
(only the wheelhouse, never PyPI, never the token)."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

import pytest

from ncm_train.upstream import REPO_ROOT

SCRIPT = REPO_ROOT / "scripts" / "m3_gpu_test" / "host_setup_hf.sh"
REPO = "someone/staging"
TOKEN = "hf_test_secret_3141592653"
BIG = "m3/packed/train/code/pass-0/part-00000.tokens.bin.zst"
FILES = {
    "m3/packed/train/code/pass-0/manifest.json": b'{"parts": 2}\n',
    BIG: bytes(range(256)) * 400,
    "m3/packed/train/code/pass-0/part-00001.tokens.bin.zst": b"\x07" * 50_000,
    "m3/packed/validation/odd+name v1.txt": b"plus and space in the name\n",
    "m3/packed/validation/empty.txt": b"",
    "m3/env/requirements.txt": b"torch==2.15.0\n",
}
LFS_MIN = 10_000   # files this big are "LFS" in the listing (sha256 id), the others plain git blobs (sha1 id)


def entry(path: str, data: bytes) -> dict:
    item = {"type": "file", "path": path, "size": len(data),
            "oid": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()}
    if len(data) >= LFS_MIN:
        item["lfs"] = {"oid": hashlib.sha256(data).hexdigest(), "size": len(data), "pointerSize": 134}
        item["oid"] = hashlib.sha1(b"pointer " + path.encode()).hexdigest()   # the pointer's blob, not the data's
    return item


class Hub:
    """State shared by the fake Hub and its fake CDN: the files, per-path failures, and every request seen."""

    def __init__(self):
        self.files = dict(FILES)
        self.fail: dict[str, int] = {}     # path -> HTTP status answered on every resolve
        self.script: dict[str, list] = {}  # path -> (status, headers) answered once each, in order, before the file
        self.redirect: set[str] = set()    # paths the Hub sends to the CDN (another port)
        self.ignore_range = False
        self.requests: list[dict] = []
        self.cdn_port = 0
        self.endpoint = ""


def make_handler(hub: Hub, cdn: bool):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def do_GET(self):  # noqa: N802
            url = urlsplit(self.path)
            auth = self.headers.get("Authorization")
            if cdn:
                path = unquote(url.path.removeprefix("/cdn/"))
                hub.requests.append({"path": path, "range": self.headers.get("Range"), "auth": auth, "cdn": True})
                return self._file(path)
            if auth != f"Bearer {TOKEN}":
                return self._send(401, b"unauthorized")
            tree = f"/api/datasets/{REPO}/tree/main/"
            resolve = f"/datasets/{REPO}/resolve/main/"
            if url.path.startswith(tree):
                prefix = unquote(url.path[len(tree):])
                entries = [{"type": "directory", "path": prefix + "/train"}]
                entries += [entry(p, b) for p, b in sorted(hub.files.items()) if p.startswith(prefix + "/")]
                if len(entries) == 1:
                    return self._send(404, b"not found")
                half = len(entries) // 2   # two pages: the Link header must be followed
                if "cursor=1" in url.query:
                    return self._send(200, json.dumps(entries[half:]).encode())
                link = f'<http://{self.headers["Host"]}{url.path}?recursive=true&cursor=1>; rel="next"'
                return self._send(200, json.dumps(entries[:half]).encode(), {"Link": link})
            if url.path.startswith(resolve):
                quoted = url.path[len(resolve):]
                path = unquote(quoted)
                hub.requests.append({"path": path, "range": self.headers.get("Range"), "auth": auth, "cdn": False})
                if path in hub.fail:
                    return self._send(hub.fail[path], b"nope")
                if hub.script.get(path):
                    status, headers = hub.script[path].pop(0)
                    return self._send(status, b"later", headers)
                if path in hub.redirect:
                    return self._send(302, b"", {"Location": f"http://127.0.0.1:{hub.cdn_port}/cdn/{quoted}"})
                return self._file(path)
            return self._send(404, b"not found")

        def _file(self, path):
            data = hub.files.get(path)
            if data is None:
                return self._send(404, b"not found")
            ranged = self.headers.get("Range")
            if ranged and not hub.ignore_range:
                start = int(ranged.removeprefix("bytes=").split("-")[0])
                return self._send(206, data[start:], {"Content-Range": f"bytes {start}-{len(data) - 1}/{len(data)}"})
            return self._send(200, data)

        def _send(self, code, body, headers=None):
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

    return Handler


@pytest.fixture()
def hub():
    state = Hub()
    servers = [ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state, cdn)) for cdn in (False, True)]
    for server in servers:
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    state.cdn_port = servers[1].server_address[1]
    state.endpoint = f"http://127.0.0.1:{servers[0].server_address[1]}"
    yield state
    for server in servers:
        server.shutdown()
        server.server_close()


def start(args, tmp_path, endpoint="http://127.0.0.1:9", token=TOKEN, extra_env=None):
    env = {"PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin", "HOME": str(tmp_path / "home"),
           "HF_ENDPOINT": endpoint, "TMPDIR": str(tmp_path), "NCM_FETCH_BACKOFF": "0.01", "NCM_CURL_RETRY": "0",
           **(extra_env or {})}
    if token is not None:
        env["HF_TOKEN"] = token
    return subprocess.Popen(["bash", str(SCRIPT), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            env=env, start_new_session=True)


def run(args, tmp_path, endpoint="http://127.0.0.1:9", token=TOKEN, extra_env=None, timeout=60):
    proc = start(args, tmp_path, endpoint, token, extra_env)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)   # the script and every curl it started
        proc.communicate()
        raise
    return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)


def data_args(tmp_path, *more, python=sys.executable):
    return ["--repo", REPO, "--data", "--work", str(tmp_path / "work"), "--dir", str(tmp_path / "hf"),
            "--python", python, "--jobs", "3", *more]


def leave_part(tmp_path, nbytes=40_000):
    """What an interrupted run leaves: the first bytes of BIG in a part named after its current version."""
    sha = hashlib.sha256(FILES[BIG]).hexdigest()
    (tmp_path / "hf" / BIG).parent.mkdir(parents=True)
    (tmp_path / "hf" / f"{BIG}.{sha[:16]}.part").write_bytes(FILES[BIG][:nbytes])


def assert_data(hub, tmp_path):
    for path, data in hub.files.items():
        if path.startswith("m3/packed/"):
            assert (tmp_path / "hf" / path).read_bytes() == data, path
    assert not list((tmp_path / "hf").rglob("*.part"))


def test_the_script_parses():
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0


def test_fetch_downloads_resumes_and_then_skips(hub, tmp_path):
    # the downloader must not inherit the token: a Python that refuses to run when it does
    python = tmp_path / "python"
    python.write_text(f'#!/bin/sh\n[ -z "$HF_TOKEN" ] || {{ echo "token leaked" >&2; exit 9; }}\n'
                      f'exec {sys.executable} "$@"\n')
    python.chmod(0o755)
    leave_part(tmp_path)

    first = run(data_args(tmp_path, python=str(python)), tmp_path, hub.endpoint)
    assert first.returncode == 0, first.stderr
    assert_data(hub, tmp_path)
    assert {"path": BIG, "range": "bytes=40000-", "auth": f"Bearer {TOKEN}", "cdn": False} in hub.requests
    assert not any(r["path"].startswith("m3/env/") for r in hub.requests)   # --data fetches the data only
    assert (tmp_path / "work" / "packed").resolve() == (tmp_path / "hf" / "m3" / "packed").resolve()
    assert "5 files" in first.stdout

    hub.requests = []
    again = run(data_args(tmp_path), tmp_path, hub.endpoint)
    assert again.returncode == 0, again.stderr
    assert hub.requests == [] and "5 already here, 0 to verify, 0 to fetch" in again.stdout
    for result in (first, again):
        assert TOKEN not in result.stdout + result.stderr
    assert not list(tmp_path.glob("hf-header.*"))   # the header file is removed


def test_files_without_a_record_are_verified_not_fetched(hub, tmp_path):
    assert run(data_args(tmp_path), tmp_path, hub.endpoint).returncode == 0
    record = tmp_path / "hf" / ".fetched.jsonl"
    record.write_text('{"path": "m3/packed/cut by a cra')   # lost every line; the last one cut, no newline
    hub.requests = []
    result = run(data_args(tmp_path), tmp_path, hub.endpoint, extra_env={"NCM_FETCH_MARGIN_GB": "0"})
    assert result.returncode == 0, result.stderr
    assert "0 already here, 5 to verify, 0 to fetch (0.00 GB)" in result.stdout and hub.requests == []
    lines = record.read_text().splitlines()
    assert lines[0] == '{"path": "m3/packed/cut by a cra' and len(lines) == 6
    assert "5 already here" in run(data_args(tmp_path), tmp_path, hub.endpoint).stdout


def test_code_brings_the_tokenizer_and_links_it(hub, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(source)]
    subprocess.run([*git, "init", "-q", "-b", "gpu-test"], check=True)
    (source / "pyproject.toml").write_text("[project]\nname = 'x'\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
    subprocess.run([*git, "bundle", "create", "-q", str(tmp_path / "x.bundle"), "gpu-test"], check=True)
    hub.files["m3/code/ncm-trainer.bundle"] = (tmp_path / "x.bundle").read_bytes()
    tokenizer = {"bpe_vocab_32768.pickle": b"\x80vocab" * 3000, "bpe_merges_32768.pickle": b"merges",
                 "tokenizer.json": b"{}", "ncm-config.yaml": b"a: 1\n", "train.json": b"{}"}
    hub.files.update({f"m3/tokenizer/{name}": data for name, data in tokenizer.items()})
    args = ["--repo", REPO, "--code", "--work", str(tmp_path / "work"), "--python", sys.executable]

    result = run(args, tmp_path, hub.endpoint)
    assert result.returncode == 0, result.stderr
    link = tmp_path / "work" / "ncm-trainer" / "data" / "m3" / "tokenizer"
    assert link.is_symlink() and link.resolve() == (tmp_path / "work" / "hf" / "m3" / "tokenizer").resolve()
    assert {p.name: p.read_bytes() for p in link.iterdir()} == tokenizer
    assert (link.parents[2] / "pyproject.toml").is_file()

    link.unlink()
    link.mkdir()   # a real folder there is kept, with a warning
    again = run(args, tmp_path, hub.endpoint)
    assert again.returncode == 0, again.stderr
    assert "is a real folder" in again.stdout and not link.is_symlink()


def test_a_stale_part_and_a_changed_file_are_fetched_again(hub, tmp_path):
    assert run(data_args(tmp_path), tmp_path, hub.endpoint).returncode == 0
    # both files change on the Hub, same sizes; a part of some other version lies around
    small = "m3/packed/train/code/pass-0/manifest.json"
    hub.files[BIG] = bytes(reversed(FILES[BIG]))
    hub.files[small] = b'{"parts": 3}\n'
    stale = tmp_path / "hf" / f"{BIG}.0123456789abcdef.part"
    stale.write_bytes(b"x" * 30_000)
    hub.requests = []
    result = run(data_args(tmp_path), tmp_path, hub.endpoint)
    assert result.returncode == 0, result.stderr
    assert_data(hub, tmp_path)
    assert sorted(r["path"] for r in hub.requests) == sorted([BIG, small])
    assert all(r["range"] is None for r in hub.requests)   # nothing resumed from the stale part
    assert not stale.exists()


def test_a_server_that_ignores_ranges(hub, tmp_path):
    hub.ignore_range = True
    leave_part(tmp_path)
    result = run(data_args(tmp_path), tmp_path, hub.endpoint)
    assert result.returncode == 0, result.stderr
    assert_data(hub, tmp_path)


def test_the_cdn_redirect_gets_no_token(hub, tmp_path):
    hub.redirect = {BIG}
    result = run(data_args(tmp_path), tmp_path, hub.endpoint)
    assert result.returncode == 0, result.stderr
    assert_data(hub, tmp_path)
    [cdn] = [r for r in hub.requests if r["cdn"]]
    assert cdn["path"] == BIG and cdn["auth"] is None


@pytest.mark.parametrize(("status", "requests"), [(404, 1), (503, 5)])
def test_a_persistent_failure_stops_fast(hub, tmp_path, status, requests):
    hub.fail = {BIG: status}   # 404: fatal at once; 503: retried, then fatal
    start = time.monotonic()
    result = run(data_args(tmp_path), tmp_path, hub.endpoint)
    assert result.returncode == 1 and f"HTTP {status}" in result.stderr
    assert time.monotonic() - start < 20
    assert sum(r["path"] == BIG for r in hub.requests) == requests
    assert not (tmp_path / "hf" / BIG).exists()


def test_curl_waits_out_a_429(hub, tmp_path):
    """curl's own retry honours Retry-After; the script's retry would wait 30 s and more."""
    hub.script = {BIG: [(429, {"Retry-After": "1"}), (429, {"Retry-After": "1"})]}
    start_time = time.monotonic()
    result = run(data_args(tmp_path), tmp_path, hub.endpoint,
                 extra_env={"NCM_CURL_RETRY": "5", "NCM_FETCH_BACKOFF": "30"})
    assert result.returncode == 0, result.stderr
    assert_data(hub, tmp_path)
    assert sum(r["path"] == BIG for r in hub.requests) == 3
    assert 1.5 < time.monotonic() - start_time < 15


def test_ctrl_c_stops_the_retries(hub, tmp_path):
    hub.fail = {BIG: 503}   # retried every 1, 2, 4, 8 s
    proc = start(data_args(tmp_path), tmp_path, hub.endpoint, extra_env={"NCM_FETCH_BACKOFF": "1"})
    deadline = time.monotonic() + 20
    while not any(r["path"] == BIG for r in hub.requests):
        assert time.monotonic() < deadline and proc.poll() is None
        time.sleep(0.05)
    time.sleep(0.3)   # the worker is now waiting for its next attempt
    seen = len(hub.requests)
    os.killpg(proc.pid, signal.SIGINT)
    start_time = time.monotonic()
    try:
        proc.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise
    assert time.monotonic() - start_time < 3 and proc.returncode != 0
    time.sleep(1.2)   # past the next retry: nothing may come
    assert len(hub.requests) == seen


def test_not_enough_disk_fails_before_downloading(hub, tmp_path):
    result = run(data_args(tmp_path), tmp_path, hub.endpoint, extra_env={"NCM_FETCH_MARGIN_GB": "1e9"})
    assert result.returncode != 0 and "not enough disk" in result.stderr
    assert hub.requests == []


def test_a_refused_token_fails_loudly(hub, tmp_path):
    result = run(data_args(tmp_path), tmp_path, hub.endpoint, token="hf_wrong_token_271828")
    assert result.returncode != 0
    assert "token was refused" in result.stderr and "hf_wrong_token_271828" not in result.stdout + result.stderr


def test_the_token_file_wins_over_hf_token(hub, tmp_path):
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN + "\n")
    result = run(data_args(tmp_path, "--token-file", str(token_file)), tmp_path, hub.endpoint,
                 token="hf_wrong_token_271828")
    assert result.returncode == 0, result.stderr
    assert_data(hub, tmp_path)


def test_a_missing_prefix_fails(hub, tmp_path):
    result = run(data_args(tmp_path, "--root", "m4"), tmp_path, hub.endpoint)
    assert result.returncode != 0 and "nothing at m4/packed" in result.stderr


def test_bad_arguments_are_refused(tmp_path):
    assert "no repo" in run(["--data"], tmp_path).stderr
    assert "no token" in run(["--repo", REPO, "--data"], tmp_path, token=None).stderr
    for jobs in ("0", "-2", "x", ""):
        assert "positive integer" in run(["--repo", REPO, "--jobs", jobs], tmp_path).stderr


def test_dry_run_installs_from_the_wheelhouse_only(tmp_path):
    result = run(["--repo", REPO, "--dry-run", "--expect-sm", "sm_120"], tmp_path)
    assert result.returncode == 0, result.stderr
    out = result.stdout
    commands = [line for line in out.splitlines() if line.startswith("+ ")]
    installs = [c for c in commands if "pip install" in c]
    assert len(installs) == 2
    wheels = str(tmp_path / "home" / "m3test" / "hf" / "m3" / "env" / "wheels")
    for command in installs:
        assert command.startswith("+ uv pip install --offline --no-index --find-links " + wheels)
    assert installs[1].endswith("--no-deps -e " + str(tmp_path / "home" / "m3test" / "ncm-trainer"))
    for fetched in ("m3/code", "m3/tokenizer", "m3/env", "m3/packed"):
        assert any(c.startswith(f"+ fetch {fetched} ") for c in commands), fetched
    assert any("uv run --offline" in c for c in commands)   # run_all.sh's `uv run` must need nothing
    assert any("gpu_check.py" in c for c in commands) and "EXPECT_SM=sm_120" in out
    for banned in ("pypi", "--index-url", "--extra-index-url", "uv sync", "uvx", "hf download"):
        assert banned not in out, banned
    assert TOKEN not in out + result.stderr
