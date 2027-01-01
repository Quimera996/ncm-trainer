"""scripts/m3_gpu_test/host_setup_hf.sh on CPU: the downloader against a local stand-in for the Hub (tree API with
pagination, resolve URLs with ranges and a token check), and the dry run of the full setup (only the wheelhouse,
never PyPI, never the token)."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

import pytest

from ncm_train.upstream import REPO_ROOT

SCRIPT = REPO_ROOT / "scripts" / "m3_gpu_test" / "host_setup_hf.sh"
REPO = "someone/staging"
TOKEN = "hf_test_secret_3141592653"
FILES = {
    "m3/packed/train/code/pass-0/manifest.json": b'{"parts": 2}\n',
    "m3/packed/train/code/pass-0/part-00000.tokens.bin.zst": bytes(range(256)) * 400,
    "m3/packed/train/code/pass-0/part-00001.tokens.bin.zst": b"\x07" * 50_000,
    "m3/packed/validation/odd+name v1.txt": b"plus and space in the name\n",
    "m3/packed/validation/empty.txt": b"",
    "m3/env/requirements.txt": b"torch==2.15.0\n",
}


class FakeHub(BaseHTTPRequestHandler):
    requests: list[tuple[str, str | None]] = []

    def log_message(self, *args):  # quiet
        pass

    def do_GET(self):  # noqa: N802
        url = urlsplit(self.path)
        if self.headers.get("Authorization") != f"Bearer {TOKEN}":
            return self._send(401, b"unauthorized")
        tree = f"/api/datasets/{REPO}/tree/main/"
        resolve = f"/datasets/{REPO}/resolve/main/"
        if url.path.startswith(tree):
            prefix = unquote(url.path[len(tree):])
            entries = [{"type": "directory", "path": prefix + "/train"}]
            entries += [{"type": "file", "path": p, "size": len(b)} for p, b in sorted(FILES.items())
                        if p.startswith(prefix + "/")]
            if len(entries) == 1:
                return self._send(404, b"not found")
            page = 0 if "cursor=1" not in url.query else 1   # two pages: the Link header must be followed
            half = len(entries) // 2
            body = json.dumps(entries[:half] if page == 0 else entries[half:]).encode()
            headers = {}
            if page == 0:
                host = self.headers["Host"]
                headers["Link"] = f'<http://{host}{url.path}?recursive=true&cursor=1>; rel="next"'
            return self._send(200, body, headers)
        if url.path.startswith(resolve):
            path = unquote(url.path[len(resolve):])
            FakeHub.requests.append((path, self.headers.get("Range")))
            data = FILES.get(path)
            if data is None:
                return self._send(404, b"not found")
            ranged = self.headers.get("Range")
            if ranged:
                start = int(ranged.removeprefix("bytes=").split("-")[0])
                return self._send(206, data[start:], {"Content-Range": f"bytes {start}-{len(data) - 1}/{len(data)}"})
            return self._send(200, data)
        return self._send(404, b"not found")

    def _send(self, code, body, headers=None):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def hub():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeHub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    FakeHub.requests = []
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def run(args, tmp_path, endpoint="http://127.0.0.1:9", token=TOKEN):
    env = {"PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin", "HOME": str(tmp_path / "home"),
           "HF_ENDPOINT": endpoint, "TMPDIR": str(tmp_path)}
    if token is not None:
        env["HF_TOKEN"] = token
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, env=env, timeout=120)


def test_the_script_parses():
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0


def test_fetch_downloads_resumes_and_then_skips(hub, tmp_path):
    work, dest = tmp_path / "work", tmp_path / "hf"
    args = ["--repo", REPO, "--data", "--work", str(work), "--dir", str(dest), "--python", sys.executable,
            "--jobs", "3"]
    # an interrupted earlier run left half of one part
    big = "m3/packed/train/code/pass-0/part-00000.tokens.bin.zst"
    (dest / big).parent.mkdir(parents=True)
    (dest / (big + ".part")).write_bytes(FILES[big][:40_000])

    first = run(args, tmp_path, hub)
    assert first.returncode == 0, first.stderr
    for path, data in FILES.items():
        if path.startswith("m3/packed/"):
            assert (dest / path).read_bytes() == data, path
    assert not list(dest.rglob("*.part"))
    assert (big, "bytes=40000-") in FakeHub.requests                      # resumed, not fetched again
    assert not any(p.startswith("m3/env/") for p, _ in FakeHub.requests)  # --data fetches the data only
    assert (work / "packed").resolve() == (dest / "m3" / "packed").resolve()
    assert "5 files" in first.stdout and "data:" in first.stdout

    FakeHub.requests = []
    again = run(args, tmp_path, hub)
    assert again.returncode == 0, again.stderr
    assert FakeHub.requests == [] and "5 already here, 0 to fetch" in again.stdout
    for result in (first, again):
        assert TOKEN not in result.stdout + result.stderr
    assert not list(tmp_path.glob("hf-header.*"))                         # the header file is removed


def test_a_refused_token_fails_loudly(hub, tmp_path):
    result = run(["--repo", REPO, "--data", "--work", str(tmp_path / "w"), "--python", sys.executable], tmp_path,
                 hub, token="hf_wrong_token_271828")
    assert result.returncode != 0
    assert "token was refused" in result.stderr and "hf_wrong_token_271828" not in result.stdout + result.stderr


def test_a_missing_prefix_fails(hub, tmp_path):
    result = run(["--repo", REPO, "--data", "--root", "m4", "--work", str(tmp_path / "w"), "--python",
                  sys.executable], tmp_path, hub)
    assert result.returncode != 0 and "nothing at m4/packed" in result.stderr


def test_no_repo_or_no_token_is_refused(tmp_path):
    assert "no repo" in run(["--data"], tmp_path).stderr
    assert "no token" in run(["--repo", REPO, "--data"], tmp_path, token=None).stderr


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
    for fetched in ("m3/code", "m3/env", "m3/packed"):
        assert any(c.startswith(f"+ fetch {fetched} ") for c in commands), fetched
    assert any("uv run --offline" in c for c in commands)          # run_all.sh's `uv run` must need nothing
    assert any("gpu_check.py" in c for c in commands) and "EXPECT_SM=sm_120" in out
    for banned in ("pypi", "--index-url", "--extra-index-url", "uv sync", "uvx", "hf download"):
        assert banned not in out, banned
    assert TOKEN not in out + result.stderr
