"""Chunk 1: streaming reads of a train-ready split, local and over a fake SSH ControlMaster."""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path

import numpy as np
import pytest

from m3fixtures import ruby_repo, tiny_tokenizer, tokenizer_record, write_split
from ncm_train.m3data import trainready
from ncm_train.m3data.bpe import PathEncoder
from ncm_train.m3data.source import LocalSource, SourceError, SshSource
from ncm_train.m3data.trainready import TrainReadyError, TrainReadySplit
from ncm_train.m3data.zstd import ZstdError


@pytest.fixture
def data(tmp_path):
    root = tmp_path / "train-ready"
    tok_dir, size = tiny_tokenizer(root)
    encoder = PathEncoder.from_dir(tok_dir, size)
    rows = []
    for i in range(12):
        rows += ruby_repo("test", f"owner/repo{i}", extra=i % 3)
    manifest = write_split(root, "ruby", "test", rows, tokenizer_record(tok_dir, size), encoder, chunks=3)
    return root, encoder, rows, manifest


def texts_by_key(rows):
    return {(r["source"], r["shard"], r["row"]): r["text"] for r in rows}


def read_all(split, encoder):
    return list(split.iter_files(("repo_id", "path", "source", "shard", "row")))


def test_round_trip_and_global_offsets(data):
    root, encoder, rows, manifest = data
    split = TrainReadySplit(LocalSource(root), "ruby", "test")
    assert len(split.chunks) == 3 and split.n_files == len(rows)
    records = read_all(split, encoder)
    texts = texts_by_key(rows)
    assert len(records) == len(rows)
    for r in records:
        m = r.meta
        assert encoder.decode(r.tokens).decode() == texts[(m["source"], m["shard"], m["row"])]
    # global offsets: the starts of the concatenated chunk streams
    offsets = split.global_offsets()
    assert [r.start for r in records] == offsets[:-1].tolist()
    assert offsets[-1] == manifest["tokens"]
    assert [r.index for r in records] == list(range(len(rows)))
    index = split.index()
    assert index.column("start").to_pylist() == offsets[:-1].tolist()
    assert index.column("path").to_pylist() == [r.meta["path"] for r in records]
    # starts follow from the chunk bases: the second chunk starts after the first one's tokens
    second = next(c for c in split.chunks if c.index == 1)
    assert second.token_base == split.chunks[0].tokens


def test_order_is_the_written_order(data):
    root, encoder, rows, _ = data
    split = TrainReadySplit(LocalSource(root), "ruby", "test")
    from ncm_train.m3data.order import stream_key

    keys = [stream_key(2027, f"repo\n{r.meta['repo_id']}", r.meta["path"]) for r in read_all(split, encoder)]
    assert keys == sorted(keys)


def test_small_read_blocks_still_round_trip(data, monkeypatch):
    root, encoder, rows, _ = data
    monkeypatch.setattr(trainready, "READ_BLOCK_TOKENS", 7)
    split = TrainReadySplit(LocalSource(root), "ruby", "test")
    texts = texts_by_key(rows)
    for r in read_all(split, encoder):
        assert encoder.decode(r.tokens).decode() == texts[(r.meta["source"], r.meta["shard"], r.meta["row"])]


def corrupt(path: Path, at: int = 40):
    data = bytearray(path.read_bytes())
    data[at % len(data)] ^= 0xFF
    path.write_bytes(bytes(data))


def test_corrupt_token_file_fails_the_read(data):
    root, encoder, _, _ = data
    corrupt(root / "ruby/test/chunk-00001.tokens.bin.zst", 30)
    split = TrainReadySplit(LocalSource(root), "ruby", "test")
    with pytest.raises((TrainReadyError, ZstdError)):
        read_all(split, encoder)


def test_token_file_swapped_for_another_valid_one_fails_on_sha(data):
    root, encoder, _, manifest = data
    d = root / "ruby/test"
    # a valid zstd stream with the right length but other content
    from ncm_train.m3data.zstd import compress_bytes, decompress_bytes

    raw = bytearray(decompress_bytes((d / "chunk-00000.tokens.bin.zst").read_bytes()))
    raw[0] ^= 1
    (d / "chunk-00000.tokens.bin.zst").write_bytes(compress_bytes(bytes(raw)))
    split = TrainReadySplit(LocalSource(root), "ruby", "test")
    with pytest.raises(TrainReadyError, match="SHA-256"):
        read_all(split, encoder)


def test_unchecked_read_skips_sha(data):
    root, encoder, _, manifest = data
    d = root / "ruby/test"
    m = json.loads((d / "manifest.json").read_text())
    m["chunks"][0]["files"]["chunk-00000.tokens.bin.zst"]["sha256"] = "0" * 64
    (d / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(TrainReadyError):
        read_all(TrainReadySplit(LocalSource(root), "ruby", "test"), encoder)
    assert len(read_all(TrainReadySplit(LocalSource(root), "ruby", "test", verify=False), encoder)) == m["files"]


def test_corrupt_index_and_offsets_are_refused(data):
    root, encoder, _, _ = data
    corrupt(root / "ruby/test/chunk-00002.index.parquet", 100)
    split = TrainReadySplit(LocalSource(root), "ruby", "test")
    with pytest.raises(TrainReadyError, match="index.parquet"):
        split.index()
    corrupt(root / "ruby/test/chunk-00001.offsets.npy.zst", 20)
    with pytest.raises(TrainReadyError, match="offsets.npy.zst"):
        split.chunk_offsets(split.chunks[1])


def test_manifest_for_another_split_is_refused(data):
    root, *_ = data
    (root / "ruby/validation").mkdir()
    (root / "ruby/validation/manifest.json").write_text((root / "ruby/test/manifest.json").read_text())
    with pytest.raises(TrainReadyError, match="manifest is for ruby/test"):
        TrainReadySplit(LocalSource(root), "ruby", "validation")


def test_stopping_early_does_not_hang(data):
    root, encoder, _, _ = data
    split = TrainReadySplit(LocalSource(root), "ruby", "test")
    it = split.iter_files()
    next(it)
    it.close()


# --------------------------------------------------------------------------------------------
# fake SSH: commands go to the local folder; no network
# --------------------------------------------------------------------------------------------
class FakeSsh:
    """Plays `ssh -S <socket> ... host bash -s` (script on stdin) on a local mirror of the remote root."""

    def __init__(self, remote_root: str, local_root: Path, alive: bool = True):
        self.remote_root = remote_root
        self.local_root = local_root
        self.alive = alive
        self.commands: list[list[str]] = []
        self.scripts: list[str] = []

    def _local(self, script: str) -> tuple[str, Path]:
        words = shlex.split(script)
        assert words[:4] == ["exec", "nice", "-n", "19"] or words[0] == "test", script
        path = words[-1] if words[0] == "exec" else words[2]
        assert path.startswith(self.remote_root + "/")
        return words[0], self.local_root / path[len(self.remote_root) + 1:]

    def run(self, cmd, input=None, capture_output=False, text=False, timeout=None):
        self.commands.append(cmd)
        if "-O" in cmd:
            code = 0 if self.alive else 255
            return subprocess.CompletedProcess(cmd, code, "" if text else b"", "")
        self._check_client(cmd)
        script = input.decode()
        self.scripts.append(script)
        kind, path = self._local(script)
        if kind == "test":
            return subprocess.CompletedProcess(cmd, 0, b"yes\n" if path.is_file() else b"no\n", b"")
        if not path.is_file():
            return subprocess.CompletedProcess(cmd, 1, b"", b"cat: no such file")
        return subprocess.CompletedProcess(cmd, 0, path.read_bytes(), b"")

    def popen(self, cmd, stdin=None, stdout=None, stderr=None, bufsize=-1):
        self.commands.append(cmd)
        self._check_client(cmd)
        fake = self

        class Process:
            def __init__(self):
                self.stdin = Writer()
                self.stdout = None
                self.stderr = None

            def wait(self, timeout=None):
                return 0

            def kill(self):
                pass

        class Writer:
            def __init__(self):
                self.data = b""

            def write(self, data):
                self.data += data

            def close(self):
                script = self.data.decode()
                fake.scripts.append(script)
                _, path = fake._local(script)
                process.stdout = open(path, "rb")

        process = Process()
        return process

    @staticmethod
    def _check_client(cmd):
        assert cmd[0] == "ssh" and cmd[1] == "-S"
        for opt in ("ControlMaster=no", "ProxyCommand=false", "BatchMode=yes"):
            assert opt in cmd
        assert cmd[-2:] == ["bash", "-s"]


def test_ssh_source_reads_the_same(data):
    root, encoder, rows, _ = data
    fake = FakeSsh("/data/train-ready", root)
    source = SshSource("user@host", "/tmp/ctl-socket", "/data/train-ready", run=fake.run, popen=fake.popen,
                       mux=False)
    split = TrainReadySplit(source, "ruby", "test")
    remote = read_all(split, encoder)
    local = read_all(TrainReadySplit(LocalSource(root), "ruby", "test"), encoder)
    def flat(records):
        return [(r.start, r.meta, r.tokens.tolist()) for r in records]

    assert flat(remote) == flat(local)
    assert source.exists("ruby/test/manifest.json") and not source.exists("ruby/test/nope")
    # one master check, then only multiplexed read-only sessions
    assert sum("-O" in c for c in fake.commands) == 1
    assert all(s.startswith("exec nice -n 19 ionice -c3 cat -- ") or s.startswith("test -f ") for s in fake.scripts)


def test_ssh_source_needs_a_live_master(data):
    root, *_ = data
    fake = FakeSsh("/r", root, alive=False)
    with pytest.raises(SourceError, match="no live SSH ControlMaster"):
        SshSource("user@host", "/tmp/ctl-socket", "/r", run=fake.run, popen=fake.popen)


def test_ssh_source_refuses_paths_outside_the_root(data):
    root, *_ = data
    fake = FakeSsh("/r", root)
    source = SshSource("user@host", "/tmp/ctl", "/r", run=fake.run, popen=fake.popen)
    with pytest.raises(SourceError):
        source.read_bytes("../etc/passwd")
    with pytest.raises(SourceError):
        source.read_bytes("/etc/passwd")


def test_token_reader_rejects_a_short_stream(data):
    root, encoder, _, _ = data
    d = root / "ruby/test"
    m = json.loads((d / "manifest.json").read_text())
    m["chunks"][0]["tokens"] += 5
    m["tokens"] += 5
    (d / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(TrainReadyError):
        read_all(TrainReadySplit(LocalSource(root), "ruby", "test", verify=False), encoder)


def test_file_without_eos_is_refused(data, monkeypatch):
    root, encoder, _, _ = data
    split = TrainReadySplit(LocalSource(root), "ruby", "test", verify=False)
    original = split.chunk_index

    def shifted(chunk, columns=None):
        import pyarrow as pa

        table = original(chunk, columns)
        n = table.column("n_tokens").to_numpy().copy()
        n[0] -= 1
        n[1] += 1  # offsets now disagree; the reader refuses before reading
        return table.set_column(table.schema.get_field_index("n_tokens"), "n_tokens", pa.array(n))

    monkeypatch.setattr(split, "chunk_index", shifted)
    with pytest.raises(TrainReadyError, match="offsets disagree"):
        read_all(split, encoder)


# --------------------------------------------------------------------------------------------
# the shared read session (MUX_SERVER), run by a local bash instead of ssh
# --------------------------------------------------------------------------------------------
def local_bash(sessions: list):
    """popen that runs the session's bash script locally (the remote is this machine); counts sessions."""

    def popen(cmd, **kwargs):
        FakeSsh._check_client(cmd)
        sessions.append(cmd)
        return subprocess.Popen(["bash", "-s"], **kwargs)

    return popen


def test_streams_share_one_session(data):
    root, encoder, rows, _ = data
    fake = FakeSsh(str(root), root)
    sessions: list = []
    source = SshSource("user@host", "/tmp/ctl", str(root), run=fake.run, popen=local_bash(sessions),
                       nice="nice -n 19")
    try:
        split = TrainReadySplit(source, "ruby", "test")
        # several streams open at once (as a merge holds one per language), read interleaved
        readers = [split.open_tokens(c) for c in split.chunks]
        got = [[] for _ in readers]
        active = list(range(len(readers)))
        while active:
            for k in list(active):
                r = readers[k]
                n = min(5, r.tokens - r.position)
                if n == 0:
                    r.finish()
                    active.remove(k)
                    continue
                got[k].append(r.take(n))
        local = TrainReadySplit(LocalSource(root), "ruby", "test")
        for c, parts in zip(split.chunks, got, strict=True):
            with local.open_tokens(c) as lr:
                assert np.array_equal(np.concatenate(parts), lr.take(c.tokens))
                lr.finish()
        assert len(sessions) == 1
        # a whole read through the shared session equals the local read
        remote = [(r.start, r.tokens.tolist()) for r in split.iter_files()]
        assert remote == [(r.start, r.tokens.tolist()) for r in local.iter_files()]
        assert len(sessions) == 1
    finally:
        source.close()


def test_shared_session_reports_remote_errors(data):
    root, *_ = data
    fake = FakeSsh(str(root), root)
    source = SshSource("user@host", "/tmp/ctl", str(root), run=fake.run, popen=local_bash([]), nice="nice -n 19")
    try:
        with pytest.raises(SourceError, match="open"):
            source.open_stream("ruby/test/missing.zst")
        stream = source.open_stream("ruby/test/manifest.json")  # the session survives an error
        assert stream.read(10) == (root / "ruby/test/manifest.json").read_bytes()[:10]
        stream.close()
    finally:
        source.close()
