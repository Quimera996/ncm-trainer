"""Synthetic M3 train-ready data, written the way the data repo's `ncm-m3-tok encode` writes it (sort key with the
source index, chunks as ranges of the repo hash, zstd token and offset files, index parquets, manifest with SHA-256s),
and a tiny BPE tokenizer in upstream's pickle format."""

from __future__ import annotations

import hashlib
import io
import json
import pickle
from pathlib import Path

import numpy as np

from ncm_train.m3data import order
from ncm_train.m3data.bpe import PathEncoder
from ncm_train.m3data.zstd import compress_bytes

SOURCES = ("stack", "crawl", "commitpack", "wiki")
EOS, PAD = 0, 1


def tiny_tokenizer(root: Path, merges_words=("app", "models", "spec", "lib", "config", ".rb", "def ", "end")):
    """Upstream-format pickles: 0 eos, 1 pad, 2..257 the bytes, then merges learned from a few words."""
    vocab: dict[int, bytes] = {0: b"<|endoftext|>", 1: b"<|pad|>"}
    for b in range(256):
        vocab[2 + b] = bytes([b])
    merges: list[tuple[bytes, bytes]] = []
    known = set(vocab.values())
    for word in merges_words:
        pieces = [bytes([c]) for c in word.encode()]
        while len(pieces) > 1:
            a, b = pieces[0], pieces[1]
            if a + b not in known:
                merges.append((a, b))
                vocab[len(vocab)] = a + b
                known.add(a + b)
            pieces = [a + b, *pieces[2:]]
    size = len(vocab)
    directory = root / f"tokenizer-{size}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"bpe_vocab_{size}.pickle").write_bytes(pickle.dumps(vocab))
    (directory / f"bpe_merges_{size}.pickle").write_bytes(pickle.dumps(merges))
    return directory, size


def tokenizer_record(directory: Path, size: int) -> dict:
    files = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
             for name in (f"bpe_vocab_{size}.pickle", f"bpe_merges_{size}.pickle")}
    return {"vocab_size": size, "files": files, "sha256": hashlib.sha256(json.dumps(files).encode()).hexdigest()}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_split(root: Path, language: str, split: str, rows: list[dict], tokenizer: dict, encoder: PathEncoder,
                seed: int = 2027, grouped: bool = True, chunks: int = 2, sources=SOURCES) -> dict:
    """rows: {repo_id, path, source, shard, row, text}. Returns the manifest. Writes in train-ready order."""
    source_index = {name: i for i, name in enumerate(sources)}
    entries = []
    for r in rows:
        group = order.group_of(r["repo_id"], r["source"], r["path"], grouped)
        position = order.bucket(seed, group)
        k = min(chunks - 1, int(position * chunks))
        key = (position, group, order.train_ready_rank(r["path"]), r["path"], source_index[r["source"]], r["shard"],
               r["row"])
        entries.append((k, key, r, encoder.encode_array(r["text"])))
    directory = root / language / split
    directory.mkdir(parents=True, exist_ok=True)
    manifest_chunks = []
    for k in range(chunks):
        mine = sorted((e for e in entries if e[0] == k), key=lambda e: e[1])
        stream, offsets, position = [], [], 0
        for _, _, _, ids in mine:
            offsets.append(position)
            stream.append(ids)
            stream.append(np.asarray([EOS], np.uint16))
            position += len(ids) + 1
        offsets.append(position)
        raw = np.concatenate(stream).astype(np.uint16).tobytes() if stream else b""
        buf = io.BytesIO()
        np.save(buf, np.asarray(offsets, np.int64))
        raw_offsets = buf.getvalue()
        files = {}
        for part, data in (("tokens.bin.zst", raw), ("offsets.npy.zst", raw_offsets)):
            packed = compress_bytes(data)
            name = f"chunk-{k:05d}.{part}"
            (directory / name).write_bytes(packed)
            files[name] = {"bytes": len(packed), "sha256": sha(packed), "raw_bytes": len(data), "raw_sha256": sha(data)}
        import pyarrow as pa
        import pyarrow.parquet as pq

        cols = {n: [e[2][n] for e in mine] for n in ("repo_id", "path", "source", "shard", "row")}
        table = pa.table({
            "repo_id": pa.array(cols["repo_id"], pa.string()),
            "component": pa.array(cols["repo_id"], pa.string()),
            "path": pa.array(cols["path"], pa.string()),
            "source": pa.array(cols["source"], pa.string()),
            "shard": pa.array(cols["shard"], pa.string()),
            "row": pa.array(cols["row"], pa.int64()),
            "n_tokens": pa.array([len(e[3]) for e in mine], pa.int64()),
        })
        name = f"chunk-{k:05d}.index.parquet"
        pq.write_table(table, directory / name, compression="zstd")
        data = (directory / name).read_bytes()
        files[name] = {"bytes": len(data), "sha256": sha(data)}
        manifest_chunks.append({"index": k, "files": files, "n_files": len(mine), "tokens": position,
                                "file_tokens": position - len(mine), "excluded_special_token_text": 0})
    manifest = {
        "dataset": "M3 train-ready v1", "language": language, "split": split, "dtype": "uint16",
        "eos_token_id": EOS, "pad_token_id": PAD, "tokenizer": tokenizer,
        "order": {"version": 1, "seed": seed, "grouped_by_repo": grouped},
        "files": sum(c["n_files"] for c in manifest_chunks), "tokens": sum(c["tokens"] for c in manifest_chunks),
        "chunks": manifest_chunks,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def file_text(split: str, repo: str, path: str, n: int = 0, size: int = 1) -> str:
    body = "".join(f"  def m{i}\n    {split}\n  end\n" for i in range(size))
    return f"# {split} {repo} {path} v{n}\n{body}"


def ruby_repo(split: str, repo: str, extra: int = 0, size: int = 1) -> list[dict]:
    paths = ["spec/models/user_spec.rb", "app/models/user.rb", "Gemfile", "config/routes.rb", "lib/tasks/x.rb",
             "test/unit/a_test.rb", "app/controllers/users_controller.rb", "db/schema.rb", "README.md",
             "app/models/post_spec_helper.rb", "config/application.rb"]
    paths += [f"lib/extra_{i}.rb" for i in range(extra)]
    rows = []
    shard = f"{split}/{repo.replace('/', '_')}"
    for i, p in enumerate(paths):
        rows.append({"repo_id": repo, "path": p, "source": SOURCES[i % 3], "shard": f"{shard}.parquet", "row": i,
                     "text": file_text(split, repo, p, size=size)})
    # a second version of the same path from another source (ties: source index, shard, row)
    rows.append({"repo_id": repo, "path": "app/models/user.rb", "source": "commitpack", "shard": f"{shard}.c.parquet",
                 "row": 0, "text": file_text(split, repo, "app/models/user.rb", 1, size=size)})
    return rows


class FakeRemote:
    """A local folder as the upload remote: the SshRemote interface, scripted MemAvailable, optional corruption."""

    def __init__(self, root: Path, memory: list[int] | None = None) -> None:
        import shutil

        self._copy = shutil.copyfile
        self.root = Path(root)
        self.memory = list(memory or [])
        self.puts: list[str] = []
        self.checksum_puts: list[str] = []
        self.corrupt_next: set[str] = set()  # the next copy gets one byte flipped (same size)
        self.corrupt_always: set[str] = set()
        self.deleted: list[str] = []

    def _path(self, remote_path: str) -> Path:
        return self.root / remote_path.lstrip("/")

    def mem_available_mb(self) -> int:
        return self.memory.pop(0) if len(self.memory) > 1 else (self.memory[0] if self.memory else 10_000)

    def ensure_dir(self, remote_dir: str) -> None:
        self._path(remote_dir).mkdir(parents=True, exist_ok=True)

    def put(self, local: Path, remote_dir: str, on_start, checksum: bool = False) -> None:
        on_start(None)
        target = self._path(remote_dir) / local.name
        self.puts.append(f"{remote_dir}/{local.name}")
        if checksum:
            self.checksum_puts.append(local.name)
        if target.exists() and target.stat().st_size == local.stat().st_size and not checksum:
            return  # rsync's quick check skips a same-size file
        self._copy(local, target)
        if local.name in self.corrupt_next or local.name in self.corrupt_always:
            self.corrupt_next.discard(local.name)
            data = bytearray(target.read_bytes())
            data[0] ^= 0xFF
            target.write_bytes(bytes(data))

    def stat_sha256(self, remote_path: str) -> tuple[int, str]:
        path = self._path(remote_path)
        return path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest()

    def delete(self, remote_path: str) -> None:
        self.deleted.append(remote_path)
        self._path(remote_path).unlink(missing_ok=True)
