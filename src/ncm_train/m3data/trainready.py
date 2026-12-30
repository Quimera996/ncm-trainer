"""Reading one language / split of the M3 train-ready data, streaming.

Layout (`<root>/<language>/<split>/`, written by the data repo's `ncm-m3-tok encode`):

* `chunk-NNNNN.tokens.bin.zst`: uint16 ids, files back to back, each followed by `<|endoftext|>` (0);
* `chunk-NNNNN.offsets.npy.zst`: int64, the start of every file in the chunk's stream, then the chunk length;
* `chunk-NNNNN.index.parquet`: one row per file in stream order (repo_id, component, path, source, shard, row,
  n_tokens without the EOS);
* `manifest.json`: tokenizer, order (seed, grouped_by_repo), counts, and every chunk file's size and SHA-256
  (compressed, and raw for the zstd files).

The chunks concatenated in index order are the split in order. Here every chunk's offsets are shifted by the tokens
of the chunks before it, so a file's `start` is its place in the split's global stream. Token files are decompressed
as a stream (`ZstdStream`) and never held whole; the SHA-256 of the compressed and the raw bytes and the length are
checked when a chunk's stream ends (a mismatch raises `TrainReadyError` then, so a consumer must treat what it built
from a failed read as invalid). Index and offset files are small: they are read whole and checked before use."""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from ncm_train.m3data.source import LocalSource, Source
from ncm_train.m3data.zstd import ZstdStream, decompress_bytes

INDEX_COLUMNS = ("repo_id", "component", "path", "source", "shard", "row", "n_tokens")
READ_BLOCK_TOKENS = 1 << 22  # 8 MiB of uint16 per read from the decompressed stream


class TrainReadyError(RuntimeError):
    pass


def chunk_name(index: int, part: str) -> str:
    return f"chunk-{index:05d}.{part}"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class ChunkInfo:
    index: int
    n_files: int
    tokens: int
    files: dict  # name -> {bytes, sha256, raw_bytes?, raw_sha256?}
    file_base: int  # files in the chunks before this one
    token_base: int  # tokens in the chunks before this one


@dataclass
class FileRecord:
    """One file of the split: its index in the split, its start in the global stream, its index row, its tokens
    (without the EOS that follows it in the stream)."""

    index: int
    start: int
    meta: dict
    tokens: np.ndarray


class TrainReadySplit:
    def __init__(self, source: Source, language: str, split: str, verify: bool = True) -> None:
        self.source = source
        self.language = language
        self.split = split
        self.verify = verify
        self.dir = f"{language}/{split}"
        try:
            self.manifest = json.loads(source.read_bytes(f"{self.dir}/manifest.json"))
        except FileNotFoundError:
            raise TrainReadyError(f"{source.describe(self.dir)}: no manifest.json") from None
        m = self.manifest
        if m.get("language") != language or m.get("split") != split:
            raise TrainReadyError(f"{source.describe(self.dir)}: the manifest is for "
                                  f"{m.get('language')}/{m.get('split')}")
        if m.get("dtype") != "uint16":
            raise TrainReadyError(f"{source.describe(self.dir)}: dtype {m.get('dtype')}, expected uint16")
        self.eos = int(m["eos_token_id"])
        self.pad = int(m["pad_token_id"])
        self.seed = int(m["order"]["seed"])
        self.grouped = bool(m["order"]["grouped_by_repo"])
        self.order_version = int(m["order"]["version"])
        self.chunks: list[ChunkInfo] = []
        files = tokens = 0
        for entry in sorted(m["chunks"], key=lambda c: c["index"]):
            info = ChunkInfo(entry["index"], entry["n_files"], entry["tokens"], entry["files"], files, tokens)
            self.chunks.append(info)
            files += entry["n_files"]
            tokens += entry["tokens"]
        if files != m["files"] or tokens != m["tokens"]:
            raise TrainReadyError(f"{source.describe(self.dir)}: chunk counts ({files} files, {tokens} tokens) differ "
                                  f"from the manifest totals ({m['files']}, {m['tokens']})")
        self.n_files = files
        self.n_tokens = tokens

    @property
    def tokenizer_sha256(self) -> str:
        return self.manifest["tokenizer"]["sha256"]

    def manifest_sha256(self) -> str:
        return sha256(self.source.read_bytes(f"{self.dir}/manifest.json"))

    # small files ------------------------------------------------------------------------------
    def _read_checked(self, chunk: ChunkInfo, part: str) -> bytes:
        name = chunk_name(chunk.index, part)
        info = chunk.files.get(name)
        if info is None:
            raise TrainReadyError(f"{self.source.describe(self.dir)}: the manifest lists no {name}")
        data = self.source.read_bytes(f"{self.dir}/{name}")
        if self.verify and (len(data) != info["bytes"] or sha256(data) != info["sha256"]):
            raise TrainReadyError(f"{self.source.describe(self.dir)}/{name}: size / SHA-256 differ from the manifest")
        if part.endswith(".zst"):
            data = decompress_bytes(data)
            if self.verify and (len(data) != info["raw_bytes"] or sha256(data) != info["raw_sha256"]):
                raise TrainReadyError(f"{self.source.describe(self.dir)}/{name}: decompressed size / SHA-256 differ "
                                      f"from the manifest")
        return data

    def chunk_offsets(self, chunk: ChunkInfo) -> np.ndarray:
        """The chunk's own offsets (file starts in the chunk, then its length), checked."""
        offsets = np.load(io.BytesIO(self._read_checked(chunk, "offsets.npy.zst")), allow_pickle=False)
        if offsets.dtype != np.int64 or offsets.ndim != 1 or len(offsets) != chunk.n_files + 1:
            raise TrainReadyError(f"{self.dir} chunk {chunk.index}: offsets have the wrong shape or dtype")
        if chunk.n_files and (offsets[0] != 0 or np.any(np.diff(offsets) < 1)) or offsets[-1] != chunk.tokens:
            raise TrainReadyError(f"{self.dir} chunk {chunk.index}: offsets are not increasing from 0 to the length")
        return offsets

    def chunk_index(self, chunk: ChunkInfo, columns: tuple[str, ...] | None = None):
        """The chunk's index parquet as a pyarrow Table (`columns`: a subset), checked against the manifest."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pq.read_table(pa.BufferReader(self._read_checked(chunk, "index.parquet")),
                              columns=list(columns) if columns else None)
        if table.num_rows != chunk.n_files:
            raise TrainReadyError(f"{self.dir} chunk {chunk.index}: {table.num_rows} index rows, {chunk.n_files} files")
        return table

    def index(self, columns: tuple[str, ...] | None = None):
        """The per-file index of the whole split (pyarrow Table) with `start` (global stream offset) and `chunk`
        columns. The offsets must agree with `n_tokens` + 1 per file."""
        import pyarrow as pa

        tables = []
        want = list(columns) if columns else list(INDEX_COLUMNS)
        read = list(dict.fromkeys([*want, "n_tokens"]))
        for chunk in self.chunks:
            table = self.chunk_index(chunk, tuple(read))
            offsets = self.chunk_offsets(chunk)
            n_tokens = table.column("n_tokens").to_numpy()
            if not np.array_equal(np.diff(offsets), n_tokens + 1):
                raise TrainReadyError(f"{self.dir} chunk {chunk.index}: offsets disagree with the index n_tokens")
            table = table.select(want)
            table = table.append_column("start", pa.array(offsets[:-1] + chunk.token_base, pa.int64()))
            table = table.append_column("chunk", pa.array(np.full(chunk.n_files, chunk.index, np.int32)))
            tables.append(table)
        return pa.concat_tables(tables) if tables else None

    def global_offsets(self) -> np.ndarray:
        """Every file's start in the split's global stream, then the stream length."""
        parts = [self.chunk_offsets(c)[:-1] + c.token_base for c in self.chunks]
        return np.concatenate([*parts, np.asarray([self.n_tokens], np.int64)])

    # tokens ---------------------------------------------------------------------------------------
    def open_tokens(self, chunk: ChunkInfo) -> TokenReader:
        name = chunk_name(chunk.index, "tokens.bin.zst")
        info = chunk.files.get(name)
        if info is None:
            raise TrainReadyError(f"{self.source.describe(self.dir)}: the manifest lists no {name}")
        stream = ZstdStream(self.source.open_stream(f"{self.dir}/{name}"))
        return TokenReader(stream, info, chunk.tokens, f"{self.source.describe(self.dir)}/{name}", self.verify)

    def iter_files(self, columns: tuple[str, ...] = ("repo_id", "path", "source"), batch_rows: int = 65536,
                   chunks: list[int] | None = None) -> Iterator[FileRecord]:
        """Every file of the split (or of the chunks with the given indices) in stream order, streaming; each file's
        EOS is checked, and each chunk's length and SHA-256s when its stream ends."""
        read = list(dict.fromkeys([*columns, "n_tokens"]))
        for chunk in self.chunks:
            if chunks is not None and chunk.index not in chunks:
                continue
            table = self.chunk_index(chunk, tuple(read))
            offsets = self.chunk_offsets(chunk)
            if not np.array_equal(np.diff(offsets), table.column("n_tokens").to_numpy() + 1):
                raise TrainReadyError(f"{self.dir} chunk {chunk.index}: offsets disagree with the index n_tokens")
            with self.open_tokens(chunk) as reader:
                i = chunk.file_base
                for batch in table.to_batches(max_chunksize=batch_rows):
                    for row in batch.to_pylist():
                        n = row["n_tokens"]
                        start = chunk.token_base + reader.position
                        ids = reader.take(n + 1)
                        if ids[-1] != self.eos:
                            raise TrainReadyError(f"{self.dir} chunk {chunk.index}: file {row.get('path')} does not "
                                                  f"end with EOS in the stream")
                        yield FileRecord(i, start, row, ids[:-1])
                        i += 1
                reader.finish()


class TokenReader:
    """uint16 tokens of one chunk, read in order from its decompressed stream (`take`)."""

    def __init__(self, stream: ZstdStream, info: dict, tokens: int, what: str, verify: bool = True) -> None:
        self.stream = stream
        self.info = info
        self.tokens = tokens
        self.what = what
        self.verify = verify
        self.position = 0  # tokens handed out
        self.buffer = np.zeros(0, np.uint16)
        self.cursor = 0
        self.finished = False

    def _fill(self, need: int) -> None:
        have = len(self.buffer) - self.cursor
        if have >= need:
            return
        want = max(need - have, READ_BLOCK_TOKENS)
        data = self.stream.read(2 * want)
        if len(data) % 2:
            raise TrainReadyError(f"{self.what}: odd number of bytes in a uint16 stream")
        fresh = np.frombuffer(data, np.uint16)
        self.buffer = np.concatenate([self.buffer[self.cursor :], fresh]) if have else fresh
        self.cursor = 0
        if len(self.buffer) < need:
            raise TrainReadyError(f"{self.what}: the stream ends after {self.position + len(self.buffer)} tokens; the "
                                  f"manifest says {self.tokens}")

    def take(self, n: int) -> np.ndarray:
        """The next n tokens (a copy)."""
        self._fill(n)
        out = self.buffer[self.cursor : self.cursor + n].copy()
        self.cursor += n
        self.position += n
        return out

    def finish(self) -> None:
        """Check that the stream ends here and that its length and SHA-256s match the manifest."""
        if len(self.buffer) - self.cursor or self.stream.read(1):
            raise TrainReadyError(f"{self.what}: the stream is longer than the {self.tokens} tokens of the manifest")
        self.finished = True
        self.stream.close()
        if self.position != self.tokens:
            raise TrainReadyError(f"{self.what}: {self.position} tokens read, the manifest says {self.tokens}")
        if self.verify:
            info = self.info
            if self.stream.compressed_bytes != info["bytes"] or self.stream.compressed_sha256 != info["sha256"]:
                raise TrainReadyError(f"{self.what}: compressed size / SHA-256 differ from the manifest")
            if self.stream.raw_bytes != info["raw_bytes"] or self.stream.raw_sha256 != info["raw_sha256"]:
                raise TrainReadyError(f"{self.what}: decompressed size / SHA-256 differ from the manifest")

    def __enter__(self) -> TokenReader:
        return self

    def __exit__(self, exc_type, *_) -> None:
        if not self.finished:
            self.stream.close(check=False)


def open_split(location, language: str, split: str, verify: bool = True) -> TrainReadySplit:
    source = location if hasattr(location, "read_bytes") else LocalSource(location)
    return TrainReadySplit(source, language, split, verify)
