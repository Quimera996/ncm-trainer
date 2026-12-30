"""The packed output: one folder per (split, stream, pass), e.g. `<out>/train/code/pass-0/`.

* `part-NNNNN.tokens.bin.zst`: uint16, `sequences x length` tokens, sequences back to back;
* `part-NNNNN.prev.npy`: uint16 per sequence, r_0 (the real token before the sequence). When the sequence starts a
  repo / document, r_0 is that doc's separator EOS and the tokens begin with its first real token (header or text):
  every doc sees exactly one EOS before it, at a sequence start as in mid-sequence;
* `part-NNNNN.segments.npy`: int64 [n, 4] rows (sequence in the part, start, doc id, prev): where each doc run
  starts, and the real token before the run (EOS at a doc start; for a capped run, the token before it in its repo);
* `docs.parquet`: one row per doc id (kind, group, primary language, tokens, files);
* `manifest.json`: inputs (every language manifest's SHA-256, the tokenizer), settings, counts, realised tokens per
  language, every part file's size and SHA-256 (and raw for the zstd file);
* `progress.json`: the verified parts. A rerun with the same fingerprint replays the deterministic packing and
  writes only the missing parts (a replayed part must hash to its recorded SHA-256); a run whose every pass has its
  manifest with the same fingerprint is skipped.

The training layout reads it back with `PackedPass`: per sequence its tokens, r_0 and per-token doc ids; `pieces`
cuts an 8k sequence into 2k pieces (same rules; see its docstring), and `raw_stream` gives the shifted raw stream
r_p = t_{p-1} with its doc ids (doc(r_0) = doc(t_0), except a 2k piece at a true doc start)."""

from __future__ import annotations

import hashlib
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ncm_train.m3data.packer import PackedSequence, doc_ids_from_segments
from ncm_train.m3data.zstd import compress_file, decompress_bytes

PACKED_FORMAT_VERSION = 3


class PackedError(RuntimeError):
    pass


def part_name(index: int, part: str) -> str:
    return f"part-{index:05d}.{part}"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=False) + "\n")
    os.replace(tmp, path)


class PackedWriter:
    """Collects sequences into parts of `part_sequences`; resumable by fingerprint (module docstring)."""

    def __init__(self, directory: Path, length: int, part_sequences: int, fingerprint: str,
                 zstd_level: int = 3, uploader=None, remote_dir: str | None = None) -> None:
        self.dir = Path(directory)
        self.length = length
        self.part_sequences = part_sequences
        self.fingerprint = fingerprint
        self.zstd_level = zstd_level
        self.uploader = uploader
        self.remote_dir = remote_dir
        if uploader is not None and not remote_dir:
            raise PackedError("an uploader needs a remote_dir")
        self.dir.mkdir(parents=True, exist_ok=True)
        progress = self.dir / "progress.json"
        data = json.loads(progress.read_text()) if progress.exists() else {}
        if data.get("fingerprint") != fingerprint:
            data = {"fingerprint": fingerprint, "parts": {}}
            # another input or setting: the old manifest and doc table go first (remote ones too), then the parts
            if uploader is not None:
                uploader.delete_remote(remote_dir, ["manifest.json", "docs.parquet"])
            for name in ("manifest.json", "docs.parquet"):
                (self.dir / name).unlink(missing_ok=True)
            for old in self.dir.glob("part-*"):
                old.unlink()
        self.progress = data
        self.parts: list[dict] = []
        self.pending: list[PackedSequence] = []
        self.written = 0
        self.replayed = 0

    def add(self, sequence: PackedSequence) -> None:
        self.pending.append(sequence)
        if len(self.pending) == self.part_sequences:
            self._flush()

    def _flush(self) -> None:
        if not self.pending:
            return
        index = len(self.parts)
        tokens = np.stack([s.tokens for s in self.pending]).astype(np.uint16)
        prev = np.asarray([s.prev for s in self.pending], np.uint16)
        rows = [(i, start, doc, run_prev) for i, s in enumerate(self.pending)
                for start, doc, run_prev in zip(s.seg_starts, s.seg_docs, s.seg_prevs, strict=True)]
        segments = np.asarray(rows, np.int64).reshape(-1, 4)
        raw = tokens.tobytes()
        raw_sha = hashlib.sha256(raw).hexdigest()
        meta_sha = hashlib.sha256(prev.tobytes() + segments.tobytes()).hexdigest()
        done = self.progress["parts"].get(str(index))
        names = [part_name(index, p) for p in ("tokens.bin.zst", "prev.npy", "segments.npy")]
        remote = done is not None and self.uploader is not None and all(
            self.uploader.uploaded(self.remote_dir, n, done["files"][n]["bytes"], done["files"][n]["sha256"])
            for n in names)
        local = done is not None and all(
            (self.dir / n).exists() and (self.dir / n).stat().st_size == done["files"][n]["bytes"]
            and file_sha256(self.dir / n) == done["files"][n]["sha256"] for n in names)
        if local or remote:
            if done["raw_sha256"] != raw_sha or done["meta_sha256"] != meta_sha:
                raise PackedError(f"{self.dir}: replayed part {index} differs from the recorded one "
                                  f"(the packing is not deterministic, or the input changed)")
            entry = done
            self.replayed += 1
            if self.uploader is not None:
                if remote:  # verified on the remote: a local copy left by an interrupted run is not needed
                    for n in names:
                        (self.dir / n).unlink(missing_ok=True)
                else:
                    self.uploader.put([self.dir / n for n in names], self.remote_dir, delete=True)
        else:
            raw_path = self.dir / part_name(index, "tokens.bin")
            raw_path.write_bytes(raw)
            packed = self.dir / names[0]
            compress_file(raw_path, packed, self.zstd_level)
            if hashlib.sha256(decompress_bytes(packed.read_bytes())).hexdigest() != raw_sha:
                raise PackedError(f"{packed}: does not decompress to the raw part")
            raw_path.unlink()
            np.save(self.dir / names[1], prev)
            np.save(self.dir / names[2], segments)
            entry = {
                "index": index,
                "sequences": len(self.pending),
                "raw_sha256": raw_sha,
                "meta_sha256": meta_sha,
                "files": {n: {"bytes": (self.dir / n).stat().st_size, "sha256": file_sha256(self.dir / n)}
                          for n in names},
            }
            entry["files"][names[0]].update(raw_bytes=len(raw), raw_sha256=raw_sha)
            self.progress["parts"][str(index)] = entry
            write_json(self.dir / "progress.json", self.progress)
            self.written += 1
            if self.uploader is not None:
                self.uploader.put([self.dir / n for n in names], self.remote_dir, delete=True)
        self.parts.append(entry)
        self.pending = []

    def close(self) -> list[dict]:
        self._flush()
        return self.parts


# How a training loader reads the packed output (also written into every pass manifest as "loader").
LOADER_RULE = {
    "parts": "a seeded permutation of every part of every pass of the split's streams: parts_order(manifests, seed)",
    "sequences": "a shuffle buffer over the sequences of at least `buffer_parts` parts; every sequence is "
                 "self-contained (tokens, r_0, doc ids), so any order is valid",
    "buffer_parts": 4,
    "why": "pass 1 holds mostly the repos of pass 0 (Ruby) in nearly the same order; reading passes one after the "
           "other would repeat them back to back",
}


def parts_order(manifests: list[dict], seed: int) -> list[tuple[str, int, int]]:
    """Every part of the given pass manifests (one split; for each stream every pass of one packing run) as (stream,
    pass, part index), in a seeded permutation (blake2b `bucket` per part: the same on every machine and every numpy
    version)."""
    from ncm_train.m3data.order import bucket

    splits = {m["split"] for m in manifests}
    if len(splits) > 1:
        raise PackedError(f"parts_order: manifests of several splits {sorted(splits)}")
    by_stream: dict[str, list[dict]] = {}
    for m in manifests:
        by_stream.setdefault(m["stream"], []).append(m)
    for stream, group in by_stream.items():
        if len({m["fingerprint"] for m in group}) != 1:
            raise PackedError(f"parts_order: the {stream} manifests come from different packing runs (fingerprints)")
        passes = sorted(int(m["pass"]) for m in group)
        if passes != list(range(int(group[0]["passes"]))):
            raise PackedError(f"parts_order: the {stream} passes {passes} are not the run's complete set "
                              f"0..{int(group[0]['passes']) - 1}")
    items = [(m["stream"], int(m["pass"]), int(p["index"])) for m in manifests for p in m["parts"]]
    if len(set(items)) != len(items):
        raise PackedError("parts_order: a part is listed twice (the same pass manifest given twice?)")
    split = splits.pop() if splits else ""
    return sorted(items, key=lambda it: (bucket(seed, f"part\n{split}\n{it[0]}\n{it[1]}\n{it[2]}"), it))


@dataclass
class Sequence:
    tokens: np.ndarray  # uint16 [L]
    prev: int  # r_0
    doc_ids: np.ndarray  # int64 [L]
    seg_starts: np.ndarray | None = None  # where each doc run starts
    seg_prevs: np.ndarray | None = None  # the real token before each run (EOS at a doc start)
    prev_doc: int | None = None  # the doc r_0 belongs to (None: the first token's doc)


def pieces(sequence: Sequence, length: int, eos: int = 0) -> list[Sequence]:
    """Cut a sequence into consecutive pieces of `length` tokens, keeping the rule "every doc sees exactly one EOS
    before its first real token" and the r_0 rule of a packed sequence:

    * inside a doc run: r_0 is the real token before the piece, in that doc;
    * at the start of a run that is not a true doc start (a capped run): r_0 is the run's own prev, in that doc;
    * at a true doc start (the run's first token is its separator EOS): the piece keeps the separator as its first
      token, and r_0 (the previous doc's last token, EOS) belongs to the previous doc, which the doc mask hides; so the
      doc sees one EOS, as it does mid-sequence. (A packed 8k sequence instead folds the separator into r_0: a 2k piece
      cannot drop a token and keep its length.)

    Without run prevs (seg_starts / seg_prevs), a run start is taken as a true doc start."""
    total = len(sequence.tokens)
    if total % length:
        raise ValueError(f"{total} tokens do not cut into pieces of {length}")
    run_prev = {}
    if sequence.seg_starts is not None and sequence.seg_prevs is not None:
        run_prev = dict(zip(np.asarray(sequence.seg_starts).tolist(), np.asarray(sequence.seg_prevs).tolist(),
                            strict=True))
    out = []
    for start in range(0, total, length):
        doc_ids = sequence.doc_ids[start : start + length]
        prev_doc = None
        if start == 0:
            prev, prev_doc = sequence.prev, sequence.prev_doc
        elif sequence.doc_ids[start - 1] != sequence.doc_ids[start]:
            prev = int(run_prev.get(start, eos))
            if prev == eos and sequence.tokens[start] == eos:  # a true doc start: r_0 stays with the previous doc
                prev_doc = int(sequence.doc_ids[start - 1])
        else:
            prev = int(sequence.tokens[start - 1])
        out.append(Sequence(sequence.tokens[start : start + length], prev, doc_ids, prev_doc=prev_doc))
    return out


def raw_stream(sequence: Sequence) -> tuple[np.ndarray, np.ndarray]:
    """r_p = t_{p-1} (r_0 = the sequence's prev) and doc(r_p) = doc(t_{p-1}); doc(r_0) = prev_doc, by default the first
    token's doc."""
    raw = np.concatenate([[sequence.prev], sequence.tokens[:-1]]).astype(np.uint16)
    first = sequence.doc_ids[:1] if sequence.prev_doc is None else np.asarray([sequence.prev_doc], np.int64)
    docs = np.concatenate([first, sequence.doc_ids[:-1]])
    return raw, docs


class PackedPass:
    """Read a packed pass folder (checks every part file against the manifest when it is loaded)."""

    def __init__(self, directory: str | Path, verify: bool = True) -> None:
        self.dir = Path(directory)
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        self.length = int(self.manifest["seq_len"])
        self.verify = verify
        self.parts = self.manifest["parts"]
        self.starts = np.cumsum([0] + [p["sequences"] for p in self.parts])
        self.n_sequences = int(self.starts[-1])
        self._cache: tuple[int, tuple] | None = None

    def _bytes(self, name: str, info: dict) -> bytes:
        path = self.dir / name
        data = path.read_bytes()
        if self.verify and (len(data) != info["bytes"] or hashlib.sha256(data).hexdigest() != info["sha256"]):
            raise PackedError(f"{path}: size / SHA-256 differ from the manifest")
        return data

    def load_part(self, index: int, cache: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """A part's tokens, r_0 and segment rows. `cache`: keep it as the one part this reader holds (a caller with
        its own cache passes False)."""
        if self._cache is not None and self._cache[0] == index:
            return self._cache[1]
        entry = self.parts[index]
        files = entry["files"]
        names = [part_name(index, p) for p in ("tokens.bin.zst", "prev.npy", "segments.npy")]
        raw = decompress_bytes(self._bytes(names[0], files[names[0]]))
        if self.verify and hashlib.sha256(raw).hexdigest() != files[names[0]]["raw_sha256"]:
            raise PackedError(f"{self.dir / names[0]}: decompressed SHA-256 differs from the manifest")
        tokens = np.frombuffer(raw, np.uint16).reshape(entry["sequences"], self.length)
        prev = np.load(io.BytesIO(self._bytes(names[1], files[names[1]])), allow_pickle=False)
        segments = np.load(io.BytesIO(self._bytes(names[2], files[names[2]])), allow_pickle=False)
        out = (tokens, prev, segments)
        if cache:
            self._cache = (index, out)
        return out

    def sequence(self, i: int) -> Sequence:
        if not 0 <= i < self.n_sequences:
            raise IndexError(i)
        part = int(np.searchsorted(self.starts, i, side="right")) - 1
        tokens, prev, segments = self.load_part(part)
        local = i - int(self.starts[part])
        lo, hi = np.searchsorted(segments[:, 0], [local, local + 1])
        rows = segments[lo:hi]
        return Sequence(tokens[local], int(prev[local]), doc_ids_from_segments(rows[:, 1], rows[:, 2], self.length),
                        rows[:, 1].copy(), rows[:, 3].copy())

    def __len__(self) -> int:
        return self.n_sequences

    def docs(self):
        import pyarrow.parquet as pq

        return pq.read_table(self.dir / "docs.parquet")
