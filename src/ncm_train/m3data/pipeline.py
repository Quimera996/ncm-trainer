"""The packing run for one split and one stream (design section 4): pre-pass, merge, passes, packed output.

1. **Pre-pass** (index parquets only): per group (repo, or one file for English and rows without a repo) the tokens
   per language, the files and the primary language (most tokens; ties by language name). It drives the number of
   passes, the projected output size (checked against the disk) and the summary (`prepass.parquet`).
2. **Merge**: the language streams are read in parallel (streaming) and merged by repo: each language's files carry
   `position = bucket(manifest seed, group)`, and every stream must be non-decreasing in the train-ready sort key
   (position, group, rank, path) (checked; ties keep the stream order, which is the train-ready source / shard / row
   order). A repo's files from every language are then in the merged train-ready order (`packer.merged_order`).
3. **Passes and mix** (train): a repo is in pass p by the passes of its primary language (`DEFAULT_PASSES`): every
   pass below the integer part, and the next pass for a seeded fraction (Ruby 1.68: pass 0 all Ruby-primary repos,
   pass 1 a seeded 68 %). Held-out splits: one pass of everything. Pass 0 keeps the stream order; later passes
   reorder repos through a seeded shuffle buffer (`shuffle_repos` / `shuffle_tokens`: a local reorder, since the
   input is a stream), which also shifts the 8k cut points. Header drops and the cap selection are drawn again per
   pass. All passes are packed from one read of the input.
4. Each pass's repos are re-ranked, laid out (headers, separators), capped and packed (`packer`) into its own
   output folder (`packed`).

Validation and test are only ever read from their own train-ready split folders; a run reads one split."""

from __future__ import annotations

import hashlib
import json
import math
import resource
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ncm_train.m3data import order
from ncm_train.m3data.bpe import BpeError, PathEncoder
from ncm_train.m3data.packed import LOADER_RULE, PACKED_FORMAT_VERSION, PackedWriter, file_sha256, write_json
from ncm_train.m3data.packer import (
    Piece,
    RepoFile,
    SequencePacker,
    cap_select,
    cap_units,
    capped_runs,
    header_dropped,
    layout_repo,
    merged_order,
    rerank,
    run_piece,
)
from ncm_train.m3data.remote import SAFE_NAME, safe_path
from ncm_train.m3data.trainready import TrainReadyError, TrainReadySplit

PACKER_VERSION = 2
# the modules whose code decides the packed bytes: their hash is part of the fingerprint
CODE_FILES = ("order.py", "bpe.py", "packer.py", "packed.py", "pipeline.py", "trainready.py", "zstd.py")


def code_text(source: str) -> str:
    """The code without comments and docstrings (ast round trip): editing either does not change the fingerprint,
    so it does not force a full re-pack and re-upload."""
    import ast

    tree = ast.parse(source)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and body
                and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def code_sha256() -> str:
    digest = hashlib.sha256()
    for name in CODE_FILES:
        text = code_text((Path(__file__).parent / name).read_text())
        digest.update(name.encode() + b"\0" + text.encode() + b"\0")
    return digest.hexdigest()
HELD_OUT_SPLITS = ("validation", "test")

# Passes per primary language: research/m3-trainer-design.md section 4 (plan section 1 in 32k tokens). Secondary
# languages ride with their repo (ERB and templates in Ruby repos get Ruby's passes). JavaScript and JSON are capped
# at one pass. JSX, Less, CoffeeScript, Haml, Sass and Slim have no row in the plan: DEFAULT_OTHER_PASSES.
DEFAULT_PASSES = {
    "ruby": 1.68, "erb": 1.6, "python": 0.47, "go": 0.44, "javascript": 1.0, "typescript": 0.55, "html": 0.86,
    "markdown": 0.53, "sql": 0.72, "yaml": 0.66, "css": 0.61, "scss": 0.28, "shell": 0.34, "dockerfile": 0.68,
    "json": 1.0, "english": 0.67,
}
DEFAULT_OTHER_PASSES = 0.5


class PackError(RuntimeError):
    pass


@dataclass
class PackConfig:
    seq_len: int = 8192
    cut_window: int = 1024
    lookahead: int = 16  # pieces the packer may pull forward to fill the room after a file-start cut
    header_drop: float = 0.10
    headers_ungrouped: bool = False  # path headers for ungrouped languages (English documents)
    cap_tokens: int = 2_000_000
    seed: int = 2027  # the packer's own seed (passes, headers, cap, shuffle); positions use the manifest seed
    passes: dict = field(default_factory=lambda: dict(DEFAULT_PASSES))
    other_passes: float = DEFAULT_OTHER_PASSES
    shuffle_repos: int = 1024  # passes after the first: a seeded shuffle buffer of this many repos ...
    shuffle_tokens: int = 64_000_000  # ... or this many tokens, whichever fills first
    part_sequences: int = 2048
    vocab_size: int = 32768
    max_output_gb: float = 3.0  # refuse a run whose projected compressed output is larger
    min_free_gb: float = 8.0  # and one that would leave less free disk than this
    max_repo_tokens: int = 400_000_000  # a repo is held in memory while it is laid out

    def passes_of(self, language: str) -> float:
        return float(self.passes.get(language, self.other_passes))


def primary_language(lang_tokens: dict[str, int]) -> str:
    return min(lang_tokens.items(), key=lambda item: (-item[1], item[0]))[0]


def in_pass(seed: int, group: str, passes: float, p: int) -> bool:
    full = math.floor(passes)
    if p < full:
        return True
    if p == full:
        return order.bucket(seed, f"pass\n{p}\n{group}") < passes - full
    return False


def peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


# --------------------------------------------------------------------------------------------
# pre-pass
# --------------------------------------------------------------------------------------------
def prepass(splits: dict[str, TrainReadySplit]):
    """Per group: tokens (n_tokens + 1 per file) per language, total, files, primary language. A pyarrow Table
    sorted by group."""
    import pyarrow as pa
    import pyarrow.compute as pc

    per_language = []
    for language, split in splits.items():
        for chunk in split.chunks:
            t = split.chunk_index(chunk, ("repo_id", "source", "path", "n_tokens"))
            doc = pc.binary_join_element_wise("doc", t.column("source"), t.column("path"), "\n")
            if split.grouped:
                repo = pc.binary_join_element_wise("repo", t.column("repo_id"), "\n")
                has_repo = pc.and_(pc.is_valid(t.column("repo_id")), pc.not_equal(t.column("repo_id"), ""))
                group = pc.if_else(pc.fill_null(has_repo, False), repo, doc)
            else:
                group = doc
            g = pa.table({"group": group, "tokens": pc.add(t.column("n_tokens"), 1)})
            agg = g.group_by("group").aggregate([("tokens", "sum"), ("tokens", "count")])
            agg = agg.rename_columns(["group", "tokens", "files"])
            per_language.append(agg.append_column("language", pa.array([language] * agg.num_rows, pa.string())))
    if not per_language:
        raise PackError("no input")
    table = pa.concat_tables(per_language)
    table = table.group_by(["group", "language"]).aggregate([("tokens", "sum"), ("files", "sum")])
    table = table.rename_columns(["group", "language", "tokens", "files"])
    table = table.sort_by([("group", "ascending"), ("tokens", "descending"), ("language", "ascending")])
    out = table.group_by("group", use_threads=False).aggregate(
        [("language", "first"), ("tokens", "sum"), ("files", "sum"), ("language", "count_distinct")]
    )
    out = out.rename_columns(["group", "primary", "tokens", "files", "languages"])
    return out.sort_by("group"), table


def prepass_summary(groups, config: PackConfig, held_out: bool) -> dict:
    import pyarrow.compute as pc

    summary: dict = {"groups": groups.num_rows, "tokens": int(pc.sum(groups.column("tokens")).as_py() or 0),
                     "by_primary": {}, "capped_groups": 0, "projected_tokens": 0.0, "passes": 1}
    primaries = groups.column("primary").to_pylist()
    tokens = groups.column("tokens").to_numpy()
    by: dict[str, list] = {}
    for p, n in zip(primaries, tokens, strict=True):
        row = by.setdefault(p, [0, 0])
        row[0] += 1
        row[1] += int(n)
    max_passes = 1.0
    for language, (repos, n) in sorted(by.items()):
        passes = 1.0 if held_out else config.passes_of(language)
        max_passes = max(max_passes, passes)
        summary["by_primary"][language] = {"groups": repos, "tokens": n, "passes": passes}
        summary["projected_tokens"] += n * passes
    summary["capped_groups"] = int(np.sum(tokens > config.cap_tokens))
    summary["max_group_tokens"] = int(tokens.max()) if len(tokens) else 0
    summary["passes"] = max(1, math.ceil(max_passes - 1e-9))
    summary["projected_tokens"] = int(summary["projected_tokens"])
    return summary


# --------------------------------------------------------------------------------------------
# merge
# --------------------------------------------------------------------------------------------
class LanguageStream:
    def __init__(self, split: TrainReadySplit, lang_index: int) -> None:
        self.split = split
        self.language = split.language
        self.lang_index = lang_index
        self.iter = split.iter_files(("repo_id", "path", "source"))
        self.head = None
        self.key: tuple | None = None
        self._group, self._position = None, 0.0
        self.advance()

    def advance(self) -> None:
        record = next(self.iter, None)
        if record is None:
            self.head = None
            return
        m = record.meta
        group = order.group_of(m["repo_id"], m["source"], m["path"], self.split.grouped)
        if group != self._group:
            self._group, self._position = group, order.bucket(self.split.seed, group)
        key = (self._position, group, order.train_ready_rank(m["path"]), m["path"])
        if self.key is not None and key < self.key:
            raise PackError(f"{self.language}/{self.split.split}: file {record.index} ({m['path']}) breaks the "
                            f"train-ready order (seed {self.split.seed}): the stream is not sorted by sort_key")
        self.key = key
        self.head = record

    def take_group(self, group: str) -> list[RepoFile]:
        out = []
        while self.head is not None and self.key[1] == group:  # type: ignore[index]
            m = self.head.meta
            head = self.head
            out.append(RepoFile(self.language, self.lang_index, head.index, m["path"], m["source"], head.tokens))
            self.advance()
        return out


def merge_groups(streams: list[LanguageStream]):
    """(position, group, files in merged train-ready order) for every group, in train-ready group order."""
    while True:
        heads = [(s.key[0], s.key[1]) for s in streams if s.head is not None]  # type: ignore[index]
        if not heads:
            return
        position, group = min(heads)
        files: list[RepoFile] = []
        for s in streams:
            if s.head is not None and s.key[1] == group:  # type: ignore[index]
                files.extend(s.take_group(group))
        yield position, group, merged_order(files, order.train_ready_rank)


# --------------------------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------------------------
@dataclass
class PassState:
    index: int
    writer: PackedWriter
    packer: SequencePacker
    draws: int = 0  # shuffle-buffer draws so far (each from `bucket`, not numpy: the same on every machine)
    buffer: list = field(default_factory=list)
    buffered_tokens: int = 0
    docs: list = field(default_factory=list)  # (doc id, kind, group, primary, tokens, files)
    lang_tokens: dict = field(default_factory=dict)
    by_primary: dict = field(default_factory=dict)
    header_tokens: int = 0
    headers_dropped: int = 0
    headers_refused: int = 0
    capped_groups: int = 0
    capped_dropped_tokens: int = 0


def fingerprint_of(record: dict) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()[:16]


def pack(
    source,
    split: str,
    languages: list[str],
    out_dir: str | Path,
    encoder: PathEncoder,
    tokenizer_files_sha256: dict[str, str],
    config: PackConfig | None = None,
    stream: str = "code",
    log=None,
    uploader=None,
    remote_root: str | None = None,
) -> dict:
    """Pack one split / stream into `<out_dir>/<split>/<stream>/pass-N/`. With an `uploader` (remote.Uploader) every
    part is copied to `<remote_root>/<split>/<stream>/pass-N/`, verified there and deleted locally; the small files
    (manifests, doc tables, pre-pass, progress) are copied too and kept."""
    config = config or PackConfig()
    log = log or (lambda message: print(message, file=sys.stderr, flush=True))
    started = time.time()
    if config.seq_len % 128:
        raise PackError("seq_len must be a multiple of the 128-token window")
    for what, name in (("split", split), ("stream", stream)):
        if not SAFE_NAME.match(name):
            raise PackError(f"{what} {name!r}: only [a-z0-9_-] is allowed (it becomes a folder name, local and remote)")
    if uploader is not None:
        if not remote_root:
            raise PackError("an uploader needs remote_root")
        safe_path(remote_root, "remote_root")
    if not 0 <= config.cut_window < config.seq_len:
        raise PackError(f"cut_window ({config.cut_window}) must be below seq_len ({config.seq_len})")
    splits = {lang: TrainReadySplit(source, lang, split) for lang in languages}
    first = next(iter(splits.values()))
    for lang, s in splits.items():
        if (s.seed, s.tokenizer_sha256, s.eos, s.order_version) != (
            first.seed, first.tokenizer_sha256, first.eos, first.order_version):
            raise PackError(f"{lang}/{split}: its manifest disagrees with {first.language}'s "
                            f"(seed, tokenizer, eos, order version)")
        if s.order_version != order.TRAIN_READY_ORDER_VERSION:
            raise PackError(f"{lang}/{split}: train-ready order version {s.order_version}, this packer knows "
                            f"{order.TRAIN_READY_ORDER_VERSION}")
        manifest_files = s.manifest["tokenizer"]["files"]
        for name, sha in tokenizer_files_sha256.items():
            if manifest_files.get(name) != sha:
                raise PackError(f"the tokenizer file {name} is not the one {lang}/{split} was encoded with")
    eos = first.eos
    held_out = split in HELD_OUT_SPLITS
    out_root = Path(out_dir) / split / stream
    out_root.mkdir(parents=True, exist_ok=True)

    # pre-pass
    groups, _ = prepass(splits)
    summary = prepass_summary(groups, config, held_out)
    import pyarrow.parquet as pq

    pq.write_table(groups, out_root / "prepass.parquet", compression="zstd")
    prepass_sha256 = file_sha256(out_root / "prepass.parquet")
    n_passes = summary["passes"]
    if summary["max_group_tokens"] > config.max_repo_tokens:
        raise PackError(f"a group has {summary['max_group_tokens']:,} tokens, over max_repo_tokens "
                        f"({config.max_repo_tokens:,}): it would be held in memory whole")
    log(f"m3-pack {split}/{stream}: pre-pass {summary['groups']:,} groups, {summary['tokens']:,} tokens, "
        f"{n_passes} pass(es), ~{summary['projected_tokens']:,} tokens projected")
    projected = summary["projected_tokens"] * 2 / 2.5
    if uploader is not None:  # only a few parts are local at a time (one written, one queued, one copying)
        projected = min(projected, 4 * config.part_sequences * config.seq_len * 2)
    elif projected > config.max_output_gb * 1e9:
        raise PackError(f"the projected output (~{projected / 1e9:.1f} GB) is over max_output_gb "
                        f"({config.max_output_gb})")
    free = shutil.disk_usage(out_root).free
    if free - projected < config.min_free_gb * 1e9:
        raise PackError(f"{out_root}: {free / 1e9:.1f} GB free, the output needs ~{projected / 1e9:.1f} GB and "
                        f"min_free_gb is {config.min_free_gb}")

    inputs = {lang: {"manifest_sha256": s.manifest_sha256(), "files": s.n_files, "tokens": s.n_tokens,
                     "grouped_by_repo": s.grouped} for lang, s in splits.items()}
    settings = asdict(config)
    record = {
        "format": PACKED_FORMAT_VERSION, "packer": PACKER_VERSION, "split": split, "stream": stream,
        "languages": languages, "inputs": inputs, "tokenizer_files": tokenizer_files_sha256,
        "settings": {k: v for k, v in settings.items() if k not in ("max_output_gb", "min_free_gb")},
        "code_sha256": code_sha256(),
    }
    fingerprint = fingerprint_of(record)
    pass_dirs = [out_root / f"pass-{p}" for p in range(n_passes)]
    remote_dirs = [f"{remote_root.rstrip('/')}/{split}/{stream}/pass-{p}" for p in range(n_passes)] if uploader else []
    if all(_complete(d, fingerprint, uploader, remote_dirs[p] if uploader else None)
           for p, d in enumerate(pass_dirs)):
        log(f"m3-pack {split}/{stream}: every pass is already packed (fingerprint {fingerprint})")
        return {"skipped": True, "fingerprint": fingerprint, "passes": [str(d) for d in pass_dirs]}
    states = [
        PassState(p, PackedWriter(d, config.seq_len, config.part_sequences, fingerprint, uploader=uploader,
                                  remote_dir=remote_dirs[p] if uploader else None),
                  SequencePacker(config.seq_len, config.cut_window, config.lookahead, eos))
        for p, d in enumerate(pass_dirs)
    ]

    streams = [LanguageStream(s, i) for i, s in enumerate(splits.values())]
    n_groups = 0
    try:
        for _, group, files in merge_groups(streams):
            n_groups += 1
            lang_tokens: dict[str, int] = {}
            for f in files:
                lang_tokens[f.language] = lang_tokens.get(f.language, 0) + len(f.tokens) + 1
            total = sum(lang_tokens.values())
            if total > config.max_repo_tokens:
                raise PackError(f"{group!r}: {total:,} tokens is over max_repo_tokens")
            primary = primary_language(lang_tokens)
            passes = 1.0 if held_out else config.passes_of(primary)
            ranked = rerank(files)
            for state in states:
                if not in_pass(config.seed, group, passes, state.index):
                    continue
                pieces = _pieces(state, group, primary, ranked, eos, encoder, config, splits)
                if state.index == 0 or config.shuffle_repos <= 1:
                    _feed(state, pieces)
                else:
                    state.buffer.append(pieces)
                    state.buffered_tokens += sum(len(p) for p in pieces)
                    while state.buffer and (len(state.buffer) >= config.shuffle_repos
                                            or state.buffered_tokens >= config.shuffle_tokens):
                        _feed(state, _pop_random(state, config.seed))
            if n_groups % 20000 == 0:
                log(f"m3-pack {split}/{stream}: {n_groups:,} groups, peak RSS {peak_rss_bytes() / 2**30:.2f} GiB")
        if n_groups != summary["groups"]:
            raise PackError(f"the merge saw {n_groups} groups, the pre-pass {summary['groups']}")
    except TrainReadyError as error:
        raise PackError(f"reading the input failed; nothing of this run is valid: {error}") from error

    report = {"split": split, "stream": stream, "fingerprint": fingerprint, "groups": n_groups,
              "prepass": summary, "passes": []}
    for state in states:
        while state.buffer:
            _feed(state, _pop_random(state, config.seed))
        for sequence in state.packer.finish():
            state.writer.add(sequence)
        parts = state.writer.close()
        _write_docs(state, state.writer.dir)
        manifest = _pass_manifest(state, record, fingerprint, parts, config, n_passes)
        manifest["docs_sha256"] = file_sha256(state.writer.dir / "docs.parquet")
        manifest["prepass_sha256"] = prepass_sha256
        write_json(state.writer.dir / "manifest.json", manifest)
        if uploader is not None:
            d = state.writer.dir
            uploader.put([d / "docs.parquet", d / "progress.json", d / "manifest.json"], remote_dirs[state.index],
                         delete=False)
        report["passes"].append({k: manifest[k] for k in ("pass", "sequences", "tokens", "docs", "realised_tokens",
                                                           "dropped_tail_tokens", "capped_groups")}
                                | {"parts_written": state.writer.written, "parts_replayed": state.writer.replayed})
    report["seconds"] = round(time.time() - started, 1)
    report["peak_rss_bytes"] = peak_rss_bytes()
    write_json(out_root / "last-run.json", report)
    if uploader is not None:
        remote_out = f"{remote_root.rstrip('/')}/{split}/{stream}"
        uploader.put([out_root / "prepass.parquet", out_root / "last-run.json"], remote_out, delete=False)
        uploader.drain()
        report["uploaded"] = {"files": uploader.files_sent, "bytes": uploader.bytes_sent, "remote": remote_out}
    return report


def _complete(directory: Path, fingerprint: str, uploader=None, remote_dir: str | None = None) -> bool:
    path = directory / "manifest.json"
    if not path.exists() or json.loads(path.read_text()).get("fingerprint") != fingerprint:
        return False
    if uploader is None:
        return True
    return uploader.uploaded(remote_dir, "manifest.json", path.stat().st_size, file_sha256(path))


def _pop_random(state: PassState, seed: int) -> list[Piece]:
    u = order.bucket(seed, f"shuffle\n{state.index}\n{state.draws}")
    state.draws += 1
    k = min(int(u * len(state.buffer)), len(state.buffer) - 1)
    state.buffer[k], state.buffer[-1] = state.buffer[-1], state.buffer[k]
    pieces = state.buffer.pop()
    state.buffered_tokens -= sum(len(p) for p in pieces)
    return pieces


def _feed(state: PassState, pieces: list[Piece]) -> None:
    for piece in pieces:
        for sequence in state.packer.add(piece):
            state.writer.add(sequence)


def _pieces(state: PassState, group: str, primary: str, files: list[RepoFile], eos: int, encoder: PathEncoder,
            config: PackConfig, splits: dict[str, TrainReadySplit]) -> list[Piece]:
    counts = {"tokens": 0, "dropped": 0, "refused": 0}

    def header(f: RepoFile) -> np.ndarray | None:
        if not splits[f.language].grouped and not config.headers_ungrouped:
            return None
        if header_dropped(config.seed, state.index, group, f.path, config.header_drop):
            counts["dropped"] += 1
            return None
        try:
            return encoder.encode_array(f.path + "\n")
        except BpeError:
            counts["refused"] += 1
            return None

    layout = layout_repo(files, eos, header)
    state.header_tokens += layout.header_tokens
    state.headers_dropped += counts["dropped"]
    state.headers_refused += counts["refused"]
    kind = "repo" if group.startswith("repo\n") else "doc"
    n = len(layout.tokens)
    if n > config.cap_tokens:
        units = cap_units(n, layout.cuts, config.seq_len, config.cut_window)
        runs = capped_runs(units, cap_select(units, config.cap_tokens, config.seed, state.index, group))
        state.capped_groups += 1
        kept = sum(e - s for s, e in runs)
        state.capped_dropped_tokens += n - kept
        scale = kept / n
        lang_tokens = {k: v * scale for k, v in layout.lang_tokens.items()}  # approximate: shares of the repo
        kind = "repo-capped"
    else:
        runs = [(0, n)]
        lang_tokens = layout.lang_tokens
    for k, v in lang_tokens.items():
        state.lang_tokens[k] = state.lang_tokens.get(k, 0) + v
    row = state.by_primary.setdefault(primary, {"groups": 0, "tokens": 0})
    row["groups"] += 1
    pieces = []
    for s, e in runs:
        doc = len(state.docs)
        state.docs.append((doc, kind, group, primary, e - s, len(files)))
        row["tokens"] += e - s
        pieces.append(run_piece(layout.tokens, layout.cuts, s, e, doc, eos))
    return pieces


def _write_docs(state: PassState, directory: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    cols = list(zip(*state.docs, strict=True)) if state.docs else [[]] * 6
    table = pa.table({
        "doc_id": pa.array(cols[0], pa.int64()), "kind": pa.array(cols[1], pa.string()),
        "group": pa.array(cols[2], pa.string()), "primary": pa.array(cols[3], pa.string()),
        "tokens": pa.array(cols[4], pa.int64()), "files": pa.array(cols[5], pa.int64()),
    })
    pq.write_table(table, directory / "docs.parquet", compression="zstd")


def _pass_manifest(state: PassState, record: dict, fingerprint: str, parts: list[dict], config: PackConfig,
                   n_passes: int) -> dict:
    sequences = sum(p["sequences"] for p in parts)
    stats = state.packer.stats
    return {
        "dataset": "M3 packed v1",
        "format_version": PACKED_FORMAT_VERSION,
        "format": {
            "tokens": "part-NNNNN.tokens.bin.zst: uint16, sequences x seq_len tokens",
            "prev": "part-NNNNN.prev.npy: uint16 per sequence, r_0 (the real token before it; EOS at a true start)",
            "segments": "part-NNNNN.segments.npy: int64 rows (sequence in part, start, doc id, prev) where doc runs "
                        "start; prev = the real token before the run (EOS at a doc start)",
            "docs": "docs.parquet: doc_id, kind (repo / repo-capped / doc), group, primary language, tokens, files",
            "layout": "per repo: EOS, then per file [path header = path + newline] tokens EOS (one EOS between files, "
                      "EOS EOS between repos); per English document: EOS text EOS. A repo / document that starts a "
                      "sequence has its separator EOS as r_0, not as a token: every doc sees exactly one EOS first",
        },
        "fingerprint": fingerprint,
        "code_sha256": record["code_sha256"],
        "loader": LOADER_RULE,
        "pass": state.index,
        "passes": n_passes,
        "split": record["split"],
        "stream": record["stream"],
        "seq_len": config.seq_len,
        "dtype": "uint16",
        "sequences": sequences,
        "tokens": sequences * config.seq_len,
        "docs": len(state.docs),
        "inputs": record["inputs"],
        "tokenizer_files": record["tokenizer_files"],
        "settings": record["settings"],
        "realised_tokens": {k: int(round(v)) for k, v in sorted(state.lang_tokens.items())},
        "by_primary": state.by_primary,
        "header_tokens": state.header_tokens,
        "headers_dropped": state.headers_dropped,
        "headers_refused_special_text": state.headers_refused,
        "capped_groups": state.capped_groups,
        "capped_dropped_tokens": state.capped_dropped_tokens,
        "dropped_tail_tokens": stats.dropped_tail_tokens,
        "aligned_cuts": stats.aligned_cuts,  # residual 0: the next sequence starts at a file start
        "near_cuts": stats.near_cuts,
        "plain_cuts": stats.plain_cuts,
        "filler_pieces": stats.filler_pieces,
        "separators_as_r0": stats.separators_as_r0,  # sequences x seq_len + these + dropped_tail = tokens fed
        "parts": parts,
    }
