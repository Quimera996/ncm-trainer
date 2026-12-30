"""`ncm-train m3-read` (check / time one train-ready split) and `ncm-train m3-pack` (pack one split and stream)."""

from __future__ import annotations

import argparse
import json
import time

DEFAULT_TOKENIZER = "tokenizer-32768"
ENGLISH = "english"


def add_parser(commands) -> None:
    read = commands.add_parser("m3-read", help="read one M3 train-ready split (streaming) and check it")
    _source_args(read)
    read.add_argument("--language", required=True)
    read.add_argument("--split", required=True)
    read.add_argument("--chunk", type=int, action="append", help="read only this chunk index (repeatable)")

    pack = commands.add_parser("m3-pack", help="pack M3 train-ready data into repo-level training sequences")
    _source_args(pack)
    pack.add_argument("--split", required=True)
    pack.add_argument("--languages", required=True, help="comma-separated train-ready languages (one stream)")
    pack.add_argument("--stream", default="code", help="output stream name (code, english)")
    pack.add_argument("--out", required=True, help="local output folder (<out>/<split>/<stream>/pass-N/)")
    pack.add_argument("--tokenizer", default=DEFAULT_TOKENIZER,
                      help="folder of the BPE pickles, relative to the input root (default %(default)s)")
    pack.add_argument("--vocab-size", type=int, default=32768)
    pack.add_argument("--seq-len", type=int, default=8192)
    pack.add_argument("--cap-tokens", type=int, default=2_000_000)
    pack.add_argument("--seed", type=int, default=2027)
    pack.add_argument("--part-sequences", type=int, default=2048)
    pack.add_argument("--max-output-gb", type=float, default=3.0)
    pack.add_argument("--min-free-gb", type=float, default=8.0)
    pack.add_argument("--sample", type=int, default=0, help="print the first N tokens of the first sequence, decoded")
    up = pack.add_argument_group("upload: each part is copied, verified on the remote and deleted locally")
    up.add_argument("--upload-dest", help="host:/abs/folder for <split>/<stream>/pass-N/ (needs --control-path)")
    up.add_argument("--identity", help="SSH key, to open (or re-open) the ControlMaster when it is not live")
    up.add_argument("--known-hosts", help="a private known_hosts with the host's key (required with --identity)")
    up.add_argument("--forbid-remote", action="append", default=[],
                    help="a remote prefix never written to (repeatable; /tmp, /var/tmp, /dev/shm always are)")
    up.add_argument("--bwlimit-kbps", type=int, default=12000)
    up.add_argument("--monitor-seconds", type=float, default=60, help="remote MemAvailable check interval (>= 60)")


def _source_args(parser) -> None:
    parser.add_argument("root", help="train-ready root: a local folder, or host:/abs/path (needs --control-path)")
    parser.add_argument("--control-path", help="socket of an open SSH ControlMaster to the host (never opens its own)")


def run(args: argparse.Namespace) -> None:
    from ncm_train.m3data.bpe import BpeError
    from ncm_train.m3data.packed import PackedError
    from ncm_train.m3data.pipeline import PackError
    from ncm_train.m3data.remote import RemoteError
    from ncm_train.m3data.source import SourceError, source_from
    from ncm_train.m3data.trainready import TrainReadyError
    from ncm_train.m3data.zstd import ZstdError

    source = None
    try:
        source = source_from(args.root, args.control_path)
        if args.command == "m3-read":
            result = read_split(source, args.language, args.split, args.chunk)
        else:
            result = pack_split(source, args)
    except (BpeError, PackedError, PackError, RemoteError, SourceError, TrainReadyError, ZstdError,
            FileNotFoundError) as error:
        raise SystemExit(f"ncm-train {args.command}: {error}") from error
    finally:
        if source is not None and hasattr(source, "close"):
            source.close()
    print(json.dumps(result, indent=1))


def read_split(source, language: str, split: str, chunks: list[int] | None = None) -> dict:
    from ncm_train.m3data.pipeline import peak_rss_bytes
    from ncm_train.m3data.trainready import TrainReadyError, TrainReadySplit, chunk_name

    started = time.time()
    data = TrainReadySplit(source, language, split)
    chosen = [c for c in data.chunks if chunks is None or c.index in chunks]
    if chunks is not None and len(chosen) != len(set(chunks)):
        raise TrainReadyError(f"{language}/{split} has chunks {[c.index for c in data.chunks]}, not {chunks}")
    files = tokens = 0
    for record in data.iter_files(chunks=[c.index for c in chosen]):
        files += 1
        tokens += len(record.tokens) + 1
    want = (sum(c.n_files for c in chosen), sum(c.tokens for c in chosen))
    if (files, tokens) != want:
        raise TrainReadyError(f"read {files} files / {tokens} tokens, the manifest says {want[0]} / {want[1]}")
    seconds = time.time() - started
    packed = sum(c.files[chunk_name(c.index, "tokens.bin.zst")]["bytes"] for c in chosen)
    return {"language": language, "split": split, "chunks": [c.index for c in chosen], "files": files,
            "tokens": tokens, "seconds": round(seconds, 1), "compressed_bytes": packed,
            "compressed_mb_per_s": round(packed / 1e6 / max(seconds, 1e-9), 1),
            "raw_mb_per_s": round(2 * tokens / 1e6 / max(seconds, 1e-9), 1),
            "tokens_per_s": round(tokens / max(seconds, 1e-9)), "peak_rss_bytes": peak_rss_bytes()}


def pack_split(source, args) -> dict:
    from ncm_train.m3data.bpe import PathEncoder
    from ncm_train.m3data.packed import PackedPass
    from ncm_train.m3data.pipeline import PackConfig, PackError, pack

    encoder, files_sha = PathEncoder.from_source(source, args.tokenizer, args.vocab_size)
    config = PackConfig(seq_len=args.seq_len, cap_tokens=args.cap_tokens, seed=args.seed,
                        part_sequences=args.part_sequences, vocab_size=args.vocab_size,
                        max_output_gb=args.max_output_gb, min_free_gb=args.min_free_gb)
    languages = [lang.strip() for lang in args.languages.split(",") if lang.strip()]
    stream = args.stream
    if ENGLISH in languages:
        if len(languages) > 1:
            raise PackError("English is its own stream (masked per document, its own passes): pack it alone with "
                            "--languages english")
        stream = ENGLISH if stream == "code" else stream
    elif stream == ENGLISH:
        raise PackError("the english stream holds only --languages english")
    uploader = watch = remote = None
    remote_root = None
    if args.upload_dest:
        uploader, watch, remote, remote_root = _uploader(args)
    try:
        report = pack(source, args.split, languages, args.out, encoder, files_sha, config, stream,
                      uploader=uploader, remote_root=remote_root)
    except BaseException:
        if uploader is not None:
            uploader.abort()  # a failed run uploads nothing more
        raise
    finally:
        if uploader is not None:
            watch.close()  # first: it resumes a paused copy, so the uploader can end
            uploader.close()
            remote.close()
    if args.sample and not report.get("skipped") and uploader is None:
        first = PackedPass(f"{args.out}/{args.split}/{stream}/pass-0")
        if len(first):
            seq = first.sequence(0)
            text = encoder.decode(seq.tokens[: args.sample]).decode("utf-8", errors="replace")
            report["sample"] = {"prev": seq.prev, "doc_ids": sorted(set(seq.doc_ids.tolist()))[:10], "text": text}
    return report


def _uploader(args):
    from pathlib import Path

    from ncm_train.m3data.remote import MemoryWatch, RemoteError, RemoteSettings, SshRemote, Uploader, UploadLedger

    if ":" not in args.upload_dest:
        raise RemoteError("--upload-dest is host:/abs/folder")
    if not args.control_path:
        raise RemoteError("--upload-dest needs --control-path (the ControlMaster socket)")
    if args.monitor_seconds < 60:
        raise RemoteError("--monitor-seconds must be >= 60")
    host, dest = args.upload_dest.split(":", 1)
    settings = RemoteSettings(host=host, dest=dest, control_path=args.control_path, identity=args.identity,
                              known_hosts=args.known_hosts, bwlimit_kbps=args.bwlimit_kbps,
                              monitor_seconds=args.monitor_seconds, forbidden=tuple(args.forbid_remote))
    log = _stderr
    remote = SshRemote(settings, log=log)
    remote.open()
    watch = None
    try:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        ledger = UploadLedger(Path(args.out) / "upload-ledger.json")
        watch = MemoryWatch(remote, settings.pause_below_mb, settings.resume_above_mb, settings.monitor_seconds, log)
        watch.start()
        uploader = Uploader(remote, ledger, watch, log)
    except BaseException:
        if watch is not None:
            watch.close()
        remote.close()  # ends the master only if this run opened it
        raise
    return uploader, watch, remote, dest


def _stderr(message: str) -> None:
    import sys

    print(message, file=sys.stderr, flush=True)
