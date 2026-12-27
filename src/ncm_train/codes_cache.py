"""Pre-encoded codes of the frozen tokenizer, so generator training does not encode every window again.

The codes of a window never change while the tokenizer is frozen. `ncm-train encode-codes` encodes
every window of a split once (in the order of the window index) and writes them to `<dir>/<split>.npy`
(an array of [windows, codes per window] in the smallest unsigned integer type that holds the codebooks)
and a header `<dir>/<split>.json`. A generator run with `data.codes_dir` reads the codes of its sampled
windows from there instead of encoding them, and refuses a cache that was made for another tokenizer,
another window set or another token file.

An encode writes in blocks and records its progress in `<split>.partial.json` after every block; the
header is written last. An interrupted encode continues where it stopped when run again.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from ncm_train.data import TokenWindows
from ncm_train.runtime import no_autocast
from ncm_train.upstream import codebook_sizes, encode_chunk_size, encode_codes, level_lengths, upstream_record

CODES_FORMAT = 1
SPLITS = ("train", "valid")
BLOCK_CHUNKS = 64  # encode chunks per written block (one progress record per block)


def codes_dtype(sizes: list[int]) -> np.dtype:
    """The smallest unsigned integer type that holds every code of codebooks of these sizes."""
    largest = max(int(size) for size in sizes) - 1
    for dtype in (np.uint8, np.uint16, np.uint32):
        if largest <= np.iinfo(dtype).max:
            return np.dtype(dtype)
    return np.dtype(np.int64)


def paths(codes_dir: str | Path, split: str) -> dict[str, Path]:
    codes_dir = Path(codes_dir)
    return {
        "array": codes_dir / f"{split}.npy",
        "header": codes_dir / f"{split}.json",
        "partial": codes_dir / f"{split}.partial.json",
    }


def sha256_of_file(path: str | Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path: str | Path, with_hash: bool = True) -> dict:
    """Size, modification time and (unless `with_hash` is off) SHA-256 of the token file."""
    path = Path(path)
    stat = path.stat()
    identity = {"path": str(path.resolve()), "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
    if with_hash:
        identity["sha256"] = sha256_of_file(path)
    return identity


def expected_identity(vqvae: torch.nn.Module, tokenizer_fingerprint: str, windows: TokenWindows,
                      data_file: str | Path, with_hash: bool = True) -> dict:
    """What a cache must have been made from to serve this run's windows of one split."""
    return {
        "format": CODES_FORMAT,
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "upstream_commit": upstream_record()["commit"],  # the quantizer code that computed the codes
        "level_lengths": level_lengths(vqvae),
        "codebook_sizes": codebook_sizes(vqvae),
        "dtype": codes_dtype(codebook_sizes(vqvae)).name,
        "window": windows.identity(),
        "data": file_identity(data_file, with_hash=with_hash),
    }


def _same_data(found: dict, data_file: str | Path) -> str | None:
    """None when the token file is the one the cache was made from, else what differs. Same size and
    modification time is taken as the same file; otherwise the file's SHA-256 decides."""
    now = file_identity(data_file, with_hash=False)
    if found.get("size") != now["size"]:
        return f"token file size (cache {found.get('size')}, now {now['size']} bytes)"
    if found.get("mtime_ns") == now["mtime_ns"]:
        return None
    digest = sha256_of_file(data_file)
    if found.get("sha256") != digest:
        return f"token file content (SHA-256 cache {str(found.get('sha256'))[:12]}..., now {digest[:12]}...)"
    return None


def differences(found: dict, vqvae: torch.nn.Module, tokenizer_fingerprint: str, windows: TokenWindows,
                data_file: str | Path) -> list[str]:
    """What differs between a cache's header (or progress record) and this run; empty when it fits."""
    expected = expected_identity(vqvae, tokenizer_fingerprint, windows, data_file, with_hash=False)
    problems = []
    if found.get("format") != CODES_FORMAT:
        problems.append(f"format (cache {found.get('format')}, this code {CODES_FORMAT})")
    if found.get("tokenizer_fingerprint") != tokenizer_fingerprint:
        problems.append(
            f"tokenizer fingerprint (cache {str(found.get('tokenizer_fingerprint'))[:12]}... from "
            f"{found.get('tokenizer_path')}, run {tokenizer_fingerprint[:12]}...)")
    then, now = found.get("upstream_commit"), expected["upstream_commit"]
    if then and now and then != now:  # compared when both are known (a copy without .git has none)
        problems.append(f"upstream commit (cache {then[:12]}, run {now[:12]})")
    for key in ("level_lengths", "codebook_sizes", "dtype"):
        if found.get(key) != expected[key]:
            problems.append(f"{key.replace('_', ' ')} (cache {found.get(key)}, run {expected[key]})")
    cached_window, window = found.get("window") or {}, expected["window"]
    for key in ("length", "mode", "short_stories", "pad_token_id", "count", "starts_sha256"):
        if key == "pad_token_id" and window[key] is None:
            # no padding in this run: the pad id does not matter (caches written before the identity
            # recorded it only with padding hold the config's pad id here)
            continue
        if cached_window.get(key) != window[key]:
            shown = (lambda v: str(v)[:12] + "...") if key == "starts_sha256" else repr
            problems.append(f"window {key} (cache {shown(cached_window.get(key))}, run {shown(window[key])})")
    if not problems:  # the token file is hashed only when everything else fits
        data = _same_data(found.get("data") or {}, data_file)
        if data:
            problems.append(data)
    return problems


def _array_fits(path: Path, count: int, width: int, dtype: np.dtype) -> bool:
    """Whether `path` is a readable .npy array of `count` x `width` codes of `dtype`."""
    try:
        array = np.load(path, mmap_mode="r")
    except (OSError, ValueError):
        return False
    return tuple(array.shape) == (count, width) and array.dtype == dtype


def _write_json(path: Path, record: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class CodesCache:
    """The codes of one split, memory-mapped; `get` returns int64 codes of given window indices."""

    def __init__(self, array: np.ndarray, header: dict, path: Path):
        self.array = array
        self.header = header
        self.path = path

    def __len__(self) -> int:
        return int(self.array.shape[0])

    def get(self, indices: np.ndarray) -> np.ndarray:
        return np.asarray(self.array[np.asarray(indices, dtype=np.int64)], dtype=np.int64)


def open_codes(codes_dir: str | Path, split: str, vqvae: torch.nn.Module, tokenizer_fingerprint: str,
               windows: TokenWindows, data_file: str | Path, required: bool = True) -> CodesCache | None:
    """Open the cached codes of `split` and check that they belong to this run.

    With `required`, raises when they are missing, were made for another tokenizer, upstream commit,
    window set or token file (naming what differs), or are not finished. Without, returns None in all
    those cases (printing why, unless they are simply not there).
    """
    try:
        return _open_checked(codes_dir, split, vqvae, tokenizer_fingerprint, windows, data_file, required)
    except (OSError, ValueError) as error:
        if required:
            raise
        print(f"[codes] the {split} codes in {codes_dir} are not used: {error}", flush=True)
        return None


def _open_checked(codes_dir, split, vqvae, tokenizer_fingerprint, windows, data_file, required) -> CodesCache | None:
    where = paths(codes_dir, split)
    if not where["header"].is_file():
        if where["partial"].is_file():
            record = json.loads(where["partial"].read_text(encoding="utf-8"))
            raise ValueError(
                f"The {split} codes in {codes_dir} are not finished ({record.get('done')} of "
                f"{(record.get('window') or {}).get('count')} windows): run `ncm-train encode-codes` again "
                f"to continue")
        if required:
            raise FileNotFoundError(
                f"No {split} codes in {codes_dir} (data.codes_dir): run `ncm-train encode-codes --config "
                f"<this config> --split {split}` first")
        return None
    header = json.loads(where["header"].read_text(encoding="utf-8"))
    problems = differences(header, vqvae, tokenizer_fingerprint, windows, data_file)
    if problems:
        raise ValueError(
            f"The {split} codes in {codes_dir} were not made for this run; they differ in: "
            + "; ".join(problems)
            + ". Encode them again with `ncm-train encode-codes` (into another directory, or with --overwrite).")
    array = np.load(where["array"], mmap_mode="r")
    shape = (int(header["window"]["count"]), sum(header["level_lengths"]))
    if tuple(array.shape) != shape or array.dtype.name != header["dtype"]:
        raise ValueError(f"{where['array']} holds {array.dtype.name} {tuple(array.shape)}, its header says "
                         f"{header['dtype']} {shape}")
    return CodesCache(array, header, where["array"])


@torch.no_grad()
def encode_split(vqvae: torch.nn.Module, tokenizer_fingerprint: str, tokenizer_path: str | Path,
                 windows: TokenWindows, data_file: str | Path, codes_dir: str | Path, split: str,
                 limit: int | None = None, overwrite: bool = False, report_seconds: float = 30.0) -> dict:
    """Encode every window of `windows` (in index order) into `codes_dir`; resumable.

    Returns {"split", "count" (windows in the split), "window_length", "status" ("done", "already done"
    or "stopped at limit"), "windows" (encoded in this call), "seconds"}. `limit` stops after that many
    windows in all (leaving a resumable, unfinished encode; for timing). `overwrite` replaces codes
    (finished or not) made for something else; codes that fit this run are kept and continued.
    """
    codes_dir = Path(codes_dir)
    codes_dir.mkdir(parents=True, exist_ok=True)
    where = paths(codes_dir, split)
    device = next(vqvae.parameters()).device
    count = len(windows)
    summary = {"split": split, "count": count, "window_length": int(windows.spec.length)}
    sizes = codebook_sizes(vqvae)
    dtype = codes_dtype(sizes)
    width = sum(level_lengths(vqvae))
    if where["header"].is_file():
        header = json.loads(where["header"].read_text(encoding="utf-8"))
        problems = differences(header, vqvae, tokenizer_fingerprint, windows, data_file)
        if problems and not overwrite:
            raise ValueError(
                f"{where['header']} holds {split} codes made for something else ({'; '.join(problems)}). "
                f"Choose another --out, or pass --overwrite to replace them.")
        if not problems and _array_fits(where["array"], count, width, dtype):
            return {**summary, "status": "already done", "windows": count, "seconds": 0.0}
        if not problems:
            print(f"[encode-codes] {split}: {where['header'].name} fits this run but {where['array'].name} is "
                  f"missing or has another shape or type: encoding again", flush=True)

    identity = expected_identity(vqvae, tokenizer_fingerprint, windows, data_file)
    identity["tokenizer_path"] = str(Path(tokenizer_path).resolve())
    done = 0
    if where["partial"].is_file():
        record = json.loads(where["partial"].read_text(encoding="utf-8"))
        problems = differences(record, vqvae, tokenizer_fingerprint, windows, data_file)
        if problems and not overwrite:
            raise ValueError(
                f"{where['partial']} is an unfinished encode of {split} codes made for something else "
                f"({'; '.join(problems)}). Choose another --out, or pass --overwrite to replace it.")
        if not problems and _array_fits(where["array"], count, width, dtype):
            done = int(record["done"])
    if done > 0:
        where["header"].unlink(missing_ok=True)
        array = np.load(where["array"], mmap_mode="r+")
        print(f"[encode-codes] {split}: continuing at window {done:,} of {count:,}", flush=True)
    else:
        # The records go first: an interrupt after the array is recreated must not leave a progress
        # record (or header) that claims rows the new, empty array does not hold.
        where["partial"].unlink(missing_ok=True)
        where["header"].unlink(missing_ok=True)
        array = np.lib.format.open_memmap(where["array"], mode="w+", dtype=dtype, shape=(count, width))
        _write_json(where["partial"], {**identity, "done": 0})

    chunk = encode_chunk_size(vqvae)
    block = chunk * BLOCK_CHUNKS
    stop = count if limit is None else min(count, int(limit))
    started = last_report = time.perf_counter()
    first = done
    while done < stop:
        end = min(done + block, stop)
        tokens = torch.from_numpy(windows.get(np.arange(done, end))).to(device)
        with no_autocast(device.type):
            codes = encode_codes(vqvae, tokens)
        array[done:end] = codes.cpu().numpy().astype(dtype)
        array.flush()
        done = end
        _write_json(where["partial"], {**identity, "done": done})
        now = time.perf_counter()
        if now - last_report >= report_seconds or done == stop:
            rate = (done - first) / max(now - started, 1e-9)
            left = (count - done) / rate if rate > 0 else float("inf")
            print(f"[encode-codes] {split}: {done:,}/{count:,} windows ({100 * done / count:.1f} %), "
                  f"{rate:,.0f} windows/s, {left / 60:.1f} min left", flush=True)
            last_report = now
    seconds = time.perf_counter() - started
    del array
    if done < count:
        return {**summary, "status": "stopped at limit", "windows": done - first, "seconds": seconds}
    header = {**identity, "complete": True, "split": split, "file": where["array"].name,
              "encode": {"device": str(device), "chunk_windows": chunk, "seconds_last_session": seconds,
                         "torch": torch.__version__}}
    _write_json(where["header"], header)
    where["partial"].unlink(missing_ok=True)
    return {**summary, "status": "done", "windows": done - first, "seconds": seconds}


def encode_for_config(config, splits: tuple[str, ...], out: str | Path | None = None, device: str = "auto",
                      limit: int | None = None, overwrite: bool = False) -> list[dict]:
    """`ncm-train encode-codes`: encode the windows of `splits` exactly as a generator run with `config`
    cuts them, with its frozen tokenizer, into `out` (default: the config's `data.codes_dir`). With continuation
    these are the successor windows of its pairs (the prompts are read as tokens); with `data.pairs_dir` the targets
    of its pairs, fitted to the window (tokens, end token, pad), and the cache is tied to the npz's SHA-256."""
    from ncm_train.data import WindowPairs, generator_windows, split_data_file
    from ncm_train.generator_trainer import load_frozen_tokenizer
    from ncm_train.pairs import PromptPairs
    from ncm_train.runtime import pick_device, release_cached_memory
    from ncm_train.upstream import use_upstream

    if config.stage != "generator":
        raise ValueError(f"encode-codes needs a generator config, this is a {config.stage} config")
    out = out or config.data.codes_dir
    if not out:
        raise ValueError("Say where the codes go: --out DIR, or data.codes_dir in the config")
    use_upstream(config.upstream.path)
    torch_device = pick_device(device)
    vqvae, _, fingerprint = load_frozen_tokenizer(config.tokenizer.path, torch_device)
    results = []
    for split in splits:
        windows = generator_windows(config, split, int(vqvae.context_length))
        kind = ("targets of prompt-and-target pairs" if isinstance(windows, PromptPairs) else
                "successor windows of prompt-and-window pairs" if isinstance(windows, WindowPairs) else "windows")
        print(f"[encode-codes] {split}: {len(windows):,} {kind} of {windows.spec.length} tokens "
              f"({windows.spec.mode}/{windows.spec.short_stories}) on {torch_device}, "
              f"{codes_dtype(codebook_sizes(vqvae)).name} codes, {sum(level_lengths(vqvae))} per window -> {out}",
              flush=True)
        result = encode_split(vqvae, fingerprint, config.tokenizer.path, windows, split_data_file(config, split), out,
                              split, limit=limit, overwrite=overwrite)
        print(f"[encode-codes] {split}: {result['status']}, {result['windows']:,} windows encoded in "
              f"{result['seconds']:.1f} s", flush=True)
        results.append(result)
        release_cached_memory(torch_device)
    return results
