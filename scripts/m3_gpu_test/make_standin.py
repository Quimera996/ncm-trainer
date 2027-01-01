"""A small, self-consistent packed set made of real packed parts, for the GPU test before the full packing is done
(docs/m3-gpu-test.md, "Data", option B).

The loaders need complete pass sets with manifests, and a packing run writes its manifests only at the end. This takes
the first parts of one pass that the packer has already verified (its progress.json, or its manifest), copies them
into a one-pass packing of its own (a new fingerprint: it never mixes with the real packing), and does the same with
the next parts as a stand-in validation split (no loader of the test reads validation sequences; they only have to
exist). Tokens, doc boundaries and r_0 are the real packer's, so speed and the mask's sparsity are those of real
sequences; the language mix is that one stream's. Speed numbers only: never train on it.

    uv run python scripts/m3_gpu_test/make_standin.py --source <pass folder with progress.json and part files> \\
        --train-parts 16 --valid-parts 2 --out <stand-in root>
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from ncm_train.m3data.packed import LOADER_RULE, PACKED_FORMAT_VERSION, file_sha256, part_name, write_json

PART_FILES = ("tokens.bin.zst", "prev.npy", "segments.npy")


def verified_parts(source: Path) -> tuple[list[dict], dict]:
    """The source's verified part entries in index order (only those whose files are all present), and its manifest
    or progress header."""
    if (source / "manifest.json").is_file():
        header = json.loads((source / "manifest.json").read_text())
        entries = list(header["parts"])
    else:
        header = json.loads((source / "progress.json").read_text())
        entries = [header["parts"][key] for key in sorted(header["parts"], key=int)]
    present = [e for e in entries if all((source / part_name(int(e["index"]), kind)).is_file() for kind in PART_FILES)]
    return present, header


def write_standin(source: Path, out: Path, train_parts: int, valid_parts: int, stream: str = "code",
                  seq_len: int | None = None, check: bool = True) -> dict:
    entries, header = verified_parts(source)
    if len(entries) < train_parts + valid_parts:
        raise ValueError(f"{source}: {len(entries)} verified parts with their files, {train_parts + valid_parts} "
                         f"asked")
    length = int(seq_len or header.get("seq_len") or 0)
    if not length:
        raise ValueError(f"{source}: progress.json does not give the sequence length: pass --seq-len")
    fingerprint = f"standin-{header.get('fingerprint', 'unknown')[:16]}"
    counts = {}
    for split, chosen in (("train", entries[:train_parts]), ("validation", entries[train_parts:][:valid_parts])):
        directory = out / split / stream / "pass-0"
        directory.mkdir(parents=True, exist_ok=False)
        parts = []
        for new_index, entry in enumerate(chosen):
            old_index = int(entry["index"])
            files = {}
            for kind in PART_FILES:
                old_name, new_name = part_name(old_index, kind), part_name(new_index, kind)
                shutil.copyfile(source / old_name, directory / new_name)
                info = dict(entry["files"][old_name])
                copied = directory / new_name
                if check and (copied.stat().st_size != info["bytes"] or file_sha256(copied) != info["sha256"]):
                    raise ValueError(f"{source / old_name}: size / SHA-256 differ from the packer's record")
                files[new_name] = info
            parts.append({**entry, "index": new_index, "files": files, "standin_source_index": old_index})
        count = sum(int(p["sequences"]) for p in parts)
        write_json(directory / "manifest.json", {
            "format_version": PACKED_FORMAT_VERSION, "fingerprint": f"{fingerprint}-{split}", "loader": LOADER_RULE,
            "pass": 0, "passes": 1, "split": split, "stream": stream, "seq_len": length, "dtype": "uint16",
            "sequences": count, "tokens": count * length, "parts": parts,
            "standin": {"source": "/".join(Path(source).resolve().parts[-3:]),  # <split>/<stream>/pass-N only
                        "source_fingerprint": header.get("fingerprint"),
                        "note": "GPU speed test only, not a training set"}})
        counts[split] = {"parts": len(parts), "sequences": count}
    return counts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", required=True, help="a pass folder: progress.json (or manifest.json) + parts")
    parser.add_argument("--out", required=True, help="the stand-in root to write (train/, validation/)")
    parser.add_argument("--train-parts", type=int, default=16)
    parser.add_argument("--valid-parts", type=int, default=2)
    parser.add_argument("--stream", default="code")
    parser.add_argument("--seq-len", type=int,
                        help="the packed sequence length (8192 for M3); needed when the source has only progress.json")
    args = parser.parse_args(argv)
    try:
        counts = write_standin(Path(args.source), Path(args.out), args.train_parts, args.valid_parts, args.stream,
                               args.seq_len)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        raise SystemExit(f"make_standin: {error}") from error
    print(json.dumps({"event": "standin", "out": args.out, **counts}), flush=True)


if __name__ == "__main__":
    main()
