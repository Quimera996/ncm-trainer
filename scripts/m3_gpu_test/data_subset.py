"""The packed files the first GPU test reads, and only those (docs/m3-gpu-test.md, "Data").

The loaders refuse a partial pass set (`packed.parts_order`: every pass of a stream, every part listed in the
manifests), so the host gets every pass manifest unchanged, but only the part files the test's updates open. Which
parts those are is computed here with the loaders' own code, from the manifests alone:

* the bench (`ncm-train m3-bench`, configs/m3/bench.yaml): per variant, the items of its (warm-up + timed) updates in
  the first phase, located by `PackedSplit` (their groups: `data.buffer_parts` parts each). The validation split is
  not read (the bench evaluates nothing);
* the compressor (`ncm-train benchmark` / `ncm-train tokenizer` on configs/m3/compressor_m3.yaml): the parts of
  `PackedWindows.buffer(seed, step)` for every update it runs, and with `--compressor-eval` the validation parts its
  evaluation reads.

Nothing else is weakened: the host's manifests are the full ones, so the part order, the counts and the data budget
check are those of training; a part the test did not plan to read is missing and fails loudly if read.

    uv run python scripts/m3_gpu_test/data_subset.py --packed <packed root> --out subset.txt \\
        [--copy-to <dir>] [--compressor-steps 35] [--compressor-eval]

<packed root> holds train/<stream>/pass-N and validation/<stream>/pass-N. `--out` gets one path per line, relative to
the root (for `rsync --files-from` / `tar -T`); `--copy-to` also copies them into a folder of the same layout."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from ncm_train.m3data.packed import PackedError, part_name

PART_FILES = ("tokens.bin.zst", "prev.npy", "segments.npy")
BENCH_CONFIG = "configs/m3/bench.yaml"
COMPRESSOR_CONFIG = "configs/m3/compressor_m3.yaml"
# ncm-train benchmark's defaults: --warmup 5 --steps 20 --profile-steps 10 (the check-grads update is step 0)
COMPRESSOR_BENCH_STEPS = 35


def pass_dirs(root: Path, split: str) -> list[Path]:
    from ncm_train.repo_data import find_pass_dirs

    return find_pass_dirs([root / split])


def bench_overrides(root: Path) -> list[str]:
    """The data overrides run_all.sh gives the bench (the same paths as here)."""
    return [f"data.train=[{root / 'train'}]", f"data.valid=[{root / 'validation'}]"]


def compressor_overrides(root: Path) -> list[str]:
    """The data overrides run_all.sh gives the compressor: every pass of each split, listed."""
    train = ",".join(str(p) for p in pass_dirs(root, "train"))
    valid = ",".join(str(p) for p in pass_dirs(root, "validation"))
    return [f"data.packed.train=[{train}]", f"data.packed.valid=[{valid}]"]


def bench_parts(config: str | Path, root: Path, variants: list[str] | None = None, warmup: int | None = None,
                steps: int | None = None, overrides: list[str] | None = None) -> set[tuple[Path, int]]:
    """(pass folder, part index) of every part the bench's variants read."""
    from ncm_train.repo_benchmark import variant_config, variant_list
    from ncm_train.repo_data import PackedSplit

    parts: set[tuple[Path, int]] = set()
    splits: dict[tuple, PackedSplit] = {}
    for variant in variant_list(config, variants):
        cfg = variant_config(config, variant, [*bench_overrides(root), *(overrides or [])])
        seed = int(cfg.seed) if cfg.data.loader_seed is None else int(cfg.data.loader_seed)
        key = (seed, int(cfg.data.buffer_parts))
        if key not in splits:
            splits[key] = PackedSplit(list(cfg.data.train), seed, buffer_parts=key[1], verify=False)
        split = splits[key]
        phase = cfg.train.phases[0]
        updates = (int(cfg.bench.warmup_steps) if warmup is None else warmup) \
            + (int(cfg.bench.steps) if steps is None else steps)
        length = int(phase.seq_len)
        split.pieces_per_sequence(length)
        groups = {split.locate((0, 0), length, item)[:2]
                  for item in range(max(updates, 1) * int(phase.global_batch_size))}
        for epoch, group in groups:
            for stream, pass_index, index in split.groups(epoch)[group]:
                parts.add((split.headers[(stream, pass_index)].dir.resolve(), index))
    return parts


def compressor_parts(config: str | Path, root: Path, steps: int, evaluate: bool = False,
                     overrides: list[str] | None = None) -> set[tuple[Path, int]]:
    """(pass folder, part index) of every part the compressor's first `steps` updates read (and its evaluation)."""
    from ncm_train.config import load_config
    from ncm_train.packed_windows import open_packed_windows

    cfg = load_config(config, [*compressor_overrides(root), *(overrides or [])])
    length = int(cfg.vqvae.context_length)
    train = open_packed_windows(cfg.data.packed, "train", length)
    parts: set[tuple[Path, int]] = set()
    for step in range(steps):
        for k in train.buffer(int(cfg.seed), step):
            pi, index, _, _ = train.parts[int(k)]
            parts.add((train.passes[pi].dir.resolve(), index))
    if evaluate:
        valid = open_packed_windows(cfg.data.packed, "valid", length)
        sequences = set((valid.evaluation_indices(int(cfg.eval.max_windows)) // valid.per_sequence).tolist())
        for sequence in sequences:
            slot = int((valid.part_firsts <= sequence).sum()) - 1
            pi, index, _, _ = valid.parts[slot]
            parts.add((valid.passes[pi].dir.resolve(), index))
    return parts


def subset_files(root: Path, parts: set[tuple[Path, int]]) -> list[tuple[str, int]]:
    """(path relative to the root, bytes) of every manifest and of the chosen parts' files, sizes from the
    manifests."""
    root = root.resolve()
    files: list[tuple[str, int]] = []
    for split in ("train", "validation"):
        for directory in pass_dirs(root, split):
            manifest_path = directory / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            relative = directory.resolve().relative_to(root)
            files.append((str(relative / "manifest.json"), manifest_path.stat().st_size))
            chosen = sorted(index for folder, index in parts if folder == directory.resolve())
            for index in chosen:
                entry = manifest["parts"][index]
                for kind in PART_FILES:
                    name = part_name(index, kind)
                    files.append((str(relative / name), int(entry["files"][name]["bytes"])))
    return files


def copy_subset(root: Path, files: list[tuple[str, int]], target: Path) -> None:
    for relative, _ in files:
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, destination)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--packed", required=True, help="packed root: train/<stream>/pass-N, validation/...")
    parser.add_argument("--out", required=True, help="write the file list here (paths relative to --packed)")
    parser.add_argument("--bench-config", default=BENCH_CONFIG)
    parser.add_argument("--bench-variant", action="append", dest="variants", help="only these variants")
    parser.add_argument("--bench-warmup", type=int, help="default: the config's bench.warmup_steps")
    parser.add_argument("--bench-steps", type=int, help="default: the config's bench.steps")
    parser.add_argument("--compressor-config", default=COMPRESSOR_CONFIG)
    parser.add_argument("--compressor-steps", type=int, default=COMPRESSOR_BENCH_STEPS,
                        help="compressor updates to cover (default 35: ncm-train benchmark's defaults; 2000 for "
                             "the optional 2,000-update run; 0 = no compressor step)")
    parser.add_argument("--compressor-eval", action="store_true",
                        help="also the validation parts the compressor's evaluation reads (the 2,000-update run)")
    parser.add_argument("--copy-to", help="also copy the files into this folder (same layout)")
    parser.add_argument("overrides", nargs="*", help="bench config overrides (as run_all.sh passes them)")
    args = parser.parse_args(argv)
    root = Path(args.packed).expanduser().resolve()
    try:
        parts = bench_parts(args.bench_config, root, args.variants, args.bench_warmup, args.bench_steps,
                            args.overrides)
        bench_count = len(parts)
        if args.compressor_steps > 0:
            parts |= compressor_parts(args.compressor_config, root, args.compressor_steps, args.compressor_eval)
        files = subset_files(root, parts)
    except (FileNotFoundError, ValueError, PackedError) as error:
        raise SystemExit(f"data_subset: {error}") from error
    Path(args.out).write_text("".join(f"{relative}\n" for relative, _ in files))
    total = sum(size for _, size in files)
    manifests = sum(1 for relative, _ in files if relative.endswith("manifest.json"))
    print(json.dumps({"event": "subset", "manifests": manifests, "parts": len(parts), "bench_parts": bench_count,
                      "files": len(files), "bytes": total, "list": str(args.out)}), flush=True)
    print(f"[data_subset] {manifests} manifests + {len(parts)} parts ({bench_count} for the bench) = "
          f"{total / 1e6:,.1f} MB in {len(files)} files -> {args.out}", file=sys.stderr, flush=True)
    if args.copy_to:
        copy_subset(root, files, Path(args.copy_to))
        print(f"[data_subset] copied into {args.copy_to}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
