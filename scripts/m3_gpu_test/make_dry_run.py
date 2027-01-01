"""Everything `run_all.sh --dry-run` needs on a laptop CPU, in one folder: tiny synthetic packed data in the layout of
the real packed output (train: code 2 passes + english 1 pass, validation: code + english; written by m3data's packer
and writer), a tiny compressor config and its untrained export, two tiny model files (stand-ins for M3 and M3a) and a
tiny bench config whose variants carry the real variants' names with scaled lengths ("2k" = 4 windows, "8k" = 16
windows of 16 tokens). Then the data subset the test would upload is computed and copied (`data_subset.py`), and the
dry run reads only that subset: a part it did not plan for would fail the run.

    uv run python scripts/m3_gpu_test/make_dry_run.py --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data_subset  # noqa: E402
from make_untrained_compressor import write_untrained_compressor  # noqa: E402

from ncm_train.m3data.packed import LOADER_RULE, PACKED_FORMAT_VERSION, PackedWriter, write_json  # noqa: E402
from ncm_train.m3data.packer import Piece, SequencePacker  # noqa: E402

VOCAB, WINDOW, EOS, PAD = 64, 16, 0, 1
LEVELS, CODEBOOK = [1, 4, 8, 16], 32
SEQ_LEN = 16 * WINDOW            # the "8k" sequence: 16 windows
SHORT = 4 * WINDOW               # the "2k" piece: 4 windows


def _pieces(rng: np.random.Generator, count: int, first_doc: int) -> list[Piece]:
    out = []
    for doc in range(count):
        parts, cuts, position = [np.asarray([EOS], np.uint16)], [], 1
        for index in range(int(rng.integers(1, 4))):
            if index:
                parts.append(np.asarray([EOS], np.uint16))
                position += 1
                cuts.append(position)
            size = int(rng.integers(3, 60))
            parts.append(rng.integers(2, VOCAB, size=size).astype(np.uint16))
            position += size
        out.append(Piece(np.concatenate(parts), first_doc + doc, EOS, np.asarray(cuts, np.int64), True))
    return out


def write_pass_set(root: Path, split: str, stream: str, passes: int, sequences: int, part_sequences: int,
                   seed: int) -> None:
    rng = np.random.default_rng(seed)
    fingerprint = f"dry-run-{split}-{stream}-{seed}"
    for index in range(passes):
        directory = root / split / stream / f"pass-{index}"
        packer = SequencePacker(SEQ_LEN, cut_window=SEQ_LEN // 4, lookahead=4, eos=EOS)
        writer = PackedWriter(directory, SEQ_LEN, part_sequences, fingerprint)
        made, doc = 0, 0
        while made < sequences:
            for piece in _pieces(rng, 8, doc):
                for sequence in packer.add(piece):
                    if made < sequences:
                        writer.add(sequence)
                        made += 1
            doc += 8
        parts = writer.close()
        count = sum(p["sequences"] for p in parts)
        write_json(directory / "manifest.json", {
            "format_version": PACKED_FORMAT_VERSION, "fingerprint": fingerprint, "loader": LOADER_RULE,
            "pass": index, "passes": passes, "split": split, "stream": stream, "seq_len": SEQ_LEN, "dtype": "uint16",
            "sequences": count, "tokens": count * SEQ_LEN, "parts": parts})


VQVAE = {
    "n_layers": 2, "embed_dim": 32, "in_vocab_size": VOCAB, "context_length": WINDOW, "compression_factor": 1,
    "dropout": 0.1, "pre_quant_groupnorm": 8, "use_qk_norm": True, "pre_quant_dropout": 0.0,
    "vqvae_vocab_size": [CODEBOOK] * len(LEVELS), "checkpoint_path": "tokenizer.pt",
    "vector_quantizer_config": {
        "clss": "multiscale_residual_vector_quantizer", "decay": 0.95, "epsilon": 1.0e-5, "commitment_cost": 0.25,
        "learned_l1_sampling": True, "learned_l1_cascade": True, "learned_l1_cascade_base": 4,
        "learned_all_sampling": False,
        "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
        "aux": {"fine_drop": {"prob": 0.5, "min_keep": 1}},
        "levels": {"use_manual_levels": True, "manual_levels": LEVELS}},
}


def compressor_config(packed: Path) -> dict:
    return {
        "stage": "tokenizer", "task": "m3-dry-run", "seed": 42, "device": "cpu", "run_dir": "runs/unused",
        "data": {"train_bin": None, "valid_bin": None, "eos_token_id": EOS, "pad_token_id": PAD,
                 "packed": {"train": [], "valid": [], "buffer_parts": 2, "updates_per_part": 5, "verify": True}},
        "pre_tokenizer": {"name": "bpe", "tokenizer": "bpe", "vocab_file_path": "bpe_vocab.pickle",
                          "merges_file_path": "bpe_merges.pickle",
                          "special_tokens": {"eos_token": "<|endoftext|>", "pad_token": "<|pad|>"}},
        "vqvae": VQVAE,
        "train": {"max_steps": 20, "global_batch_size": 16, "batch_size": 8, "grad_clip": 1.0, "precision": "fp32",
                  "compile": False, "lr": {"peak": 3e-3, "floor": 3e-4, "warmup_steps": 2, "shape": "constant"},
                  "optimizer": {"betas": [0.9, 0.95], "weight_decay": 0.01}},
        "log": {"every_steps": 5}, "checkpoint": {"every_steps": 10, "every_minutes": 0, "keep": 1},
        "eval": {"every_steps": 10, "max_windows": 64, "batch_size": 16},
    }


def model_file(layers: int, width: int, heads: int) -> dict:
    return {"model": {"arch": "ncm-repo", "positions": "baseline", "n_layer": layers, "n_head": heads,
                      "n_embd": width, "bias": True, "dropout": 0.0, "attention_dropout": 0.0,
                      "vocab_size": [CODEBOOK] * (len(LEVELS) - 1), "rope_base": 100000, "use_qk_norm": True,
                      "tie_heads_to_codebook": True, "tie_heads_learn_scale": True, "flex_block_size": 16}}


def bench_config(tokenizer: Path, packed: Path) -> dict:
    """configs/m3/bench.yaml scaled down: the same variant names; dense attention stands in for flex (CPU has no
    FlexAttention backward), no compile; one flex variant shows a CUDA-only variant failing alone."""
    long = f"train.phases.0.seq_len={SEQ_LEN}"
    return {
        "stage": "generator", "task": "ncm-repo-bench", "seed": 42, "device": "cpu", "run_dir": "runs/unused",
        "model_file": "model_m3.yaml", "tokenizer": {"path": str(tokenizer)},
        "data": {"train": [str(packed / "train")], "valid": [str(packed / "validation")], "verify": False,
                 "buffer_parts": 4, "eos_token_id": EOS},
        "train": {"phases": [{"name": "bench", "seq_len": SHORT, "steps": 1000, "global_batch_size": 4,
                              "batch_size": 1, "checkpointing": "selective"}],
                  "precision": "fp32", "compile": False, "attention": "dense", "loss_chunk_windows": 2,
                  "lr": {"peak": 2.5e-4, "floor": 2.5e-5, "warmup_steps": 10, "shape": "wsd"},
                  "optimizer": {"weight_decay": 0.1}},
        "bench": {"warmup_steps": 1, "steps": 2, "variants": [
            {"name": "m3-2k-b1-off", "overrides": ["train.phases.0.checkpointing=off"]},
            {"name": "m3-2k-b1-selective", "overrides": []},
            {"name": "m3-2k-b1-full", "overrides": ["train.phases.0.checkpointing=full"]},
            {"name": "m3-2k-b2-selective", "overrides": ["train.phases.0.batch_size=2",
                                                         "train.phases.0.global_batch_size=8"]},
            {"name": "m3-8k-b1-full", "overrides": [long, "train.phases.0.checkpointing=full"]},
            {"name": "m3-2k-b1-split", "overrides": ["train.attention=split"]},
            {"name": "m3-8k-b1-split-full", "overrides": ["train.attention=split", long,
                                                          "train.phases.0.checkpointing=full"]},
            {"name": "m3-2k-b1-flex", "overrides": ["train.attention=flex"]},  # CUDA only: fails alone on CPU
            {"name": "m3a-2k-b2-off", "overrides": ["model_file=model_m3a.yaml", "train.phases.0.checkpointing=off",
                                                    "train.phases.0.batch_size=2",
                                                    "train.phases.0.global_batch_size=8"]},
            {"name": "m3a-8k-b1-full", "overrides": ["model_file=model_m3a.yaml", long,
                                                     "train.phases.0.checkpointing=full"]},
        ]},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, help="the dry-run folder (made; must not hold a previous one)")
    args = parser.parse_args(argv)
    out = Path(args.out).resolve()
    if (out / "full").exists():
        raise SystemExit(f"make_dry_run: {out} already holds a dry run; remove it or pick another folder")
    full = out / "full"  # the whole synthetic packing, as it sits where the data are made
    write_pass_set(full, "train", "code", passes=2, sequences=24, part_sequences=4, seed=1)
    write_pass_set(full, "train", "english", passes=1, sequences=12, part_sequences=4, seed=2)
    write_pass_set(full, "validation", "code", passes=1, sequences=8, part_sequences=4, seed=3)
    write_pass_set(full, "validation", "english", passes=1, sequences=4, part_sequences=4, seed=4)
    configs = out / "configs"
    configs.mkdir(parents=True)
    packed = out / "packed"  # the subset the host would get
    compressor = configs / "compressor.yaml"
    compressor.write_text(OmegaConf.to_yaml(OmegaConf.create(compressor_config(packed))))
    tokenizer = write_untrained_compressor(compressor, out / "compressor-untrained")
    (configs / "model_m3.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(model_file(2, 32, 2))))
    (configs / "model_m3a.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create(model_file(1, 32, 2))))
    bench = configs / "bench.yaml"
    bench.write_text(OmegaConf.to_yaml(OmegaConf.create(bench_config(tokenizer, packed))))
    listing = out / "subset.txt"
    data_subset.main(["--packed", str(full), "--out", str(listing), "--bench-config", str(bench),
                      "--compressor-config", str(compressor), "--compressor-steps", "20", "--compressor-eval",
                      "--copy-to", str(packed)])
    total = len(list(full.rglob("part-*.tokens.bin.zst")))
    kept = len(list(packed.rglob("part-*.tokens.bin.zst")))
    print(json.dumps({"event": "dry-run-ready", "dir": str(out), "parts_total": total, "parts_uploaded": kept,
                      "bench_config": str(bench), "compressor_config": str(compressor),
                      "tokenizer": str(tokenizer)}), flush=True)


if __name__ == "__main__":
    main()
