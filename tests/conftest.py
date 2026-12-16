"""Shared fixtures: a tiny synthetic dataset and tiny model configs that train in seconds on CPU."""

from __future__ import annotations

import copy
import os
import pickle
from pathlib import Path

import numpy as np
import pytest

from ncm_train.config import finalize_config
from ncm_train.upstream import REPO_ROOT, use_upstream

VOCAB = 64
WINDOW = 16
EOS, PAD = 0, 1
LEVELS = [1, 4, 8, 16]
CODEBOOK = 32


@pytest.fixture(scope="session", autouse=True)
def upstream_root() -> Path:
    """Every test runs against the pinned upstream checkout (vendor/ncm or $NCM_UPSTREAM)."""
    return use_upstream()


def make_stream(seed: int, stories: int) -> tuple[np.ndarray, np.ndarray]:
    """A token stream of `stories` stories, each ending with EOS, and its offsets."""
    rng = np.random.default_rng(seed)
    parts, offsets = [], [0]
    for _ in range(stories):
        length = int(rng.integers(4, 40))
        parts.append(np.append(rng.integers(2, VOCAB, size=length - 1), EOS))
        offsets.append(offsets[-1] + length)
    return np.concatenate(parts).astype(np.uint16), np.asarray(offsets, dtype=np.int64)


@pytest.fixture(scope="session")
def dataset(tmp_path_factory) -> dict:
    """Train/valid `.bin` files, the train offsets file and tiny BPE pickles of our own making."""
    root = tmp_path_factory.mktemp("data")
    train, train_offsets = make_stream(0, 400)
    valid, _ = make_stream(1, 80)
    train.tofile(root / "train.bin")
    valid.tofile(root / "valid.bin")
    np.save(root / "train_offsets.npy", train_offsets)
    vocab = {EOS: b"<|endoftext|>", PAD: b"<|pad|>", **{i: bytes([i + 30]) for i in range(2, VOCAB)}}
    with open(root / "bpe_vocab.pickle", "wb") as stream:
        pickle.dump(vocab, stream)
    with open(root / "bpe_merges.pickle", "wb") as stream:
        pickle.dump([], stream)
    return {
        "root": root,
        "train_tokens": train,
        "train_offsets": train_offsets,
        "data": {
            "train_bin": str(root / "train.bin"),
            "valid_bin": str(root / "valid.bin"),
            "dtype": "uint16",
            "train_offsets": str(root / "train_offsets.npy"),
            "valid_offsets": None,
            "eos_token_id": EOS,
            "pad_token_id": PAD,
            "window": {"mode": "story_start", "short_stories": "skip"},
        },
    }


_TRAIN = {
    "max_steps": 6,
    "global_batch_size": 16,
    "batch_size": 8,
    "grad_clip": 1.0,
    "precision": "fp32",
    "lr": {"peak": 3e-3, "floor": 3e-4, "warmup_steps": 2, "shape": "cosine"},
    "optimizer": {"betas": [0.9, 0.95], "weight_decay": 0.01},
}
_HOUSEKEEPING = {
    "log": {"every_steps": 1},
    "checkpoint": {"every_steps": 3, "every_minutes": 0, "keep": 0},
    "eval": {"every_steps": 0, "max_windows": 32, "batch_size": 16},
}


def tokenizer_config(dataset: dict, run_dir: Path, **train_overrides):
    config = {
        "stage": "tokenizer",
        "task": "tiny",
        "seed": 7,
        "device": "cpu",
        "run_dir": str(run_dir),
        "data": copy.deepcopy(dataset["data"]),
        "pre_tokenizer": {
            "name": "bpe",
            "tokenizer": "bpe",
            "vocab_file_path": "bpe_vocab.pickle",
            "merges_file_path": "bpe_merges.pickle",
            "special_tokens": {"eos_token": "<|endoftext|>", "pad_token": "<|pad|>"},
        },
        "export_files": {
            "bpe_vocab": str(dataset["root"] / "bpe_vocab.pickle"),
            "bpe_merges": str(dataset["root"] / "bpe_merges.pickle"),
        },
        "vqvae": {
            "n_layers": 2,
            "embed_dim": 32,
            "in_vocab_size": VOCAB,
            "context_length": WINDOW,
            "compression_factor": 1,
            "dropout": 0.1,
            "pre_quant_groupnorm": 8,
            "use_qk_norm": True,
            "pre_quant_dropout": 0.0,
            "vqvae_vocab_size": [CODEBOOK] * len(LEVELS),
            "checkpoint_path": "tokenizer.pt",
            "vector_quantizer_config": {
                "clss": "multiscale_residual_vector_quantizer",
                "decay": 0.95,
                "epsilon": 1.0e-5,
                "commitment_cost": 0.25,
                "learned_l1_sampling": True,
                "learned_l1_cascade": True,
                "learned_l1_cascade_base": 4,
                "learned_all_sampling": False,
                "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
                "aux": {"fine_drop": {"prob": 0.5, "min_keep": 1}},
                "levels": {"use_manual_levels": True, "manual_levels": LEVELS},
            },
        },
        "train": {**copy.deepcopy(_TRAIN), **train_overrides},
        **copy.deepcopy(_HOUSEKEEPING),
    }
    return finalize_config(config)


def generator_config(dataset: dict, run_dir: Path, tokenizer_path: Path, **train_overrides):
    config = {
        "stage": "generator",
        "task": "tiny",
        "seed": 7,
        "device": "cpu",
        "run_dir": str(run_dir),
        "data": copy.deepcopy(dataset["data"]),
        "tokenizer": {"path": str(tokenizer_path)},
        "model": {
            "n_layer": 2,
            "n_head": 2,
            "bias": True,
            "dropout": 0.1,
            "n_embd": 32,
            "context_length": WINDOW + 1,
            "prefix_len": 1,
            "raw_token_prefix": True,
            "prefix_pad_token_id": PAD,
            "vocab_size": [CODEBOOK] * (len(LEVELS) - 1),
            "predict_level0": False,
            "attn_pattern": "block_diagonal",
            "use_positional_encoding": True,
            "use_level_encoding": True,
            "use_rope": True,
            "rope_base": 100000,
            "use_qk_norm": True,
            "ctx_encoder": {"enabled": False},
            "use_flex_attention": False,
            "query_level0": False,
            "tie_heads_to_codebook": True,
            "tie_heads_learn_scale": True,
        },
        "train": {**copy.deepcopy(_TRAIN), "level0_unigram_windows": 64, **train_overrides},
        **copy.deepcopy(_HOUSEKEEPING),
    }
    return finalize_config(config)


@pytest.fixture(scope="session")
def trained_tokenizer(dataset, tmp_path_factory) -> dict:
    """A tiny tokenizer trained for a few updates and exported; shared by the generator tests."""
    from ncm_train.export import export_tokenizer
    from ncm_train.tokenizer_trainer import TokenizerTrainer

    root = tmp_path_factory.mktemp("tokenizer")
    config = tokenizer_config(dataset, root / "run")
    TokenizerTrainer(config).fit()
    export_dir = root / "export"
    path = export_tokenizer(root / "run", export_dir)
    return {"run_dir": root / "run", "export_dir": export_dir, "path": path, "config": config}


def official_checkpoint_dir() -> Path | None:
    """The official TinyStories checkpoint: $NCM_OFFICIAL_CHECKPOINT, artifacts/tinystories here or
    in the upstream checkout. None when it is nowhere to be found."""
    candidates = [
        os.environ.get("NCM_OFFICIAL_CHECKPOINT"),
        REPO_ROOT / "artifacts" / "tinystories",
        use_upstream() / "artifacts" / "tinystories",
    ]
    for candidate in candidates:
        if candidate and (Path(candidate) / "generator.pt").is_file():
            return Path(candidate)
    return None


@pytest.fixture(scope="session")
def official_dir() -> Path:
    found = official_checkpoint_dir()
    if found is None:
        pytest.skip("official TinyStories checkpoint not found (set NCM_OFFICIAL_CHECKPOINT)")
    return found


@pytest.fixture(scope="session")
def official_valid_data() -> dict:
    """The `data` block for the official tokenized validation stream; skips when it is not on disk."""
    valid = REPO_ROOT / "data" / "tinystories" / "valid_bpe_8192.bin"
    if not valid.is_file():
        pytest.skip(f"{valid} not found")
    return {"valid_bin": str(valid), "dtype": "uint16", "eos_token_id": 0, "pad_token_id": 1,
            "window": {"mode": "story_start", "short_stories": "skip"}}
