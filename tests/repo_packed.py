"""Synthetic packed data for the ncm-repo trainer tests, made by m3data's own packer and writer: documents laid out as
the packer lays out a repo (EOS, then files separated by one EOS), packed by `SequencePacker` (format v3: a document
starting a sequence has its separator EOS folded into r_0, one starting mid-sequence keeps it as its first token, so
2k pieces at a true start carry r_0 in the previous doc) and written by `PackedWriter`, with the pass manifest fields
the reader and the loader use."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from conftest import EOS, VOCAB
from ncm_train.m3data.packed import LOADER_RULE, PACKED_FORMAT_VERSION, PackedWriter, write_json
from ncm_train.m3data.packer import Piece, SequencePacker


def synthetic_pieces(rng: np.random.Generator, count: int, mean_doc: int = 40,
                     doc_tokens: int | None = None) -> list[Piece]:
    """`count` documents: EOS, then 1-3 files of random tokens separated by one EOS; a sequence may start just after
    each inner EOS (the piece's cuts). With `doc_tokens`: one file, every document that many tokens with its EOS."""
    pieces = []
    for doc in range(count):
        parts, cuts, position = [np.asarray([EOS], np.uint16)], [], 1
        if doc_tokens is not None:
            parts.append(rng.integers(2, VOCAB, size=doc_tokens - 1).astype(np.uint16))
            pieces.append(Piece(np.concatenate(parts), doc, EOS, np.zeros(0, np.int64), True))
            continue
        for index in range(int(rng.integers(1, 4))):
            if index:
                parts.append(np.asarray([EOS], np.uint16))
                position += 1
                cuts.append(position)
            size = int(rng.integers(3, mean_doc))
            parts.append(rng.integers(2, VOCAB, size=size).astype(np.uint16))
            position += size
        pieces.append(Piece(np.concatenate(parts), doc, EOS, np.asarray(cuts, np.int64), True))
    return pieces


def synthetic_sequences(rng: np.random.Generator, count: int, length: int, mean_doc: int = 40,
                        doc_tokens: int | None = None):
    """`count` packed sequences of `length` tokens (documents numbered across the whole stream)."""
    packer = SequencePacker(length, cut_window=length // 4, lookahead=4, eos=EOS)
    out, next_doc = [], 0
    while len(out) < count:
        batch = synthetic_pieces(rng, 8, mean_doc, doc_tokens)
        for piece in batch:
            piece.doc += next_doc
            out.extend(packer.add(piece))
        next_doc += len(batch)
    return out[:count]


def write_packed(root: Path, split: str, stream: str = "code", passes: int = 1, sequences: int = 12, length: int = 64,
                 part_sequences: int = 2, seed: int = 0, doc_tokens: int | None = None) -> Path:
    """<root>/<split>/<stream>/pass-N, every pass with its manifest; returns <root>/<split>."""
    rng = np.random.default_rng(seed)
    fingerprint = f"synthetic-{split}-{stream}-{seed}"
    for index in range(passes):
        directory = Path(root) / split / stream / f"pass-{index}"
        writer = PackedWriter(directory, length, part_sequences, fingerprint)
        for sequence in synthetic_sequences(rng, sequences, length, doc_tokens=doc_tokens):
            writer.add(sequence)
        parts = writer.close()
        write_json(directory / "manifest.json", {
            "format": PACKED_FORMAT_VERSION, "fingerprint": fingerprint, "loader": LOADER_RULE, "pass": index,
            "passes": passes, "split": split, "stream": stream, "seq_len": length, "dtype": "uint16",
            "sequences": sum(p["sequences"] for p in parts), "tokens": sum(p["sequences"] for p in parts) * length,
            "parts": parts,
        })
    return Path(root) / split
