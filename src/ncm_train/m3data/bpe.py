"""The 32k BPE's encode for short texts (the packer's path headers), with upstream's algorithm.

The tokenizer files are upstream's two pickles (`bpe_vocab_<N>.pickle`: id -> bytes, `bpe_merges_<N>.pickle`: merge
pairs in rank order). Upstream's `BPETokenizer.encode` splits the text with GPT-2's regex and, inside each piece,
merges the pair of lowest rank until none applies. This is the same algorithm (pinned by a test against a copy of
upstream's code), with a cache per piece: path pieces (`app`, `/`, `models`, `.rb`) repeat a lot."""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np
import regex

UPSTREAM_PATTERN = regex.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
SPECIAL_TEXT = ("<|endoftext|>", "<|pad|>")


class BpeError(ValueError):
    pass


def tokenizer_files(vocab_size: int) -> list[str]:
    return [f"bpe_vocab_{vocab_size}.pickle", f"bpe_merges_{vocab_size}.pickle"]


class PathEncoder:
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], cache_limit: int = 1 << 20) -> None:
        self.vocab = vocab
        self.ids = {value: key for key, value in vocab.items()}
        self.ranks = {tuple(pair): i for i, pair in enumerate(merges)}
        self.cache: dict[str, tuple[int, ...]] = {}
        self.cache_limit = cache_limit

    @classmethod
    def from_dir(cls, directory: str | Path, vocab_size: int) -> PathEncoder:
        from ncm_train.m3data.source import LocalSource

        return cls.from_source(LocalSource(directory), "", vocab_size)[0]

    @classmethod
    def from_source(cls, source, relpath: str, vocab_size: int) -> tuple[PathEncoder, dict[str, str]]:
        """The encoder from the two pickles under `relpath` of a `Source` (local or SSH), and their SHA-256s."""
        files = {}
        for name in tokenizer_files(vocab_size):
            files[name] = source.read_bytes(f"{relpath.rstrip('/')}/{name}" if relpath else name)
        vocab = pickle.loads(files[tokenizer_files(vocab_size)[0]])
        merges = pickle.loads(files[tokenizer_files(vocab_size)[1]])
        if len(vocab) != vocab_size:
            raise BpeError(f"{relpath}: {len(vocab)} vocab entries, expected {vocab_size}")
        return cls(vocab, merges), {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}

    def _piece(self, piece: str) -> tuple[int, ...]:
        cached = self.cache.get(piece)
        if cached is not None:
            return cached
        word = tuple(bytes([b]) for b in piece.encode("utf-8"))
        ranks = self.ranks
        while len(word) > 1:
            best_rank, best = len(ranks), None
            for pair in zip(word, word[1:], strict=False):
                rank = ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank, best = rank, pair
            if best is None:
                break
            merged, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == best:
                    merged.append(word[i] + word[i + 1])
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = tuple(merged)
        out = tuple(self.ids[w] for w in word)
        if len(self.cache) < self.cache_limit:
            self.cache[piece] = out
        return out

    def encode(self, text: str) -> list[int]:
        if any(special in text for special in SPECIAL_TEXT):
            raise BpeError(f"{text!r} holds special-token text")
        ids: list[int] = []
        for piece in UPSTREAM_PATTERN.findall(text):
            ids.extend(self._piece(piece))
        return ids

    def encode_array(self, text: str) -> np.ndarray:
        return np.asarray(self.encode(text), dtype=np.uint16)

    def decode(self, ids) -> bytes:
        return b"".join(self.vocab[int(i)] for i in ids)
