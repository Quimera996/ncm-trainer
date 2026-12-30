"""The path-header encoder gives upstream's ids: compared with a copy of upstream's BPETokenizer.encode loop
(HazyResearch/ncm tokenization/bpe_tokenizer.py) on a synthetic tokenizer."""

from __future__ import annotations

import random

import pytest
import regex as re

from m3fixtures import tiny_tokenizer
from ncm_train.m3data.bpe import BpeError, PathEncoder


def upstream_encode(vocab, merges, text):
    """Upstream's merge loop, without the special-token split (paths hold no special text)."""
    reverse = {v: k for k, v in vocab.items()}
    ranks = {m: i for i, m in enumerate(merges)}
    pattern = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    out = []
    for word in re.findall(pattern, text):
        new_word = tuple(bytes([b]) for b in word.encode("utf-8"))
        while True:
            best_idx, best = len(ranks), None
            for pair in [tuple([new_word[i], new_word[i + 1]]) for i in range(len(new_word) - 1)]:
                if pair in ranks and ranks[pair] < best_idx:
                    best, best_idx = pair, ranks[pair]
            if best is None:
                break
            tmp, i = [], 0
            while i < len(new_word):
                if i < len(new_word) - 1 and new_word[i:i + 2] == best:
                    tmp.append(best[0] + best[1])
                    i += 2
                else:
                    tmp.append(new_word[i])
                    i += 1
            new_word = tuple(tmp)
        out += [reverse[w] for w in new_word]
    return out


def test_same_ids_as_upstream(tmp_path):
    directory, size = tiny_tokenizer(tmp_path)
    encoder = PathEncoder.from_dir(directory, size)
    rng = random.Random(0)
    alphabet = "apmodelsrbcfignt_/. -lé1\n"
    texts = ["app/models/user.rb\n", "config/routes.rb\n", "spec/models/a_spec.rb\n", "lib/ünï/ço de.rb\n"]
    texts += ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 40))) for _ in range(300)]
    for text in texts:
        ids = encoder.encode(text)
        assert ids == upstream_encode(encoder.vocab, list(encoder.ranks), text)
        assert encoder.decode(ids) == text.encode()


def test_merges_are_used(tmp_path):
    directory, size = tiny_tokenizer(tmp_path)
    encoder = PathEncoder.from_dir(directory, size)
    assert len(encoder.encode("app/models")) < len("app/models")


def test_special_text_is_refused(tmp_path):
    directory, size = tiny_tokenizer(tmp_path)
    with pytest.raises(BpeError):
        PathEncoder.from_dir(directory, size).encode("a<|endoftext|>b")


def test_wrong_vocab_size(tmp_path):
    directory, size = tiny_tokenizer(tmp_path)
    (directory / f"bpe_vocab_{size + 1}.pickle").write_bytes((directory / f"bpe_vocab_{size}.pickle").read_bytes())
    (directory / f"bpe_merges_{size + 1}.pickle").write_bytes((directory / f"bpe_merges_{size}.pickle").read_bytes())
    with pytest.raises(BpeError):
        PathEncoder.from_dir(directory, size + 1)
