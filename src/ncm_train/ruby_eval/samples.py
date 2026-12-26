"""Generated samples and reference windows, both as records with a `text`.

Samples: a JSONL file, one sample per line: `ncm-train generate --format jsonl` records (upstream's format: the
text is `output`, the token ids `raw_ids`) or plain `{"text": ...}`.

Reference: real 128-token windows of the validation split of a training config, cut exactly like that run's
windows (`ncm_train.data.open_windows`: with configs/ruby/generator.yaml every window is 128 real tokens) and
decoded like upstream decodes a sample (`utils/generation.py`: cut at the first `<|endoftext|>` when
`cut_at_eos`, which `ncm-train export` sets; EOS and pad ids dropped; bytes decoded as UTF-8 with replacement).

Texts for a llama.cpp judge (`llama-perplexity -f`): every text, a blank line between two. Repeats: distinct
word 4-grams over all texts, and texts with a word written twice ("adminadmin")."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

TEXT_KEYS = ("output", "text")  # ncm-train / upstream generate, plain
WINDOW = 128  # tokens per window (the compressor's context_length)
_DOUBLED = re.compile(r"\b([a-z]{3,})\1\b")


def read_samples(path: str | Path) -> list[dict]:
    """Records with `text` (and `raw_ids` / `seed` when the generator wrote them)."""
    records = []
    with open(path, encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if isinstance(item, str):
                item = {"text": item}
            key = next((k for k in TEXT_KEYS if isinstance(item.get(k), str)), None)
            if key is None:
                raise ValueError(f"{path}:{number}: no text (expected one of {TEXT_KEYS})")
            record = {"text": item[key]}
            for extra in ("raw_ids", "seed"):
                if extra in item:
                    record[extra] = item[extra]
            records.append(record)
    return records


def special_ids(data_config=None) -> tuple[int, int]:
    """(eos, pad) of a config's `data` block; (0, 1) without one, as in every shipped config."""
    if data_config is None:
        return 0, 1
    pad = data_config.get("pad_token_id")
    return int(data_config["eos_token_id"]), 1 if pad is None else int(pad)


def length_info(record: dict, eos: int = 0, pad: int = 1) -> dict:
    """Bytes of the text; with `raw_ids`, the tokens before the first EOS (pad dropped: what upstream
    decodes with cut_at_eos) and whether an EOS cut the window before its last position."""
    info: dict = {"bytes": len(record["text"].encode("utf-8", errors="replace"))}
    ids = record.get("raw_ids")
    if ids is not None:
        cut = ids.index(eos) if eos in ids else len(ids)
        info["tokens"] = sum(1 for i in ids[:cut] if i != pad)
        info["cut_by_eos"] = cut < len(ids) - 1
    return info


def write_records(path: str | Path, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def decode(ids: list[int], vocab: dict[int, bytes], eos: int = 0, pad: int = 1, cut_at_eos: bool = True) -> str:
    if cut_at_eos and eos in ids:
        ids = ids[: ids.index(eos)]
    data = b"".join(vocab[i] for i in ids if i not in (eos, pad))
    return data.decode("utf-8", errors="replace")


def reference_windows(data_config, vocab: dict[int, bytes], n: int, seed: int = 0, split: str = "valid",
                      cut_at_eos: bool = True, window: int = WINDOW) -> list[dict]:
    """`n` distinct windows of `split` drawn uniformly with a seeded generator, in drawn order. The windows are
    the ones a run with this `data` block trains or evaluates on (`open_windows`)."""
    from ncm_train.data import open_windows

    windows = open_windows(data_config, split, window)
    total = len(windows)
    if n > total:
        raise ValueError(f"asked for {n} reference windows, the {split} split has {total}")
    eos, pad = special_ids(data_config)
    picks = np.random.default_rng(seed).choice(total, size=n, replace=False)
    records = []
    for index in picks.tolist():
        ids = windows.get(np.array([index]))[0].tolist()
        records.append({"text": decode(ids, vocab, eos, pad, cut_at_eos), "raw_ids": ids, "window_index": index})
    return records


def judge_text(texts: list[str]) -> str:
    """One file for `llama-perplexity -f`: the texts, a blank line between two, a final line break."""
    return "\n\n".join(texts) + "\n"


def distinct_4grams(texts: list[str]) -> float:
    """Distinct word 4-grams / all word 4-grams, over all texts (words split at whitespace). 0 without any."""
    grams = [tuple(words[i : i + 4]) for words in (t.split() for t in texts) for i in range(len(words) - 3)]
    return len(set(grams)) / max(1, len(grams))


def doubled_words(texts: list[str]) -> int:
    """Texts holding a lowercase word of 3 or more letters written twice in a row with nothing between,
    like "adminadmin". Real code has some too ("barbar"): read it next to the reference."""
    return sum(bool(_DOUBLED.search(t)) for t in texts)
