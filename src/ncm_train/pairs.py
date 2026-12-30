"""Prompt and target pairs from files (`data.pairs_dir`): fine-tuning a continuation model on chosen pairs.

A continuation run normally cuts its pairs out of a `.bin` token stream (`data.WindowPairs`). With `data.pairs_dir`
the pairs are given instead, one prompt and one target each, in two NumPy files beside a manifest:

    <pairs_dir>/pairs_train.npz, pairs_validation.npz   (numpy.savez, uncompressed)
        prompt_tokens   uint16, every prompt back to back      prompt_offsets  int64, n + 1 (0 .. len)
        target_tokens   uint16, every target back to back      target_offsets  int64, n + 1 (0 .. len)
        kind            uint8, n: 0 function, 1 repair, 2 plain continuation, 3 commit edit (`KINDS`)
        weight          float32, n: sampling weight (>= 0, not all 0)
        target_complete uint8, n (optional, default all 1): 1 when the text ends with the target (the end token
                        follows it), 0 when it goes on (a continuation target of a full window: no end token)
    <pairs_dir>/manifest.json   the SHA-256 of each npz (checked before anything is read) and counts

A prompt holds 1 .. window tokens (128), a target 0 .. window - 1 (127; exactly 128 when it goes on). Both are
fitted to one window as the continuation trainer fits its own pairs:

    prompt   its tokens, then `model.prefix_pad_token_id` up to the window: padded at the END, as a short prompt of
             `continuation.short_prompt_fraction` and as `ncm-train continue` pads one; the model masks those positions
             and reads its first level from the last real one (upstream `_level0_slice`), so the padding must follow
             the tokens
    target   its tokens, the end token (`data.eos_token_id`), then `data.pad_token_id` up to the window: what the
             compressor saw at a file's end in its own training (its windows of a file's last chunk, padded) and what a
             continuation successor holds at a file's end. The compressor has no padding mask: the pad id is an
             ordinary token to it, so a target must look like those windows to get codes it was trained to give.
             A target that goes on (`target_complete` 0) is a full window of 128 tokens, no end token, no pad: what
             the compressor saw inside a file

The end token and the pad ids must not occur inside a prompt or a target (refused).

`PromptPairs` behaves as `WindowPairs` to the trainer, the codes cache and the evaluation (`get` gives the fitted
targets, `prompts` the fitted prompts, `identity`, `evaluation_indices`, ...). Training draws pairs with replacement
in proportion to `weight`, statelessly: the batch of an update depends on (seed, update) only, so a resumed run
draws what the uninterrupted one drew. `update_indices` draws all `train.global_batch_size` pairs of an update at
once and the trainer takes each micro-batch out of them, so the pairs of an update stay the same when the
micro-batch (and with it the accumulation) changes, e.g. when a run moves from a 32 GB GPU to a 12 GB one.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ncm_train.data import STREAM_DATA, STREAM_PAIRS, WindowSpec, derived_seed

SPLIT_FILES = {"train": "pairs_train.npz", "valid": "pairs_validation.npz"}
MANIFEST_FILE = "manifest.json"
KINDS = ("function", "repair", "continuation", "commit_edit")  # kind 0, 1, 2, 3 (3: pairs v2, `pairs_v2`)
# How a target is fitted to its window (part of a codes cache's identity, so codes of another rule are refused):
# 2 = tokens, the end token when complete, pad; a target that goes on is a full window
FIT_RULE = 2
ARRAYS = {
    "prompt_tokens": np.uint16,
    "prompt_offsets": np.int64,
    "target_tokens": np.uint16,
    "target_offsets": np.int64,
    "kind": np.uint8,
    "weight": np.float32,
}


def pairs_file(pairs_dir: str | Path, split: str) -> Path:
    """The npz of `split` ("train" or "valid") in `pairs_dir`."""
    if split not in SPLIT_FILES:
        raise ValueError(f"split must be one of {', '.join(SPLIT_FILES)}, got {split!r}")
    return Path(pairs_dir) / SPLIT_FILES[split]


def _sha256(path: Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _is_digest(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value.lower())


def manifest_sha256(manifest, name: str) -> str | None:
    """The SHA-256 the manifest records for the file `name`: an entry keyed by the file name (the digest itself or
    an object with `sha256`), or an object naming the file (`file`, `name` or `path`) with a `sha256`, anywhere in
    the manifest. None when it records none."""
    if isinstance(manifest, dict):
        for key, value in manifest.items():
            if key == name:
                if _is_digest(value):
                    return value.lower()
                if isinstance(value, dict) and _is_digest(value.get("sha256")):
                    return value["sha256"].lower()
        named = [manifest.get(key) for key in ("file", "name", "path")]
        if any(isinstance(v, str) and Path(v).name == name for v in named) and _is_digest(manifest.get("sha256")):
            return manifest["sha256"].lower()
        children = manifest.values()
    elif isinstance(manifest, list):
        children = manifest
    else:
        return None
    for child in children:
        found = manifest_sha256(child, name)
        if found is not None:
            return found
    return None


def verify_pairs_file(pairs_dir: str | Path, split: str) -> tuple[Path, str]:
    """The npz of `split` and its SHA-256, after checking it against `manifest.json`: refused when the manifest is
    missing, records no SHA-256 for it, or records another one (a file changed or copied incompletely)."""
    path = pairs_file(pairs_dir, split)
    manifest_path = Path(pairs_dir) / MANIFEST_FILE
    if not path.is_file():
        raise FileNotFoundError(f"data.pairs_dir: no {path.name} in {pairs_dir}")
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"data.pairs_dir: no {MANIFEST_FILE} in {pairs_dir}; it records the SHA-256 of each "
            f"npz, checked before training"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{manifest_path} is not JSON ({error.msg})") from None
    expected = manifest_sha256(manifest, path.name)
    if expected is None:
        raise ValueError(
            f"{manifest_path} records no SHA-256 for {path.name} (an entry keyed by the file name, or "
            f"an object with file/name/path {path.name!r} and sha256)"
        )
    found = _sha256(path)
    if found != expected:
        raise ValueError(
            f"{path} does not match {MANIFEST_FILE}: SHA-256 {found[:12]}..., the manifest says "
            f"{expected[:12]}... (a changed or incomplete file)"
        )
    return path, found


@dataclass(frozen=True)
class PairsShortPrompts:
    """What the evaluation reads of `WindowPairs.short_prompts`: the id the prompts are padded with."""

    pad_token_id: int


class PromptPairs:
    """The pairs of one npz (see the module doc), fitted to windows of `window_length` tokens.

    `eos_token_id` ends every target, `pad_token_id` fills the target after it, `prompt_pad_token_id` (the model's
    `prefix_pad_token_id`) fills the prompt after its tokens. `vocab_size`: refuse token ids at or above it. `sha256`:
    the npz's digest, when the caller checked it already (else it is computed), part of `identity`. `update_batch`
    (`train.global_batch_size`): the pairs of one update, drawn at once by `update_indices`."""

    mode = "prompt_pairs"
    prompt_windows = 1
    min_successor_tokens = 1
    padded = True

    def __init__(
        self,
        path: str | Path,
        window_length: int,
        eos_token_id: int,
        pad_token_id: int,
        prompt_pad_token_id: int,
        vocab_size: int | None = None,
        sha256: str | None = None,
        update_batch: int | None = None,
    ):
        self.path = Path(path)
        length = int(window_length)
        with np.load(self.path, allow_pickle=False) as npz:
            missing = [name for name in ARRAYS if name not in npz.files]
            if missing:
                raise ValueError(f"{self.path} lacks {', '.join(missing)} (needs {', '.join(ARRAYS)})")
            arrays = {}
            if "target_complete" in npz.files:
                complete = npz["target_complete"]
                if complete.dtype != np.uint8 or complete.ndim != 1:
                    raise ValueError(
                        f"{self.path}: target_complete must be a 1-D uint8 array, got "
                        f"{complete.ndim}-D {complete.dtype.name}"
                    )
                arrays["target_complete"] = complete
            for name, dtype in ARRAYS.items():
                array = npz[name]
                if array.dtype != np.dtype(dtype) or array.ndim != 1:
                    raise ValueError(
                        f"{self.path}: {name} must be a 1-D {np.dtype(dtype).name} array, got "
                        f"{array.ndim}-D {array.dtype.name}"
                    )
                arrays[name] = array
        count = len(arrays["kind"])
        if count == 0:
            raise ValueError(f"{self.path} holds no pairs")
        for side in ("prompt", "target"):
            offsets, tokens = arrays[f"{side}_offsets"], arrays[f"{side}_tokens"]
            if (
                len(offsets) != count + 1
                or offsets[0] != 0
                or offsets[-1] != len(tokens)
                or np.any(np.diff(offsets) < 0)
            ):
                raise ValueError(
                    f"{self.path}: {side}_offsets must rise from 0 to len({side}_tokens) "
                    f"({len(tokens)}) in {count} + 1 entries"
                )
        if len(arrays["weight"]) != count:
            raise ValueError(f"{self.path}: weight has {len(arrays['weight'])} entries, kind {count}")
        complete = arrays.get("target_complete", np.ones(count, dtype=np.uint8))
        if len(complete) != count or np.any(complete > 1):
            raise ValueError(f"{self.path}: target_complete must hold {count} entries of 0 or 1")
        prompt_lengths = np.diff(arrays["prompt_offsets"])
        target_lengths = np.diff(arrays["target_offsets"])
        self._refuse(prompt_lengths > length, f"prompts longer than the window ({length} tokens)", prompt_lengths)
        self._refuse(prompt_lengths < 1, "empty prompts", prompt_lengths)
        # a complete target is followed by the end token in the window; one that goes on fills the window, as the
        # compressor's windows inside a file do (a padded window without an end token is one it never saw)
        ends = complete.astype(bool)
        self._refuse(
            ends & (target_lengths > length - 1),
            f"complete targets longer than {length - 1} tokens (the window holds the end token too)",
            target_lengths,
        )
        self._refuse(
            ~ends & (target_lengths != length),
            f"targets that go on (target_complete 0) of other than {length} tokens (a full window)",
            target_lengths,
        )
        kinds = arrays["kind"]
        self._refuse(kinds >= len(KINDS), f"kinds other than 0..{len(KINDS) - 1} ({', '.join(KINDS)})", kinds)
        weights = arrays["weight"].astype(np.float64)
        if not np.all(np.isfinite(weights)) or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError(f"{self.path}: weights must be finite, >= 0 and not all 0")
        reserved = {
            int(eos_token_id): "the end token (data.eos_token_id)",
            int(pad_token_id): "data.pad_token_id",
            int(prompt_pad_token_id): "model.prefix_pad_token_id",
        }
        for side in ("prompt", "target"):
            tokens = arrays[f"{side}_tokens"]
            for token_id, what in reserved.items():
                hits = np.flatnonzero(tokens == token_id)
                if len(hits):
                    pair = int(np.searchsorted(arrays[f"{side}_offsets"], hits[0], side="right") - 1)
                    raise ValueError(
                        f"{self.path}: {side} of pair {pair} holds {token_id}, {what}; it marks the "
                        f"window's end or padding, so no {side} may hold it"
                    )
            if vocab_size is not None and len(tokens) and int(tokens.max()) >= int(vocab_size):
                raise ValueError(
                    f"{self.path}: {side} token {int(tokens.max())} is outside the tokenizer's "
                    f"vocabulary of {int(vocab_size)}"
                )
        self.prompt_tokens, self.prompt_offsets = arrays["prompt_tokens"], arrays["prompt_offsets"]
        self.target_tokens, self.target_offsets = arrays["target_tokens"], arrays["target_offsets"]
        self._prompt_lengths, self._target_lengths = prompt_lengths.astype(np.int64), target_lengths.astype(np.int64)
        self._kinds = kinds.astype(np.int64)
        self._complete = complete.astype(bool)
        self.weights = weights
        cumulative = np.cumsum(weights)
        self._cdf = cumulative / cumulative[-1]
        self._cdf[int(np.flatnonzero(weights > 0)[-1]) :] = 1.0  # no rounding left over past the last drawable pair
        self._count = count
        self.eos_token_id, self.pad_token_id = int(eos_token_id), int(pad_token_id)
        self.prompt_pad_token_id = int(prompt_pad_token_id)
        self.short_prompts = PairsShortPrompts(self.prompt_pad_token_id)
        self.spec = WindowSpec(length=length, mode="story_start", short_stories="pad", pad_token_id=self.pad_token_id)
        self.sha256 = sha256 or _sha256(self.path)
        self.update_batch = None if update_batch is None else int(update_batch)

    def _refuse(self, bad: np.ndarray, what: str, values: np.ndarray) -> None:
        if bad.any():
            first = int(np.flatnonzero(bad)[0])
            raise ValueError(
                f"{self.path} holds {what}: {int(bad.sum())} pair(s), the first pair {first} ({int(values[first])})"
            )

    # --- as WindowPairs ------------------------------------------------------------------------------------------

    def __len__(self) -> int:
        return self._count

    @property
    def full_count(self) -> int:
        """Every pair: the evaluation measures them all as `WindowPairs` measures its full pairs."""
        return self._count

    @property
    def short_count(self) -> int:
        """None: the prompts' lengths are the data's own (all of them padded and masked)."""
        return 0

    def prompt_lengths(self, indices: np.ndarray) -> np.ndarray:
        return self._prompt_lengths[np.asarray(indices, dtype=np.int64)].copy()

    def target_lengths(self, indices: np.ndarray) -> np.ndarray:
        """The tokens of each target, the end token not counted."""
        return self._target_lengths[np.asarray(indices, dtype=np.int64)].copy()

    def complete(self, indices: np.ndarray) -> np.ndarray:
        """Whether each target ends its text (the end token follows it)."""
        return self._complete[np.asarray(indices, dtype=np.int64)].copy()

    def successor_lengths(self, indices: np.ndarray) -> np.ndarray:
        """The real tokens of each fitted target: its tokens and, when complete, the end token (the rest is
        padding)."""
        return self.target_lengths(indices) + self.complete(indices)

    def kinds(self, indices: np.ndarray) -> np.ndarray:
        return self._kinds[np.asarray(indices, dtype=np.int64)].copy()

    def stories(self, indices: np.ndarray) -> np.ndarray:
        """Every pair is its own story: the mismatched-prompt metric gives each target another pair's prompt."""
        return np.asarray(indices, dtype=np.int64).copy()

    def _fit(
        self,
        tokens: np.ndarray,
        offsets: np.ndarray,
        indices: np.ndarray,
        fill: int,
        end: int | None,
        ended: np.ndarray | None = None,
    ) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.int64)
        length = self.spec.length
        starts, counts = offsets[indices], offsets[indices + 1] - offsets[indices]
        positions = np.arange(length, dtype=np.int64)[None, :]
        where = np.minimum(starts[:, None] + positions, max(len(tokens) - 1, 0))
        values = np.asarray(tokens[where], dtype=np.int64) if len(tokens) else np.zeros(where.shape, np.int64)
        out = np.where(positions < counts[:, None], values, fill)
        if end is not None:
            rows = np.arange(len(indices)) if ended is None else np.flatnonzero(ended)
            out[rows, counts[rows]] = end
        return out

    def get(self, indices: np.ndarray) -> np.ndarray:
        """The fitted targets of pairs `indices`, int64 [len(indices), window]: tokens, the end token when the target
        is complete, pad."""
        return self._fit(
            self.target_tokens,
            self.target_offsets,
            indices,
            self.pad_token_id,
            self.eos_token_id,
            self.complete(indices),
        )

    def prompts(self, indices: np.ndarray) -> np.ndarray:
        """The fitted prompts of pairs `indices`, int64 [len(indices), window]: tokens, then the prompt pad id."""
        return self._fit(self.prompt_tokens, self.prompt_offsets, indices, self.prompt_pad_token_id, None)

    def sample_indices(
        self, seed: int, step: int, micro: int, batch_size: int, stream: int = STREAM_DATA
    ) -> np.ndarray:
        """`batch_size` pairs drawn with replacement in proportion to their weight, from (seed, stream, step, micro)
        alone. Training takes its pairs from `update_indices` instead; this serves the other draws (the first-level
        unigram)."""
        rng = np.random.default_rng(derived_seed(seed, stream, step, micro))
        return self._draw(rng, batch_size)

    def update_indices(self, seed: int, step: int, count: int | None = None) -> np.ndarray:
        """The `count` (default `update_batch`) pairs of update `step`, drawn with replacement in proportion to their
        weight from (seed, step) alone: micro-batch m of b pairs is rows m x b .. (m + 1) x b - 1, whatever b is."""
        count = self.update_batch if count is None else int(count)
        if count is None:
            raise ValueError("update_indices needs the pairs of an update (update_batch, train.global_batch_size)")
        return self._draw(np.random.default_rng(derived_seed(seed, STREAM_PAIRS, step)), count)

    def _draw(self, rng: np.random.Generator, count: int) -> np.ndarray:
        picked = np.searchsorted(self._cdf, rng.random(int(count)), side="right")
        return np.minimum(picked, self._count - 1).astype(np.int64)

    def sample(self, seed: int, step: int, micro: int, batch_size: int, stream: int = STREAM_DATA) -> np.ndarray:
        return self.get(self.sample_indices(seed, step, micro, batch_size, stream))

    def identity(self) -> dict:
        """What decides the fitted targets besides the npz: the npz's SHA-256, the fitting rule (`FIT_RULE`), the
        window and the ids that end and pad a target. A codes cache made from another npz, rule, window or id is
        refused (`codes_cache.differences`)."""
        digest = hashlib.sha256(
            f"{self.mode}:fit{FIT_RULE}:{self.sha256}:{self.spec.length}:eos{self.eos_token_id}:"
            f"pad{self.pad_token_id}".encode()
        )
        return {
            "length": int(self.spec.length),
            "mode": self.mode,
            "short_stories": self.spec.short_stories,
            "pad_token_id": self.pad_token_id,
            "count": int(self._count),
            "starts_sha256": digest.hexdigest(),
        }

    def evaluation_indices(self, max_windows: int = 0) -> np.ndarray:
        """The fixed evaluation set: `max_windows` pairs spread evenly over the file (0 = all), so a file sorted by
        kind is measured on every kind."""
        if max_windows <= 0 or max_windows >= self._count:
            return np.arange(self._count, dtype=np.int64)
        return np.unique(np.linspace(0, self._count - 1, int(max_windows)).round().astype(np.int64))

    def short_evaluation_indices(self, max_windows: int = 0) -> np.ndarray:
        del max_windows
        return np.zeros(0, dtype=np.int64)

    def in_order(self, batch_size: int, max_windows: int = 0):
        indices = self.evaluation_indices(max_windows)
        for start in range(0, len(indices), batch_size):
            yield self.get(indices[start : start + batch_size])

    def summary(self) -> str:
        """Pairs, kinds, prompt and target lengths in one line."""
        counts = np.bincount(self._kinds, minlength=len(KINDS))
        shares = np.bincount(self._kinds, weights=self.weights, minlength=len(KINDS)) / self.weights.sum()
        kinds = ", ".join(
            f"{name} {int(n):,} ({share:.0%} of draws)"
            for name, n, share in zip(KINDS, counts, shares, strict=True)
            if n
        )
        return (
            f"{self._count:,} pairs ({kinds}); prompt tokens median {int(np.median(self._prompt_lengths))}, "
            f"target tokens median {int(np.median(self._target_lengths))}, max {int(self._target_lengths.max())}; "
            f"{int((~self._complete).sum()):,} targets go on past the window (no end token)"
        )


def open_prompt_pairs(
    config, split: str, window_length: int, update_batch: int | None = None, vocab_size: int | None = None
) -> PromptPairs:
    """The `PromptPairs` of `split` of a config with `data.pairs_dir`, after checking the npz against the manifest."""
    from omegaconf import OmegaConf

    prompt_pad = OmegaConf.select(config, "model.prefix_pad_token_id")
    pad = OmegaConf.select(config, "data.pad_token_id")
    if prompt_pad is None or pad is None:
        raise ValueError(
            "data.pairs_dir needs model.prefix_pad_token_id (prompts are padded with it and masked) and "
            "data.pad_token_id (targets are padded with it)"
        )
    path, digest = verify_pairs_file(config.data.pairs_dir, split)
    return PromptPairs(
        path,
        window_length,
        int(config.data.eos_token_id),
        int(pad),
        int(prompt_pad),
        vocab_size=vocab_size,
        sha256=digest,
        update_batch=update_batch,
    )


def write_pairs(
    path: str | Path,
    prompts: list[list[int]],
    targets: list[list[int]],
    kinds: list[int] | None = None,
    weights: list[float] | None = None,
    complete: list[int] | None = None,
) -> Path:
    """Write pairs in the format above (for tests and small hand-made sets); returns the path. `complete`:
    `target_complete` (left out when None: every target complete)."""
    count = len(prompts)
    if len(targets) != count:
        raise ValueError(f"{count} prompts, {len(targets)} targets")

    def flat(rows):
        offsets = np.concatenate([[0], np.cumsum([len(row) for row in rows])]).astype(np.int64)
        tokens = np.asarray([token for row in rows for token in row], dtype=np.uint16)
        return tokens, offsets

    prompt_tokens, prompt_offsets = flat(prompts)
    target_tokens, target_offsets = flat(targets)
    path = Path(path)
    np.savez(
        path,
        prompt_tokens=prompt_tokens,
        prompt_offsets=prompt_offsets,
        target_tokens=target_tokens,
        target_offsets=target_offsets,
        kind=np.asarray(kinds if kinds is not None else [0] * count, dtype=np.uint8),
        weight=np.asarray(weights if weights is not None else [1.0] * count, dtype=np.float32),
        **({} if complete is None else {"target_complete": np.asarray(complete, dtype=np.uint8)}),
    )
    return path


def write_manifest(pairs_dir: str | Path) -> Path:
    """A manifest.json for the npz files of `pairs_dir` (for tests and hand-made sets)."""
    pairs_dir = Path(pairs_dir)
    files = {}
    for split, name in SPLIT_FILES.items():
        path = pairs_dir / name
        if path.is_file():
            with np.load(path, allow_pickle=False) as npz:
                files[name] = {"split": split, "count": int(len(npz["kind"])), "sha256": _sha256(path)}
    out = pairs_dir / MANIFEST_FILE
    out.write_text(json.dumps({"files": files}, indent=2) + "\n", encoding="utf-8")
    return out
