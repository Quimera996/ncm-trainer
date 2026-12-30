"""Pairs v2: the fine-tune data of the ncm-repo (M3) generator, packed into training sequences (design: the M3 design
notes, section 2 "Mask: one rule" and section 6, the fine-tune phase).

**Data.** One folder per source, each in the M2.1 pairs format (`ncm_train.pairs`: prompt_tokens / prompt_offsets,
target_tokens / target_offsets, kind, weight, optional target_complete; token ids are upstream's) plus an optional
`file_start` (uint8 per pair: 1 when the prompt starts a file), with `pairs_{train,validation,test}.npz` and a
`manifest.json` that records each npz's SHA-256 (checked before reading) and the tokenizer the pairs were built with
(its special ids, vocabulary and SHA-256 are checked against the run's when recorded; `tokenizer_sha256` in the config
makes the SHA-256 required):

    <root>/m21/          kinds 0 function, 1 repair, 2 continuation (with its own mix in `weight`)
    <root>/commitpack/   kind 3 commit_edit
    <root>/fnpairs/      kind 0 function

The npz files are memory-mapped (uncompressed `numpy.savez`): a folder costs about 100 bytes per pair in memory
(offsets, kinds, weights, sizes and the sampling permutations), not its tokens.

**Sampling: without replacement, by epochs.** Every folder is cut into streams, one per kind (pairs of weight 0 left
out). A stream's share of the draws is the folder's mix share (default m21 0.65, commitpack 0.30, fnpairs 0.05) times
the kind's share of the folder's weight, so each folder's own weights keep their effect between kinds. A stream is read
through a seeded permutation per epoch, keyed by (seed, folder, kind, epoch): every pair of a stream comes once per
epoch before any comes again. Within a kind, unequal weights only order the permutation (a weighted shuffle), they do
not repeat pairs. Update u takes from each stream the elements floor(u B s) .. floor((u + 1) B s) - 1 of its sequence
of permutations (s the stream's share, B `draw_budget` candidates per update), so what update u reads depends on
(seed, u) only. B is the expected number of pairs an update holds times (1 + `draw_margin`).

**A pair as ncm-repo examples** (what `repo_runtime.RepoGenerator` does with the same prompt, window by window):

    stream   the head (per kind, `heads`: `file` = one EOS, as `RepoRuntime.prompt_head("file")` without a path header;
             `none` = nothing; default `file` for function, repair and commit_edit, `none` for continuation, whose
             prompts mostly start mid-file; a pair with file_start 1 gets `file` whatever its kind), then the prompt
    target   its tokens, the end token when complete, padding up to whole windows: T >= 1 windows of `window` tokens
             (a target that goes on, target_complete 0, is a whole number of windows with no end token). Window k's
             tokens are what its codes encode (the compressor's view: what M2.1 fitted into one window)
    window k is written from the stream with target windows 0 .. k-1 appended, as generation appends them

The runtime's rule for long text, followed exactly, with C = `capacity` = min(seq_len, max_context - window) stream
tokens before a window (8,064 at 8k) and `slide` = min(slide_tokens, C) (1,024):
  - the stream starts as the last C tokens of head + prompt (`RepoGenerator.fit_ids`: a cut prompt loses its head);
  - after window k is written, its tokens are appended; when the stream is then longer than C, its oldest tokens are
    dropped, `slide` at a time (as many as needed), and positions restart at 0 (`RepoGenerator.append`).
Windows written from the same stream start share one **segment**: one document in a training sequence holding that
stream and the target windows appended to it (its raw tokens; the last window of a pair is never appended), with
window k's ctx_end = the raw index of the token before it. A pair with no slide is one segment; one whose windows
slide is several, each its own document starting at positions 0 (so a later segment repeats the tokens it kept).
At seq_len 2,048 the capacity is 2,048: a training sequence cannot hold more, so a longer prompt keeps its last 2,048
tokens (the runtime at 8k would keep 8,064). Long prompts are what the 8k phase is for (seq_len 8,192: C = 8,064).

**Pair packing.** Several segments share a sequence of `seq_len` raw positions and `windows` window slots, each one
document (its slot number in the sequence), so under the layout's mask pairs never see each other; unused raw
positions are padding (doc -1, the pad id), unused window slots are absent (ctx_end -1, pad tokens, out of the loss).
Positions restart at 0 for every document (`repo_layout.build_layout(..., restart_positions=True)`,
`PairBatch.layout`), so a packed window gets the logits the runtime gives it, wherever it sits
(tests/test_pairs_v2.py).

**Updates** (`PairsV2Source`). Update u is `sequences_per_update` sequences. Its candidates (above) are shuffled by
(seed, u) and placed in order, each pair (all its segments) into the first sequences with room for it; a candidate that
fits nowhere is skipped, and candidates left when every sequence is full are unused (both are counted by
`update_stats`; they come again in the next epoch). If the candidates run out first, the update is completed with
draws with replacement (by the shares, seeded by (seed, u); counted as `overflow`). So the pairs of an update depend on
(seed, u) only: a resumed run reads what the uninterrupted one read, whatever the micro-batch size or the number of
processes. Micro-batch m of b rows on process r of N is sequences (m N + r) b .. + b of the update, and
`sequences_per_update` must equal micro-batches x b x N (`check_update_plan`).

**Loss normalisation.** The number of pairs and windows per update varies, and so does the number of present windows
per micro-batch. The loss of an update is the mean over the present windows of the whole update: each micro-batch's
sum of window cross-entropies times `loss_scale(batch, world_size)` = world_size / `update_windows`. `update_windows`
counts the whole update, every process's rows (each process fills the whole update), so it needs no all-reduce; the
factor world_size undoes DDP's mean of the gradients over processes.

**Evaluation** (`evaluation_batches`): the pairs of every folder in file order (or `max_pairs` spread evenly over each
folder), packed in that order with no skips; each window carries its kind, folder, pair index and window number
(`PairBatch.kind`, `folder`, `pair`, `part`), for the cross-entropy by kind.
"""

from __future__ import annotations

import json
import math
import struct
import threading
import zipfile
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ncm_train.data import derived_seed
from ncm_train.pairs import ARRAYS, KINDS, MANIFEST_FILE, _sha256, manifest_sha256
from ncm_train.repo_layout import ABSENT, PAD_DOC, RepoLayout, build_layout

SPLITS = {"train": "pairs_train.npz", "validation": "pairs_validation.npz", "test": "pairs_test.npz"}
SPLIT_ALIASES = {"valid": "validation"}
DEFAULT_MIX = {"m21": 0.65, "commitpack": 0.30, "fnpairs": 0.05}
# What a pair's stream starts with: the runtime's file starts (`repo_runtime.FILE_STARTS`, checked by the tests).
HEADS = ("file", "none")
DEFAULT_HEADS = {"function": "file", "repair": "file", "continuation": "none", "commit_edit": "file"}
DEFAULT_MAX_CONTEXT = 8192
DEFAULT_SLIDE_TOKENS = 1024   # the runtime's (`repo_runtime.DEFAULT_SLIDE_TOKENS`, checked by the tests)
# The seed stream of the pairs' sampling: an id no other seed stream of the trainer uses (`ncm_train.data` uses 0-5,
# the repo trainer's corruption draws 16). Sub-streams: 0 an update's shuffle, 1 the permutations, 2 the overflow.
STREAM_PAIRS_V2 = 17
DRAW_CHUNK = 512      # overflow draws taken at a time (part of the draw rule: changing it changes the overflow pairs)
TOKEN_CHECK_CHUNK = 1 << 24
FILE_START = "file_start"

# The `data.pairs_v2` block of a fine-tune config (`complete_pairs_v2_block`).
PAIRS_V2_DEFAULTS = {
    "root": None,              # the folder holding one folder per source
    "mix": dict(DEFAULT_MIX),  # share of the draws per folder (names under root); 0 = not read
    "dirs": {},                # name -> folder, instead of <root>/<name>
    "seq_len": 2048,           # raw positions per sequence (8192 in the 8k phase)
    "windows": 27,             # window slots per sequence: ~27 at 2k, ~108 at 8k fill raw positions and slots alike
    "max_context": DEFAULT_MAX_CONTEXT,  # the runtime's stream plus window
    "slide_tokens": DEFAULT_SLIDE_TOKENS,  # the runtime's slide (stream tokens dropped at a time)
    "heads": dict(DEFAULT_HEADS),  # per kind: file (one EOS before the prompt) or none
    "draw_margin": 0.05,       # candidates per update beyond the expected pairs it holds
    "patience": 64,            # skipped overflow draws in a row that end an update's filling
    "verify": True,            # check each npz's SHA-256 against its folder's manifest
    "tokenizer_sha256": None,  # the tokenizer's SHA-256 the manifests must record (null: not required)
}


# --- reading ----------------------------------------------------------------------------------------------------------


def split_name(split: str) -> str:
    split = SPLIT_ALIASES.get(split, split)
    if split not in SPLITS:
        raise ValueError(f"split must be one of {', '.join(SPLITS)}, got {split!r}")
    return split


def _stored_member(path: Path, info: zipfile.ZipInfo) -> np.ndarray | None:
    """A memory map of an uncompressed .npy member of an npz, or None when it cannot be mapped (compressed, an object
    array or an unusual header version)."""
    if info.compress_type != zipfile.ZIP_STORED:
        return None
    with open(path, "rb") as stream:
        stream.seek(info.header_offset)
        local = stream.read(30)
        if local[:4] != b"PK\x03\x04":
            return None
        name_length, extra_length = struct.unpack("<HH", local[26:30])
        stream.seek(info.header_offset + 30 + name_length + extra_length)
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            return None
        offset = stream.tell()
    if dtype.hasobject:
        return None
    if math.prod(shape) == 0:
        return np.zeros(shape, dtype=dtype)
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape, order="F" if fortran else "C")


def read_npz(path: str | Path, names: Sequence[str]) -> dict[str, np.ndarray]:
    """The arrays `names` of an npz that holds them (missing ones are left out): memory maps of its uncompressed
    members, loaded arrays of the others."""
    path = Path(path)
    out = {}
    with zipfile.ZipFile(path) as archive:
        members = {info.filename: info for info in archive.infolist()}
    loaded = None
    for name in names:
        info = members.get(f"{name}.npy")
        if info is None:
            continue
        array = _stored_member(path, info)
        if array is None:
            if loaded is None:
                loaded = np.load(path, allow_pickle=False)
            array = loaded[name]
        out[name] = array
    if loaded is not None:
        loaded.close()
    return out


def read_manifest(directory: str | Path) -> dict:
    path = Path(directory) / MANIFEST_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{directory}: no {MANIFEST_FILE} (it records each npz's SHA-256, checked before "
                                f"training)")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not JSON ({error.msg})") from None


def verify_split(directory: str | Path, split: str, manifest: dict | None = None) -> tuple[Path, str]:
    """The npz of `split` in a pairs folder and its SHA-256, checked against the folder's manifest."""
    path = Path(directory) / SPLITS[split_name(split)]
    if not path.is_file():
        raise FileNotFoundError(f"{directory}: no {path.name}")
    manifest = read_manifest(directory) if manifest is None else manifest
    expected = manifest_sha256(manifest, path.name)
    if expected is None:
        raise ValueError(f"{Path(directory) / MANIFEST_FILE} records no SHA-256 for {path.name}")
    found = _sha256(path)
    if found != expected:
        raise ValueError(f"{path} does not match {MANIFEST_FILE}: SHA-256 {found[:12]}..., the manifest says "
                         f"{expected[:12]}... (a changed or incomplete file)")
    return path, found


def _check_tokenizer(manifest: dict, where: Path, eos: int, pad: int, vocab_size: int | None,
                     expected_sha256: str | None = None) -> str | None:
    """Refuse a manifest whose recorded special ids or vocabulary differ from the run's, or (with `expected_sha256`)
    that records another tokenizer SHA-256 or none; the tokenizer SHA-256 it records (or None)."""
    tokenizer = manifest.get("tokenizer") if isinstance(manifest, dict) else None
    if not isinstance(tokenizer, dict):
        tokenizer = {}
    recorded_sha256 = tokenizer.get("tokenizer_sha256")
    if expected_sha256 is not None and str(recorded_sha256 or "").lower() != str(expected_sha256).lower():
        found = f"tokenizer SHA-256 {str(recorded_sha256)[:12]}..." if recorded_sha256 else "no tokenizer SHA-256"
        raise ValueError(f"{where}: records {found}; the run expects {str(expected_sha256)[:12]}... "
                         f"(data.pairs_v2.tokenizer_sha256): pairs of another tokenizer")
    special = tokenizer.get("special_tokens") or {}
    for text, given in (("<|endoftext|>", eos), ("<|pad|>", pad)):
        if text in special and int(special[text]) != int(given):
            raise ValueError(f"{where}: the pairs were built with {text} = {special[text]}, the run uses {given}")
    recorded = tokenizer.get("vocab_size")
    if vocab_size is not None and recorded is not None and int(recorded) != int(vocab_size):
        raise ValueError(f"{where}: the pairs were built for a vocabulary of {recorded}, the run has {vocab_size}")
    return recorded_sha256


class PairsFolder:
    """The pairs of one split of one source folder (module docstring), memory-mapped and checked: the M2.1 arrays
    and dtypes, offsets, kinds in `KINDS`, weights, non-empty prompts, targets that go on being whole windows, no end
    or pad token inside a prompt or target, ids inside the vocabulary, `file_start` (optional) 0 or 1 per pair."""

    def __init__(self, directory: str | Path, split: str, window: int, eos: int, pad: int,
                 vocab_size: int | None = None, verify: bool = True, name: str | None = None,
                 tokenizer_sha256: str | None = None):
        self.directory = Path(directory)
        self.split = split_name(split)
        self.name = name or self.directory.name
        self.window, self.eos, self.pad = int(window), int(eos), int(pad)
        manifest = read_manifest(self.directory)
        self.tokenizer_sha256 = _check_tokenizer(manifest, self.directory / MANIFEST_FILE, eos, pad, vocab_size,
                                                 tokenizer_sha256)
        if verify:
            self.path, self.sha256 = verify_split(self.directory, self.split, manifest)
        else:
            self.path, self.sha256 = self.directory / SPLITS[self.split], None
            if not self.path.is_file():
                raise FileNotFoundError(f"{self.directory}: no {self.path.name}")
        arrays = read_npz(self.path, [*ARRAYS, "target_complete", FILE_START])
        missing = [name for name in ARRAYS if name not in arrays]
        if missing:
            raise ValueError(f"{self.path} lacks {', '.join(missing)}")
        for name, dtype in ARRAYS.items():
            if arrays[name].dtype != np.dtype(dtype) or arrays[name].ndim != 1:
                raise ValueError(f"{self.path}: {name} must be a 1-D {np.dtype(dtype).name} array, got "
                                 f"{arrays[name].ndim}-D {arrays[name].dtype.name}")
        count = len(arrays["kind"])
        if count == 0:
            raise ValueError(f"{self.path} holds no pairs")
        self.prompt_tokens, self.target_tokens = arrays["prompt_tokens"], arrays["target_tokens"]
        self.prompt_offsets = np.array(arrays["prompt_offsets"], dtype=np.int64)
        self.target_offsets = np.array(arrays["target_offsets"], dtype=np.int64)
        for side, offsets, tokens in (("prompt", self.prompt_offsets, self.prompt_tokens),
                                      ("target", self.target_offsets, self.target_tokens)):
            if (len(offsets) != count + 1 or offsets[0] != 0 or offsets[-1] != len(tokens)
                    or np.any(np.diff(offsets) < 0)):
                raise ValueError(f"{self.path}: {side}_offsets must rise from 0 to len({side}_tokens) "
                                 f"({len(tokens)}) in {count} + 1 entries")
        self.kind = np.array(arrays["kind"], dtype=np.uint8)
        weights = np.array(arrays["weight"], dtype=np.float64)
        if len(weights) != count:
            raise ValueError(f"{self.path}: weight has {len(weights)} entries, kind {count}")
        complete = arrays.get("target_complete")
        if complete is None:
            complete = np.ones(count, dtype=np.uint8)
        elif complete.dtype != np.uint8 or complete.ndim != 1 or len(complete) != count or np.any(complete > 1):
            raise ValueError(f"{self.path}: target_complete must be {count} uint8 entries of 0 or 1")
        self.complete = np.asarray(complete, dtype=bool)
        file_start = arrays.get(FILE_START)
        if file_start is not None and (file_start.dtype != np.uint8 or file_start.ndim != 1 or len(file_start) != count
                                       or np.any(file_start > 1)):
            raise ValueError(f"{self.path}: {FILE_START} must be {count} uint8 entries of 0 or 1")
        self.file_start = None if file_start is None else np.asarray(file_start, dtype=bool)
        self.prompt_lengths = np.diff(self.prompt_offsets)
        self.target_lengths = np.diff(self.target_offsets)
        self._refuse(self.kind >= len(KINDS), f"kinds other than 0..{len(KINDS) - 1} ({', '.join(KINDS)})", self.kind)
        self._refuse(self.prompt_lengths < 1, "empty prompts", self.prompt_lengths)
        goes_on = ~self.complete
        self._refuse(goes_on & ((self.target_lengths < self.window) | (self.target_lengths % self.window != 0)),
                     f"targets that go on (target_complete 0) of other than a whole number of {self.window}-token "
                     f"windows", self.target_lengths)
        if not np.all(np.isfinite(weights)) or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError(f"{self.path}: weights must be finite, >= 0 and not all 0")
        self.weights = weights
        # windows of each fitted target: tokens, the end token when complete, padding to whole windows
        self.target_windows = np.maximum(1, -(-(self.target_lengths + self.complete) // self.window)).astype(np.int64)
        self._check_tokens(vocab_size)

    def _refuse(self, bad: np.ndarray, what: str, values: np.ndarray) -> None:
        if bad.any():
            first = int(np.flatnonzero(bad)[0])
            raise ValueError(f"{self.path} holds {what}: {int(bad.sum())} pair(s), the first pair {first} "
                             f"({int(values[first])})")

    def _check_tokens(self, vocab_size: int | None) -> None:
        reserved = {self.eos: "the end token", self.pad: "the pad token"}
        for side, tokens, offsets in (("prompt", self.prompt_tokens, self.prompt_offsets),
                                      ("target", self.target_tokens, self.target_offsets)):
            for start in range(0, len(tokens), TOKEN_CHECK_CHUNK):
                part = np.asarray(tokens[start:start + TOKEN_CHECK_CHUNK])
                for token_id, what in reserved.items():
                    hits = np.flatnonzero(part == token_id)
                    if len(hits):
                        pair = int(np.searchsorted(offsets, start + hits[0], side="right") - 1)
                        raise ValueError(f"{self.path}: the {side} of pair {pair} holds {token_id}, {what}; it marks "
                                         f"a file start, a target's end or padding, so no {side} may hold it")
                if vocab_size is not None and len(part) and int(part.max()) >= int(vocab_size):
                    raise ValueError(f"{self.path}: {side} token {int(part.max())} is outside the vocabulary of "
                                     f"{int(vocab_size)}")

    def __len__(self) -> int:
        return len(self.kind)

    def prompt(self, index: int) -> np.ndarray:
        return np.asarray(self.prompt_tokens[self.prompt_offsets[index]:self.prompt_offsets[index + 1]],
                          dtype=np.int64)

    def target(self, index: int) -> np.ndarray:
        return np.asarray(self.target_tokens[self.target_offsets[index]:self.target_offsets[index + 1]],
                          dtype=np.int64)

    def fitted_target(self, index: int) -> np.ndarray:
        """The target as [T, window] tokens: its tokens, the end token when complete, the pad id."""
        tokens = self.target(index)
        if self.complete[index]:
            tokens = np.append(tokens, self.eos)
        windows = int(self.target_windows[index])
        out = np.full(windows * self.window, self.pad, dtype=np.int64)
        out[:len(tokens)] = tokens
        return out.reshape(windows, self.window)

    def evaluation_indices(self, max_pairs: int = 0) -> np.ndarray:
        """Every pair (0) or `max_pairs` spread evenly over the file, in file order."""
        if max_pairs <= 0 or max_pairs >= len(self):
            return np.arange(len(self), dtype=np.int64)
        return np.unique(np.linspace(0, len(self) - 1, int(max_pairs)).round().astype(np.int64))

    def summary(self) -> str:
        counts = np.bincount(self.kind, minlength=len(KINDS))
        kinds = ", ".join(f"{name} {int(n):,}" for name, n in zip(KINDS, counts, strict=True) if n)
        return (f"{self.name}/{self.split}: {len(self):,} pairs ({kinds}); prompt tokens median "
                f"{int(np.median(self.prompt_lengths))} max {int(self.prompt_lengths.max())}; target windows max "
                f"{int(self.target_windows.max())}")


# --- a pair as examples -----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PairShape:
    """How pairs become sequences: `window` tokens per window, `seq_len` raw positions and `windows` window slots per
    sequence, the end and pad ids, `heads` per kind ("file" or "none"), and the runtime's `max_context` (stream plus
    window) and `slide_tokens` (module docstring)."""

    window: int
    seq_len: int
    windows: int
    eos: int
    pad: int
    heads: tuple[str, ...] = tuple(DEFAULT_HEADS[name] for name in KINDS)
    max_context: int = DEFAULT_MAX_CONTEXT
    slide_tokens: int = DEFAULT_SLIDE_TOKENS

    def __post_init__(self):
        if self.window < 1 or self.seq_len < 2 or self.windows < 1 or self.slide_tokens < 1:
            raise ValueError(f"window, seq_len, windows and slide_tokens must be positive (seq_len >= 2), got "
                             f"{self.window}, {self.seq_len}, {self.windows}, {self.slide_tokens}")
        if self.max_context <= self.window:
            raise ValueError(f"max_context ({self.max_context}) must be larger than a window ({self.window})")
        if len(self.heads) != len(KINDS) or any(head not in HEADS for head in self.heads):
            raise ValueError(f"heads must give one of {HEADS} for each kind {KINDS}, got {self.heads}")

    @property
    def capacity(self) -> int:
        """The most stream tokens a window is written from: min(seq_len, max_context - window)."""
        return min(self.seq_len, self.max_context - self.window)

    @property
    def slide(self) -> int:
        """Stream tokens dropped at a time when appended windows outgrow the capacity."""
        return min(self.slide_tokens, self.capacity)

    def head(self, kind: int, file_start: bool = False) -> list[int]:
        """The head of a pair: one EOS when its kind's head is `file` or the pair starts a file, else nothing."""
        return [self.eos] if file_start or self.heads[int(kind)] == "file" else []


@dataclass(frozen=True)
class Segment:
    """Windows of a pair written from one stream start: the pair's text (head + prompt + its target windows but the
    last, as appended) from `start` to `end` is one document; `ends` the ctx_end of each window within it, `parts` the
    window numbers."""

    start: int
    end: int
    ends: tuple[int, ...]
    parts: tuple[int, ...]

    @property
    def raw(self) -> int:
        return self.end - self.start

    @property
    def windows(self) -> int:
        return len(self.parts)


def plan_segments(stream_length: int, target_windows: int, shape: PairShape) -> tuple[Segment, ...]:
    """The segments of a pair whose head + prompt has `stream_length` tokens and whose target has `target_windows`
    windows: the runtime's fit, append and slide (module docstring), in token indices of the pair's text."""
    capacity, slide, window = shape.capacity, shape.slide, shape.window
    start, end = max(0, stream_length - capacity), stream_length
    segments: list[list] = []
    for part in range(target_windows):
        if part:
            end += window
            if end - start > capacity:
                start += slide * math.ceil((end - start - capacity) / slide)
        if not segments or segments[-1][0] != start:
            segments.append([start, end, [], []])
        segment = segments[-1]
        segment[1] = end
        segment[2].append(end - 1 - start)
        segment[3].append(part)
    return tuple(Segment(start, end, tuple(ends), tuple(parts)) for start, end, ends, parts in segments)


def pair_text(folder: PairsFolder, index: int, shape: PairShape) -> tuple[np.ndarray, np.ndarray, int]:
    """Pair `index` as (text, target windows [T, window], stream length): the text is the head and prompt followed by
    the target windows but the last (what generation appends), the stream length that of the head and prompt."""
    windows = folder.fitted_target(index)
    file_start = bool(folder.file_start[index]) if folder.file_start is not None else False
    stream = np.concatenate([np.asarray(shape.head(folder.kind[index], file_start), dtype=np.int64),
                             folder.prompt(index)])
    return np.concatenate([stream, windows[:-1].reshape(-1)]), windows, len(stream)


class FolderPlan:
    """The segments of every pair of a folder under a shape (`plan_segments`): one segment per pair unless its windows
    slide (computed for those only). Refuses a folder with a segment of more windows than a sequence holds."""

    def __init__(self, folder: PairsFolder, shape: PairShape):
        self.folder, self.shape = folder, shape
        heads = np.asarray([len(shape.head(k)) for k in range(len(KINDS))], dtype=np.int64)[folder.kind]
        if folder.file_start is not None:
            heads = np.maximum(heads, folder.file_start.astype(np.int64))
        self.stream_lengths = heads + folder.prompt_lengths
        self.target_windows = folder.target_windows
        kept = np.minimum(self.stream_lengths, shape.capacity)
        appended = shape.window * (self.target_windows - 1)
        single = kept + appended <= shape.capacity
        self.multi = {int(i): plan_segments(int(self.stream_lengths[i]), int(self.target_windows[i]), shape)
                      for i in np.flatnonzero(~single)}
        self.raw = np.where(single, kept + appended, 0)          # raw positions of every segment together
        self.segment_count = np.ones(len(folder), dtype=np.int64)
        for index, segments in self.multi.items():
            self.raw[index] = sum(segment.raw for segment in segments)
            self.segment_count[index] = len(segments)
        self.cut = (self.stream_lengths > shape.capacity) | ~single   # prompt cut, or windows slide
        widest = np.where(single, self.target_windows, 0)
        for index, segments in self.multi.items():
            widest[index] = max(segment.windows for segment in segments)
        too_many = widest > shape.windows
        if too_many.any():
            first = int(np.flatnonzero(too_many)[0])
            raise ValueError(f"{folder.path}: {int(too_many.sum())} pair(s) with more windows written from one "
                             f"stream than the {shape.windows} a sequence holds, the first pair {first} "
                             f"({int(widest[first])} windows)")
        smallest = np.where(single, self.raw, np.iinfo(np.int64).max)
        for index, segments in self.multi.items():
            smallest[index] = min(segment.raw for segment in segments)
        self.min_raw = int(smallest.min())

    def segments(self, index: int) -> tuple[Segment, ...]:
        index = int(index)
        if index in self.multi:
            return self.multi[index]
        length, windows, window = int(self.stream_lengths[index]), int(self.target_windows[index]), self.shape.window
        start = max(0, length - self.shape.capacity)
        return (Segment(start, length + window * (windows - 1),
                        tuple(length - 1 - start + window * part for part in range(windows)), tuple(range(windows))),)

    def sizes(self, index: int) -> list[tuple[int, int]]:
        """(raw positions, windows) of each segment of pair `index`."""
        index = int(index)
        if index in self.multi:
            return [(segment.raw, segment.windows) for segment in self.multi[index]]
        return [(int(self.raw[index]), int(self.target_windows[index]))]


@dataclass
class PairBatch:
    """Packed pairs in host memory, shaped as the repo trainer's `RepoBatch` (`tensors()` gives its five fields), plus
    what each window is:

    raw      [batch, S] int64, the raw tokens of every segment, padding with the pad id
    raw_doc  [batch, S] int64, the segment's slot in its sequence (0, 1, ...), PAD_DOC for padding
    windows  [batch, W, window] int64, the fitted target windows (pad tokens for an absent slot)
    ctx_end  [batch, W] int64, ABSENT for an absent slot
    kind, folder, pair, part  [batch, W] int64: the window's kind, folder number, pair index in its folder, and window
             number within its target; -1 for an absent slot
    update_windows  the present windows of the whole update (the loss normaliser, `loss_scale`), None for evaluation
    cut      segments of pairs whose prompt was cut or whose windows slide"""

    raw: torch.Tensor
    raw_doc: torch.Tensor
    windows: torch.Tensor
    ctx_end: torch.Tensor
    replacements: torch.Tensor | None
    kind: torch.Tensor
    folder: torch.Tensor
    pair: torch.Tensor
    part: torch.Tensor
    update_windows: int | None = None
    cut: int = 0

    def tensors(self):
        """`RepoBatch.tensors()`: (raw, raw_doc, windows, ctx_end, replacements)."""
        return (self.raw, self.raw_doc, self.windows, self.ctx_end, self.replacements)

    @property
    def present(self) -> torch.Tensor:
        return self.ctx_end != ABSENT

    def layout(self, levels: Sequence[int], variant: str = "baseline") -> RepoLayout:
        """The batch's layout: positions restart at every segment (module docstring)."""
        return build_layout(self.raw_doc, self.ctx_end, levels, int(self.windows.shape[-1]), variant,
                            restart_positions=True)


def loss_scale(batch: PairBatch, world_size: int = 1) -> float:
    """What a micro-batch's sum of window cross-entropies is multiplied by so that the update's loss is the mean over
    the present windows of the whole update: world_size / update_windows (module docstring: update_windows already
    counts every process's rows; world_size undoes DDP's mean of the gradients over processes)."""
    if not batch.update_windows:
        raise ValueError("loss_scale needs a training batch (update_windows: the present windows of its update)")
    return float(world_size) / float(batch.update_windows)


def pack_sequences(plans: Sequence[FolderPlan], sequences: Sequence[Sequence[tuple[int, int, int]]],
                   update_windows: int | None = None) -> PairBatch:
    """A `PairBatch` of `sequences`, each a list of (folder number, pair index, segment number) that fits the plans'
    shape."""
    shape = plans[0].shape
    batch = len(sequences)
    raw = np.full((batch, shape.seq_len), shape.pad, dtype=np.int64)
    raw_doc = np.full((batch, shape.seq_len), PAD_DOC, dtype=np.int64)
    windows = np.full((batch, shape.windows, shape.window), shape.pad, dtype=np.int64)
    info = np.full((4, batch, shape.windows), -1, dtype=np.int64)   # kind, folder, pair, part
    ctx_end = np.full((batch, shape.windows), ABSENT, dtype=np.int64)
    cut = 0
    for row, members in enumerate(sequences):
        offset = slot = 0
        for doc, (folder_number, index, number) in enumerate(members):
            plan = plans[folder_number]
            segment = plan.segments(index)[number]
            text, target, _ = pair_text(plan.folder, int(index), shape)
            cut += int(plan.cut[index])
            end = offset + segment.raw
            if end > shape.seq_len or slot + segment.windows > shape.windows:
                raise ValueError(f"sequence {row} does not hold its segments: {end} raw positions of "
                                 f"{shape.seq_len}, {slot + segment.windows} windows of {shape.windows}")
            raw[row, offset:end] = text[segment.start:segment.end]
            raw_doc[row, offset:end] = doc
            for local_end, part in zip(segment.ends, segment.parts, strict=True):
                ctx_end[row, slot] = offset + local_end
                windows[row, slot] = target[part]
                info[:, row, slot] = (int(plan.folder.kind[index]), folder_number, int(index), part)
                slot += 1
            offset = end
    tensor = torch.from_numpy
    return PairBatch(tensor(raw), tensor(raw_doc), tensor(windows), tensor(ctx_end), None, tensor(info[0]),
                     tensor(info[1]), tensor(info[2]), tensor(info[3]), update_windows, cut)


# --- the source -------------------------------------------------------------------------------------------------------


@dataclass
class _Stream:
    """The pairs of one kind of one folder that can be drawn, and its share of the draws."""

    folder: int
    kind: int
    indices: np.ndarray
    weights: np.ndarray | None   # None: all equal
    share: float
    cdf: np.ndarray | None = field(default=None, repr=False)


class PairsV2Source:
    """Packed pairs of one split of several folders (module docstring). `mix`: share of the draws per folder (same
    order). `sequences_per_update`: the sequences of one update (training only; evaluation does not need it)."""

    def __init__(self, folders: Sequence[PairsFolder], mix: Sequence[float], shape: PairShape, seed: int = 0,
                 sequences_per_update: int | None = None, patience: int = 64, draw_margin: float = 0.05):
        if not folders or len(mix) != len(folders):
            raise ValueError(f"give one mix share per folder: {len(folders)} folders, {len(mix)} shares")
        mix = np.asarray(mix, dtype=np.float64)
        if not np.all(np.isfinite(mix)) or np.any(mix < 0) or mix.sum() <= 0:
            raise ValueError(f"mix shares must be finite, >= 0 and not all 0, got {mix.tolist()}")
        windows = {folder.window for folder in folders}
        if windows != {shape.window}:
            raise ValueError(f"the folders were read for windows of {sorted(windows)} tokens, the shape has "
                             f"{shape.window}")
        recorded = {folder.tokenizer_sha256 for folder in folders} - {None}
        if len(recorded) > 1:
            raise ValueError(f"the pair folders were built with different tokenizers ({len(recorded)} SHA-256s)")
        if int(patience) < 1 or not 0.0 <= float(draw_margin) <= 1.0:
            raise ValueError(f"patience must be at least 1 and draw_margin in [0, 1], got {patience}, {draw_margin}")
        self.folders, self.shape, self.seed = list(folders), shape, int(seed)
        self.mix = mix / mix.sum()
        self.patience, self.draw_margin = int(patience), float(draw_margin)
        self.plans = [FolderPlan(folder, shape) for folder in self.folders]
        self.streams: list[_Stream] = []
        for number, (folder, share) in enumerate(zip(self.folders, self.mix, strict=True)):
            if share <= 0:
                continue
            total = folder.weights.sum()
            for kind in np.unique(folder.kind).tolist():
                indices = np.flatnonzero((folder.kind == kind) & (folder.weights > 0))
                if not indices.size:
                    continue
                weights = folder.weights[indices]
                uniform = bool(np.all(weights == weights[0]))
                self.streams.append(_Stream(number, int(kind), indices, None if uniform else weights,
                                            float(share * weights.sum() / total)))
        shares = np.asarray([stream.share for stream in self.streams])
        self.share_cdf = np.cumsum(shares) / shares.sum()
        self.share_cdf[-1] = 1.0
        # expected windows and raw positions per drawn pair, and pairs per sequence: which of the two runs out first
        windows_per_pair = sum(s.share * float(self.plans[s.folder].target_windows[s.indices].mean())
                               for s in self.streams)
        raw_per_pair = sum(s.share * float(self.plans[s.folder].raw[s.indices].mean()) for s in self.streams)
        self.pairs_per_sequence = min(shape.windows / windows_per_pair, shape.seq_len / raw_per_pair)
        self.min_raw = min(plan.min_raw for plan in self.plans)
        self.sequences_per_update = None
        self.draw_budget = None
        if sequences_per_update is not None:
            self.sequences_per_update = int(sequences_per_update)
            if self.sequences_per_update < 1:
                raise ValueError(f"sequences_per_update must be positive, got {sequences_per_update}")
            self.draw_budget = math.ceil(self.sequences_per_update * self.pairs_per_sequence * (1 + self.draw_margin))
        self._updates: OrderedDict = OrderedDict()
        self._permutations: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    # --- sampling ----------------------------------------------------------------------------------------------------

    def _permutation(self, number: int, epoch: int) -> np.ndarray:
        """The order of stream `number`'s pairs in `epoch` (positions into its indices), from (seed, folder, kind,
        epoch): a plain shuffle, or a weighted one (exponential keys over the weights) when the weights differ."""
        key = (number, epoch)
        if key in self._permutations:
            self._permutations.move_to_end(key)
            return self._permutations[key]
        stream = self.streams[number]
        rng = np.random.default_rng(derived_seed(self.seed, STREAM_PAIRS_V2, 1, stream.folder, stream.kind, epoch))
        if stream.weights is None:
            order = rng.permutation(len(stream.indices))
        else:
            order = np.argsort(rng.exponential(size=len(stream.indices)) / stream.weights, kind="stable")
        self._permutations[key] = order
        while len(self._permutations) > 2 * len(self.streams) + 2:
            self._permutations.popitem(last=False)
        return order

    def _stream_range(self, step: int, number: int) -> tuple[int, int]:
        """Elements lo .. hi - 1 of stream `number`'s sequence of permutations: update `step`'s candidates from it."""
        budget, share = self.draw_budget, self.streams[number].share
        return math.floor(step * budget * share), math.floor((step + 1) * budget * share)

    def _candidates(self, step: int) -> list[tuple[int, int]]:
        folders, indices = [], []
        for number, stream in enumerate(self.streams):
            low, high = self._stream_range(step, number)
            count = len(stream.indices)
            element = low
            while element < high:
                epoch, position = divmod(element, count)
                take = min(high - element, count - position)
                indices.append(stream.indices[self._permutation(number, epoch)[position:position + take]])
                folders.append(np.full(take, stream.folder, dtype=np.int64))
                element += take
        if not indices:
            return []
        folders, indices = np.concatenate(folders), np.concatenate(indices)
        order = np.random.default_rng(derived_seed(self.seed, STREAM_PAIRS_V2, 0, step)).permutation(len(indices))
        return list(zip(folders[order].tolist(), indices[order].tolist(), strict=True))

    def _overflow_draws(self, rng: np.random.Generator):
        """Endless draws with replacement by the streams' shares and weights (an update whose candidates ran out)."""
        while True:
            numbers = np.minimum(np.searchsorted(self.share_cdf, rng.random(DRAW_CHUNK), side="right"),
                                 len(self.streams) - 1)
            within = rng.random(DRAW_CHUNK)
            for number, value in zip(numbers.tolist(), within.tolist(), strict=True):
                stream = self.streams[number]
                if stream.weights is None:
                    position = min(int(value * len(stream.indices)), len(stream.indices) - 1)
                else:
                    if stream.cdf is None:
                        stream.cdf = np.cumsum(stream.weights) / stream.weights.sum()
                    position = min(int(np.searchsorted(stream.cdf, value, side="right")), len(stream.indices) - 1)
                yield stream.folder, int(stream.indices[position])

    # --- updates -----------------------------------------------------------------------------------------------------

    def update(self, step: int) -> tuple[list[list[tuple[int, int, int]]], dict]:
        """The sequences of update `step` (each a list of (folder number, pair index, segment number)) and its counts
        (`update_stats`). From (seed, step) alone; filled under the source's lock, the last few updates kept."""
        if self.sequences_per_update is None:
            raise ValueError("training draws need sequences_per_update (the sequences of one update)")
        step = int(step)
        with self._lock:
            if step not in self._updates:
                self._updates[step] = self._fill(step)
                while len(self._updates) > 4:
                    self._updates.popitem(last=False)
            self._updates.move_to_end(step)
            return self._updates[step]

    def _fill(self, step: int):
        shape, count = self.shape, self.sequences_per_update
        raw_left = np.full(count, shape.seq_len, dtype=np.int64)
        windows_left = np.full(count, shape.windows, dtype=np.int64)
        open_rows = np.arange(count)
        sequences: list[list[tuple[int, int, int]]] = [[] for _ in range(count)]
        counts = {"pairs": 0, "skipped": 0, "unused": 0, "overflow": 0}

        def place(number: int, index: int) -> bool:
            nonlocal open_rows
            sizes = self.plans[number].sizes(index)
            rows = []
            for need_raw, need_windows in sizes:
                fits = np.flatnonzero((raw_left[open_rows] >= need_raw) & (windows_left[open_rows] >= need_windows))
                if not fits.size:
                    for row, (undo_raw, undo_windows) in zip(rows, sizes, strict=False):
                        raw_left[row] += undo_raw
                        windows_left[row] += undo_windows
                    return False
                row = int(open_rows[fits[0]])
                raw_left[row] -= need_raw
                windows_left[row] -= need_windows
                rows.append(row)
            for segment, row in enumerate(rows):
                sequences[row].append((number, index, segment))
            full = (windows_left[open_rows] < 1) | (raw_left[open_rows] < self.min_raw)
            if full.any():
                open_rows = open_rows[~full]
            counts["pairs"] += 1
            return True

        candidates = self._candidates(step)
        counts["candidates"] = len(candidates)
        for position, (number, index) in enumerate(candidates):
            if not open_rows.size:
                counts["unused"] = len(candidates) - position
                break
            if not place(number, index):
                counts["skipped"] += 1
        if open_rows.size:
            failures = 0
            for number, index in self._overflow_draws(np.random.default_rng(
                    derived_seed(self.seed, STREAM_PAIRS_V2, 2, step))):
                if place(number, index):
                    counts["overflow"] += 1
                    failures = 0
                else:
                    failures += 1
                if not open_rows.size or failures >= self.patience:
                    break
        windows = int(count * shape.windows - windows_left.sum())
        return sequences, {**counts, "sequences": count, "raw_used": int(count * shape.seq_len - raw_left.sum()),
                           "windows": windows}

    def check_update_plan(self, batch_size: int, micro_batches: int, world_size: int = 1) -> None:
        """Refuse a batch plan that does not read exactly the sequences of an update: sequences_per_update must equal
        micro_batches x batch_size x world_size (else `update_windows`, the normaliser, counts rows nobody reads or
        misses rows someone reads)."""
        planned = int(batch_size) * int(micro_batches) * int(world_size)
        if planned != self.sequences_per_update:
            raise ValueError(f"an update holds {self.sequences_per_update} sequences, the batch plan reads {planned} "
                             f"({micro_batches} micro-batches x {batch_size} rows x {world_size} processes)")

    def update_windows(self, step: int) -> int:
        """The present windows of update `step`: the loss normaliser of each of its micro-batches (`loss_scale`)."""
        return int(self.update(step)[1]["windows"])

    def update_stats(self, step: int) -> dict:
        """Counts of update `step`: pairs placed, candidates, candidates skipped (fit nowhere) and unused (every
        sequence full), overflow pairs (drawn with replacement), raw positions and windows used, pairs cut (prompt cut
        or windows slide), the fill of raw positions and window slots, and each kind's windows."""
        sequences, stats = self.update(step)
        shape = self.shape
        kinds = np.zeros(len(KINDS), dtype=np.int64)
        cut = 0
        for members in sequences:
            for number, index, segment in members:
                plan = self.plans[number]
                kinds[int(plan.folder.kind[index])] += plan.segments(index)[segment].windows
                cut += int(plan.cut[index] and segment == 0)
        return {**stats, "cut": cut,
                "raw_fill": stats["raw_used"] / (stats["sequences"] * shape.seq_len),
                "window_fill": stats["windows"] / (stats["sequences"] * shape.windows),
                "kind_windows": {name: int(n) for name, n in zip(KINDS, kinds, strict=True) if n}}

    def stream_passes(self, step: int) -> dict[str, float]:
        """Passes over each stream (folder/kind) read by the end of update `step` (its candidates)."""
        return {f"{self.folders[s.folder].name}/{KINDS[s.kind]}": self._stream_range(step, number)[1] / len(s.indices)
                for number, s in enumerate(self.streams)}

    def batch(self, step: int, micro: int, batch_size: int, rank: int = 0, world_size: int = 1) -> PairBatch:
        """Process `rank`'s rows of micro-batch `micro` of update `step`: sequences
        (micro x world_size + rank) x batch_size .. + batch_size of the update."""
        sequences, stats = self.update(step)
        start = (int(micro) * int(world_size) + int(rank)) * int(batch_size)
        if batch_size < 1 or start + batch_size > len(sequences):
            raise ValueError(f"micro-batch {micro} of {batch_size} rows (process {rank} of {world_size}) is past the "
                             f"{len(sequences)} sequences of an update")
        return pack_sequences(self.plans, sequences[start:start + batch_size], stats["windows"])

    # --- evaluation ---------------------------------------------------------------------------------------------------

    def evaluation_sequences(self, max_pairs: int = 0) -> list[list[tuple[int, int, int]]]:
        """Every folder's pairs in file order (`max_pairs` > 0: that many spread over each folder), their segments
        packed in that order into as many sequences as they need (a sequence is closed when the next segment does not
        fit)."""
        sequences: list[list[tuple[int, int, int]]] = []
        current: list[tuple[int, int, int]] = []
        raw_left, windows_left = self.shape.seq_len, self.shape.windows
        for number, plan in enumerate(self.plans):
            for index in plan.folder.evaluation_indices(max_pairs).tolist():
                for segment, (need_raw, need_windows) in enumerate(plan.sizes(index)):
                    if current and (need_raw > raw_left or need_windows > windows_left):
                        sequences.append(current)
                        current, raw_left, windows_left = [], self.shape.seq_len, self.shape.windows
                    current.append((number, index, segment))
                    raw_left -= need_raw
                    windows_left -= need_windows
        if current:
            sequences.append(current)
        return sequences

    def evaluation_batches(self, batch_size: int, max_pairs: int = 0) -> Iterator[PairBatch]:
        """`evaluation_sequences` as batches of `batch_size` sequences (the last may be smaller)."""
        sequences = self.evaluation_sequences(max_pairs)
        for start in range(0, len(sequences), int(batch_size)):
            yield pack_sequences(self.plans, sequences[start:start + int(batch_size)])

    def summary(self) -> str:
        shares = ", ".join(f"{folder.name} {share:.0%}" for folder, share in zip(self.folders, self.mix, strict=True))
        lines = [f"pairs v2: {shares} of draws; sequences of {self.shape.seq_len} raw positions and "
                 f"{self.shape.windows} windows (capacity {self.shape.capacity}, ~{self.pairs_per_sequence:.1f} pairs "
                 f"per sequence)"]
        lines += [f"  {plan.folder.summary()}; {int(plan.cut.sum()):,} cut or sliding" for plan in self.plans]
        return "\n".join(lines)


# --- config -----------------------------------------------------------------------------------------------------------


def complete_pairs_v2_block(block: Mapping | None) -> dict:
    """The `data.pairs_v2` block with its defaults (`PAIRS_V2_DEFAULTS`), checked: known keys, a root or a folder per
    drawn source, mix shares >= 0 and not all 0, a head of `HEADS` per kind."""
    from omegaconf import DictConfig, OmegaConf

    given = OmegaConf.to_container(block, resolve=True) if isinstance(block, DictConfig) else dict(block or {})
    unknown = sorted(set(given) - set(PAIRS_V2_DEFAULTS))
    if unknown:
        raise ValueError(f"data.pairs_v2 does not take {', '.join(unknown)}")
    complete = {**PAIRS_V2_DEFAULTS, **given}
    complete["mix"] = {str(name): float(share) for name, share in dict(complete["mix"]).items()}
    complete["dirs"] = {str(name): str(path) for name, path in dict(complete["dirs"] or {}).items()}
    heads = {**DEFAULT_HEADS, **dict(complete["heads"] or {})}
    unknown_kinds = sorted(set(heads) - set(KINDS))
    if unknown_kinds:
        raise ValueError(f"data.pairs_v2.heads: unknown kinds {', '.join(unknown_kinds)} (kinds: {', '.join(KINDS)})")
    if any(head not in HEADS for head in heads.values()):
        raise ValueError(f"data.pairs_v2.heads must be one of {HEADS} per kind, got {heads}")
    complete["heads"] = heads
    shares = list(complete["mix"].values())
    if not shares or any(not math.isfinite(s) or s < 0 for s in shares) or sum(shares) <= 0:
        raise ValueError(f"data.pairs_v2.mix must give shares >= 0, not all 0, got {complete['mix']}")
    for name, share in complete["mix"].items():
        if share > 0 and name not in complete["dirs"] and complete["root"] is None:
            raise ValueError(f"data.pairs_v2: no folder for {name} (give root, or dirs.{name})")
    for key in ("seq_len", "windows", "max_context", "slide_tokens", "patience"):
        complete[key] = int(complete[key])
    complete["draw_margin"] = float(complete["draw_margin"])
    complete["verify"] = bool(complete["verify"])
    if complete["tokenizer_sha256"] is not None:
        complete["tokenizer_sha256"] = str(complete["tokenizer_sha256"])
    return complete


def open_pairs_v2(block: Mapping | None, split: str, *, window: int, eos: int, pad: int, vocab_size: int | None = None,
                  seed: int = 0, sequences_per_update: int | None = None) -> PairsV2Source:
    """The `PairsV2Source` of `split` of a `data.pairs_v2` block: every folder with a mix share > 0, read and
    checked."""
    settings = complete_pairs_v2_block(block)
    names = [name for name, share in settings["mix"].items() if share > 0]
    folders = []
    for name in names:
        directory = settings["dirs"].get(name) or str(Path(settings["root"]) / name)
        folders.append(PairsFolder(Path(directory).expanduser(), split, window, eos, pad, vocab_size,
                                   verify=settings["verify"], name=name,
                                   tokenizer_sha256=settings["tokenizer_sha256"]))
    shape = PairShape(window=int(window), seq_len=settings["seq_len"], windows=settings["windows"], eos=int(eos),
                      pad=int(pad), heads=tuple(settings["heads"][name] for name in KINDS),
                      max_context=settings["max_context"], slide_tokens=settings["slide_tokens"])
    return PairsV2Source(folders, [settings["mix"][name] for name in names], shape, seed, sequences_per_update,
                         settings["patience"], settings["draw_margin"])
