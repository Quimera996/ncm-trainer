"""Compressor windows from the M3 packed output (`ncm_train.m3data.packed`): `length`-token windows at any offset
inside the packed sequences (path headers and the EOS between files included), never across a sequence's end.

Window index i is (sequence i // W, offset i % W) with W = seq_len - length + 1 starts per sequence, over the
sequences of the given pass folders in order. The same interface as `data.TokenWindows` for the tokenizer stage:
`sample_indices` / `get` / `sample` for training, `in_order` for evaluation.

Sampling stays stateless (the windows of (seed, step, micro-batch) are always the same, so a resumed run reads the
same data), but a draw never touches the whole data set: the parts are walked in the loader's seeded order
(`packed.parts_order`, a new permutation every epoch), and update `step` draws only from the `buffer_parts` parts
starting at position `step // updates_per_part` of that walk. The buffer slides one part every `updates_per_part`
updates, so each part serves `buffer_parts x updates_per_part` updates. The decompressed parts live in one LRU cache
of `buffer_parts + 1` parts (32 MiB each at 2,048 x 8,192 tokens); the pass readers keep none of their own.

Only packed format 3 is read (one EOS before every repo / document start). `open_packed_windows` refuses train
lists that hold other than train passes, valid lists that hold train passes, and a pass listed in both.

Evaluation (`evaluation_indices`) takes the 128-aligned windows (the windows the generator targets) of sequences
spread evenly over the passes."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ncm_train.data import STREAM_DATA, derived_seed
from ncm_train.m3data.packed import PackedError, PackedPass, parts_order

FORMATS = (3,)
STREAM_PART_ORDER = 6  # the seed of each epoch's part order: derived_seed(seed, STREAM_PART_ORDER, epoch)
# format 3 manifests written before `format_version` was recorded say this in their layout description
_V3_LAYOUT = "every doc sees exactly one EOS first"


def packed_format(manifest: dict) -> int | None:
    """The packed format of a pass manifest: its `format_version`, else 3 when its layout text is format 3's."""
    if "format_version" in manifest:
        return int(manifest["format_version"])
    layout = (manifest.get("format") or {}).get("layout", "") if isinstance(manifest.get("format"), dict) else ""
    return 3 if _V3_LAYOUT in layout else None


@dataclass(frozen=True)
class PackedSpec:
    """What `ncm-train check` prints as the window mode."""

    length: int
    mode: str = "packed"
    short_stories: str = "none"
    pad_token_id: int | None = None


class PackedWindows:
    def __init__(self, pass_dirs: list[str | Path], length: int, buffer_parts: int = 8, updates_per_part: int = 25,
                 verify: bool = True) -> None:
        if not pass_dirs:
            raise ValueError("packed windows need at least one pass folder")
        if buffer_parts < 1 or updates_per_part < 1:
            raise ValueError("buffer_parts and updates_per_part must be at least 1")
        self.passes = [PackedPass(d, verify=verify) for d in pass_dirs]
        lengths = {p.length for p in self.passes}
        if len(lengths) != 1:
            raise PackedError(f"the pass folders have different sequence lengths {sorted(lengths)}")
        self.seq_len = lengths.pop()
        if self.seq_len < length:
            raise PackedError(f"sequences of {self.seq_len} tokens are shorter than one window of {length}")
        for p in self.passes:
            if p.manifest.get("dtype", "uint16") != "uint16":
                raise PackedError(f"{p.dir}: dtype {p.manifest.get('dtype')}, expected uint16")
            if packed_format(p.manifest) not in FORMATS:
                raise PackedError(f"{p.dir}: packed format {packed_format(p.manifest)}, this reader takes {FORMATS}: "
                                  f"pack it again")
        self.length = int(length)
        self.spec = PackedSpec(self.length)
        self.per_sequence = self.seq_len - self.length + 1
        self.buffer_parts = int(buffer_parts)
        self.updates_per_part = int(updates_per_part)
        # every part of every pass, in pass-list order: (pass index, part index, first global sequence, sequences)
        self.parts: list[tuple[int, int, int, int]] = []
        first = 0
        for pi, p in enumerate(self.passes):
            for part in p.parts:
                self.parts.append((pi, int(part["index"]), first, int(part["sequences"])))
                first += int(part["sequences"])
        self.n_sequences = first
        if self.n_sequences == 0:
            raise PackedError("the pass folders hold no sequences")
        self.part_firsts = np.asarray([p[2] for p in self.parts], np.int64)
        self._by_key = {(self.passes[pi].manifest["stream"], int(self.passes[pi].manifest["pass"]), index): k
                        for k, (pi, index, _, _) in enumerate(self.parts)}
        self._orders: dict[tuple[int, int], np.ndarray] = {}
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return self.n_sequences * self.per_sequence

    # --- the walk over the parts ----------------------------------------------------------------
    def part_order(self, seed: int, epoch: int) -> np.ndarray:
        """Indices into `self.parts` in the loader's seeded order for this epoch (`packed.parts_order`)."""
        key = (int(seed), int(epoch))
        if key not in self._orders:
            order_seed = int(derived_seed(seed, STREAM_PART_ORDER, epoch).generate_state(1)[0])
            items = parts_order([p.manifest for p in self.passes], order_seed)
            self._orders[key] = np.asarray([self._by_key[item] for item in items], np.int64)
            if len(self._orders) > 4:
                self._orders.pop(next(iter(self._orders)))
        return self._orders[key]

    def buffer(self, seed: int, step: int) -> np.ndarray:
        """The parts update `step` draws from."""
        n = len(self.parts)
        if n <= self.buffer_parts:
            return np.arange(n, dtype=np.int64)
        start = int(step) // self.updates_per_part
        positions = start + np.arange(self.buffer_parts)
        return np.asarray([self.part_order(seed, pos // n)[pos % n] for pos in positions], np.int64)

    # --- the window-set interface -----------------------------------------------------------------
    def sample_indices(self, seed: int, step: int, micro: int, batch_size: int,
                       stream: int = STREAM_DATA) -> np.ndarray:
        parts = self.buffer(seed, step)
        sizes = np.asarray([self.parts[k][3] for k in parts], np.int64)
        rng = np.random.default_rng(derived_seed(seed, stream, step, micro))
        picks = rng.integers(0, int(sizes.sum()), size=batch_size)
        bounds = np.cumsum(sizes)
        slot = np.searchsorted(bounds, picks, side="right")
        local = picks - (bounds[slot] - sizes[slot])
        sequences = self.part_firsts[parts[slot]] + local
        offsets = rng.integers(0, self.per_sequence, size=batch_size)
        return sequences * self.per_sequence + offsets

    def sample(self, seed: int, step: int, micro: int, batch_size: int, stream: int = STREAM_DATA) -> np.ndarray:
        return self.get(self.sample_indices(seed, step, micro, batch_size, stream))

    def _part_tokens(self, k: int) -> np.ndarray:
        with self._lock:
            tokens = self._cache.get(k)
            if tokens is not None:
                self._cache.move_to_end(k)
                return tokens
        pi, index, _, _ = self.parts[k]
        tokens = self.passes[pi].load_part(index, cache=False)[0]
        with self._lock:
            self._cache[k] = tokens
            self._cache.move_to_end(k)
            while len(self._cache) > self.buffer_parts + 1:
                self._cache.popitem(last=False)
        return tokens

    def get(self, indices: np.ndarray) -> np.ndarray:
        """Windows `indices` as an int64 array [len(indices), length]."""
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size and (indices.min() < 0 or indices.max() >= len(self)):
            raise IndexError("window index out of range")
        sequences, offsets = np.divmod(indices, self.per_sequence)
        slots = np.searchsorted(self.part_firsts, sequences, side="right") - 1
        out = np.empty((len(indices), self.length), dtype=np.int64)
        span = np.arange(self.length, dtype=np.int64)
        for k in np.unique(slots):
            rows = np.flatnonzero(slots == k)
            tokens = self._part_tokens(int(k))
            local = sequences[rows] - self.part_firsts[k]
            out[rows] = tokens[local[:, None], offsets[rows][:, None] + span[None, :]]
        return out

    def evaluation_indices(self, max_windows: int = 0) -> np.ndarray:
        """The aligned windows (offsets 0, length, 2 x length, ...) of sequences spread evenly over the passes; all
        sequences when `max_windows` is 0 or asks for that many."""
        aligned = self.seq_len // self.length
        if max_windows <= 0 or max_windows >= self.n_sequences * aligned:
            chosen = np.arange(self.n_sequences, dtype=np.int64)
        else:
            count = -(-int(max_windows) // aligned)
            chosen = np.unique(np.linspace(0, self.n_sequences - 1, count).round().astype(np.int64))
        offsets = np.arange(aligned, dtype=np.int64) * self.length
        indices = (chosen[:, None] * self.per_sequence + offsets[None, :]).reshape(-1)
        return indices if max_windows <= 0 else indices[:max_windows]

    def in_order(self, batch_size: int, max_windows: int = 0):
        indices = self.evaluation_indices(max_windows)
        for start in range(0, len(indices), batch_size):
            yield self.get(indices[start : start + batch_size])


def pass_identity(directory: str | Path) -> tuple[str, str, int, str]:
    """(split, stream, pass, fingerprint) of a pass folder, from its manifest."""
    import json

    m = json.loads((Path(directory) / "manifest.json").read_text())
    return str(m.get("split")), str(m.get("stream")), int(m.get("pass", -1)), str(m.get("fingerprint"))


def check_packed_lists(train: list, valid: list) -> None:
    """Train lists hold train passes only, valid lists no train pass, and no pass is in both."""
    train_ids = [(str(d), pass_identity(d)) for d in train]
    valid_ids = [(str(d), pass_identity(d)) for d in valid]
    for d, ident in train_ids:
        if ident[0] != "train":
            raise PackedError(f"data.packed.train: {d} is a {ident[0]} pass, not a train pass")
    for d, ident in valid_ids:
        if ident[0] == "train":
            raise PackedError(f"data.packed.valid: {d} is a train pass")
    for name, ids in (("train", train_ids), ("valid", valid_ids)):
        folders = [Path(d).resolve() for d, _ in ids]
        if len({i for _, i in ids}) != len(ids) or len(set(folders)) != len(folders):
            raise PackedError(f"data.packed.{name} lists a pass twice")
    shared = {i for _, i in train_ids} & {i for _, i in valid_ids}
    resolved = {Path(d).resolve() for d, _ in train_ids} & {Path(d).resolve() for d, _ in valid_ids}
    if shared or resolved:
        raise PackedError(f"data.packed.train and data.packed.valid share passes: {sorted(shared) or sorted(resolved)}")


def open_packed_windows(packed_config, split: str, window_length: int) -> PackedWindows:
    """The `PackedWindows` of `split` ("train" or "valid") from a config's `data.packed` block (after
    `check_packed_lists` on both lists)."""
    check_packed_lists(list(packed_config.train), list(packed_config.valid))
    return PackedWindows(list(packed_config[split]), window_length, buffer_parts=int(packed_config.buffer_parts),
                         updates_per_part=int(packed_config.updates_per_part), verify=bool(packed_config.verify))
