"""Fixed-length token windows over a flat `.bin` token stream.

The stream is one array of token ids (stories back to back, each ending with the end-of-story token).
How windows are cut is a config choice, see `WINDOW_MODES`. Sampling is stateless: the batch for
(seed, step, micro-batch) is always the same, so a resumed run reads the same data as an uninterrupted one.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

# story_start   one window per story, starting at the story's first token (see SHORT_STORY_MODES)
# stream_random windows start at any position of the stream
# stream_chunks the stream cut into consecutive, non-overlapping windows
WINDOW_MODES = ("story_start", "stream_random", "stream_chunks")

# What `story_start` does with a story shorter than the window:
# skip      leave the story out
# pad       fill the rest of the window with the pad token
# continue  let the window run on into the next story
SHORT_STORY_MODES = ("skip", "pad", "continue")

# Separate random streams, so data order and code corruption never share numbers.
STREAM_DATA = 0
STREAM_CORRUPTION = 1
STREAM_TORCH = 2
STREAM_UNIGRAM = 3


def derived_seed(seed: int, stream: int, *counters: int) -> np.random.SeedSequence:
    return np.random.SeedSequence([int(seed), int(stream), *[int(c) for c in counters]])


def story_offsets_from_eos(tokens: np.ndarray, eos_token_id: int, chunk: int = 1 << 24) -> np.ndarray:
    """Story boundaries of a stream whose stories each end with `eos_token_id`.

    Returns the same layout as the dataset's offsets file: start of every story, then the stream length.
    """
    ends = [np.flatnonzero(tokens[i : i + chunk] == eos_token_id) + i for i in range(0, len(tokens), chunk)]
    ends = np.concatenate(ends) if ends else np.zeros(0, dtype=np.int64)
    offsets = np.concatenate([[0], ends + 1]).astype(np.int64)
    if offsets[-1] != len(tokens):
        offsets = np.append(offsets, len(tokens))
    return offsets


@dataclass(frozen=True)
class WindowSpec:
    length: int
    mode: str = "story_start"
    short_stories: str = "skip"
    pad_token_id: int | None = None

    def __post_init__(self):
        if self.mode not in WINDOW_MODES:
            raise ValueError(f"window.mode must be one of {WINDOW_MODES}, got {self.mode!r}")
        if self.short_stories not in SHORT_STORY_MODES:
            raise ValueError(f"window.short_stories must be one of {SHORT_STORY_MODES}")
        if self.mode == "story_start" and self.short_stories == "pad" and self.pad_token_id is None:
            raise ValueError("short_stories: pad needs data.pad_token_id")


class TokenWindows:
    """All windows of one split, addressable by index."""

    def __init__(self, tokens: np.ndarray, spec: WindowSpec, offsets: np.ndarray | None = None):
        self.tokens = tokens
        self.spec = spec
        total, length = len(tokens), spec.length
        if total < length:
            raise ValueError(f"Stream has {total} tokens, shorter than one window of {length}")
        self._story_lengths = None
        if spec.mode == "story_start":
            if offsets is None:
                raise ValueError("story_start windows need story offsets")
            offsets = np.asarray(offsets, dtype=np.int64)
            if offsets[0] != 0 or offsets[-1] != total or np.any(np.diff(offsets) <= 0):
                raise ValueError("Offsets must rise from 0 to the stream length")
            starts, lengths = offsets[:-1], np.diff(offsets)
            if spec.short_stories == "skip":
                starts = starts[lengths >= length]
            elif spec.short_stories == "continue":
                starts = starts[starts + length <= total]
            else:
                self._story_lengths = lengths
            self._starts = starts
            self._count = len(starts)
        elif spec.mode == "stream_random":
            self._starts = None
            self._count = total - length + 1
        else:
            self._starts = None
            self._count = total // length
        if self._count == 0:
            raise ValueError(f"No {length}-token windows in this stream with mode {spec.mode}")

    def __len__(self) -> int:
        return self._count

    def starts(self, indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.int64)
        if self.spec.mode == "story_start":
            return self._starts[indices]
        if self.spec.mode == "stream_random":
            return indices
        return indices * self.spec.length

    def get(self, indices: np.ndarray) -> np.ndarray:
        """Windows `indices` as an int64 array of shape [len(indices), length]."""
        indices = np.asarray(indices, dtype=np.int64)
        positions = self.starts(indices)[:, None] + np.arange(self.spec.length, dtype=np.int64)[None, :]
        if self._story_lengths is None:
            return np.asarray(self.tokens[positions], dtype=np.int64)
        inside = np.arange(self.spec.length)[None, :] < self._story_lengths[indices][:, None]
        windows = np.asarray(self.tokens[np.minimum(positions, len(self.tokens) - 1)], dtype=np.int64)
        return np.where(inside, windows, self.spec.pad_token_id)

    def sample_indices(self, seed: int, step: int, micro: int, batch_size: int,
                       stream: int = STREAM_DATA) -> np.ndarray:
        """Indices of the windows `sample` returns for the same arguments."""
        rng = np.random.default_rng(derived_seed(seed, stream, step, micro))
        return rng.integers(0, self._count, size=batch_size)

    def sample(self, seed: int, step: int, micro: int, batch_size: int, stream: int = STREAM_DATA) -> np.ndarray:
        """A training batch: `batch_size` windows drawn uniformly, with replacement."""
        return self.get(self.sample_indices(seed, step, micro, batch_size, stream))

    def identity(self) -> dict:
        """What decides which tokens window i holds, besides the token file: the window spec, the
        number of windows and a hash of every window's start (and, with padding, its story length)."""
        digest = hashlib.sha256()
        if self._starts is None:
            # stream modes: window i starts at i (stream_random) or i * length (stream_chunks), so the
            # mode, the length and the count say it all; the token file is compared on its own
            digest.update(f"{self.spec.mode}:{self.spec.length}:{self._count}".encode())
        else:
            chunk = 1 << 20  # hashed a slice at a time: the same digest as one update, without a copy of it all
            for start in range(0, self._count, chunk):
                digest.update(np.asarray(self._starts[start : start + chunk], dtype="<i8").tobytes())
            if self._story_lengths is not None:
                for start in range(0, len(self._story_lengths), chunk):
                    digest.update(np.asarray(self._story_lengths[start : start + chunk], dtype="<i8").tobytes())
        return {
            "length": int(self.spec.length),
            "mode": self.spec.mode,
            "short_stories": self.spec.short_stories,
            "pad_token_id": self.spec.pad_token_id if self._story_lengths is not None else None,  # only with padding
            "count": int(self._count),
            "starts_sha256": digest.hexdigest(),
        }

    def evaluation_indices(self, max_windows: int = 0) -> np.ndarray:
        """Indices of the fixed evaluation set: the first `max_windows` windows (0 = all) that do not
        overlap. In `stream_random` mode window i starts at token i, so the set steps by the window
        length there (the same windows `stream_chunks` has). With `short_stories: continue` a short
        story's window runs on into the next stories, so a window is taken only when it starts at or
        past the end of the window taken before it."""
        if self.spec.mode == "story_start" and self.spec.short_stories == "continue":
            taken, index = [], 0
            while index < self._count and (max_windows <= 0 or len(taken) < max_windows):
                taken.append(index)
                index = int(np.searchsorted(self._starts, self._starts[index] + self.spec.length, side="left"))
            return np.asarray(taken, dtype=np.int64)
        step = self.spec.length if self.spec.mode == "stream_random" else 1
        indices = np.arange(0, self._count, step, dtype=np.int64)
        return indices if max_windows <= 0 else indices[:max_windows]

    def in_order(self, batch_size: int, max_windows: int = 0):
        """The fixed evaluation set (see `evaluation_indices`), in order, in batches."""
        indices = self.evaluation_indices(max_windows)
        for start in range(0, len(indices), batch_size):
            yield self.get(indices[start : start + batch_size])


def open_tokens(path: str | Path, dtype: str) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Token file not found: {path}")
    return np.memmap(path, dtype=np.dtype(dtype), mode="r")


def first_occurrence(tokens: np.ndarray, token_id: int, chunk: int = 1 << 24) -> int | None:
    """Position of the first `token_id` in the stream, None when it never occurs. Scans the whole
    stream, a chunk at a time (about a second for the 542M tokens of TinyStories)."""
    for start in range(0, len(tokens), chunk):
        hits = np.flatnonzero(tokens[start : start + chunk] == token_id)
        if len(hits):
            return start + int(hits[0])
    return None


def open_windows(data_config, split: str, window_length: int) -> TokenWindows:
    """Build the window set of `split` ("train" or "valid") from the `data` block of a config.

    With padding on, pad positions are recognised by the pad token's id, so that id must not occur
    in the text: the whole stream is scanned for it, and a stream that holds it is refused.
    """
    tokens = open_tokens(data_config[f"{split}_bin"], data_config.get("dtype", "uint16"))
    window = data_config.get("window", {})
    pad = data_config.get("pad_token_id")
    spec = WindowSpec(
        length=int(window_length),
        mode=str(window.get("mode", "story_start")),
        short_stories=str(window.get("short_stories", "skip")),
        pad_token_id=None if pad is None else int(pad),
    )
    if spec.mode == "story_start" and spec.short_stories == "pad":
        position = first_occurrence(tokens, spec.pad_token_id)
        if position is not None:
            raise ValueError(
                f"data.pad_token_id {spec.pad_token_id} occurs in {data_config[f'{split}_bin']} (first at "
                f"position {position}). Pad positions are told from text by this id, so it must be an id "
                f"the text never uses."
            )
    offsets = None
    if spec.mode == "story_start":
        offsets_path = data_config.get(f"{split}_offsets")
        if offsets_path:
            offsets = np.load(offsets_path, allow_pickle=False)
        else:
            offsets = story_offsets_from_eos(tokens, int(data_config["eos_token_id"]))
    return TokenWindows(tokens, spec, offsets)


def to_device(windows: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(windows).to(device)


def map_batch(function: Callable[[torch.Tensor], torch.Tensor], batch):
    """`function` applied to every tensor of a batch: a tensor, None, or a tuple or list of those (the generator's
    micro-batch is its windows or codes and its corruption draws)."""
    if batch is None:
        return None
    if isinstance(batch, (tuple, list)):
        return type(batch)(map_batch(function, part) for part in batch)
    return function(batch)


def batch_to(batch, device: torch.device, non_blocking: bool = False):
    """Every tensor of a batch (see `map_batch`) on `device`."""
    return map_batch(lambda tensor: tensor.to(device, non_blocking=non_blocking), batch)


class BatchPrefetcher:
    """Prepares the next micro-batch in a background thread while the current one runs (`train.prefetch_batches`).

    `load(step, micro, batch_size)` gives a micro-batch in host memory (a tensor, or a tuple of tensors and None,
    see `map_batch`) and must depend on nothing but its arguments (as `TokenWindows.sample` does: it seeds its own
    generator from them and draws from no global one), so a batch prepared early is the batch prepared on time.
    Micro-batches come in training order: micro 0 .. accumulation - 1 of an update, then micro 0 of the next, up to
    the last update before `max_steps`. `take` returns the micro-batch of its arguments on the device: the one
    prepared ahead when its arguments are the expected ones, else one loaded now. Then it starts preparing the
    micro-batch after it. On CUDA the batch is prepared in pinned (page-locked) memory, so the copy to the device
    is queued without waiting for the device (a copy from ordinary memory waits for all queued work first) and
    the device copies while it computes; PyTorch's pinned-memory allocator keeps the buffer until the copy is
    done. Off CUDA the copy is the one `train_batch` always made."""

    def __init__(self, load: Callable[[int, int, int], object], device: torch.device, accumulation: int,
                 max_steps: int):
        self.load, self.device = load, device
        self.accumulation, self.max_steps = int(accumulation), int(max_steps)
        self.pinned = device.type == "cuda"
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ncm-prefetch")
        self.pending: tuple[tuple[int, int, int], Future] | None = None

    def _prepare(self, step: int, micro: int, batch_size: int):
        batch = self.load(step, micro, batch_size)
        return map_batch(torch.Tensor.pin_memory, batch) if self.pinned else batch

    def take(self, step: int, micro: int, batch_size: int):
        key = (int(step), int(micro), int(batch_size))
        pending, self.pending = self.pending, None
        if pending is not None and pending[0] == key:
            batch = pending[1].result()  # an error of the background load is raised here
        else:
            if pending is not None:
                pending[1].cancel()
            batch = self._prepare(*key)
        step, micro, batch_size = key
        following = (step, micro + 1, batch_size) if micro + 1 < self.accumulation else (step + 1, 0, batch_size)
        if following[0] < self.max_steps:
            self.pending = (following, self.executor.submit(self._prepare, *following))
        return batch_to(batch, self.device, non_blocking=self.pinned)

    def close(self) -> None:
        """Stop: a micro-batch prepared ahead is dropped (the background thread finishes it first)."""
        if self.pending is not None:
            self.pending[1].cancel()
            self.pending = None
        self.executor.shutdown(wait=True, cancel_futures=True)
