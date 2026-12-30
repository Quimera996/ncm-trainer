"""Repo items and the greedy sequence packer (design section 4).

**A repo item** (`build_repo`): the repo's files from every language, re-ranked (`order.pack_rank`, then path, then
the merged train-ready order), laid out as

    EOS  [path header 1] file 1 EOS  [path header 2] file 2 EOS ...

so one EOS separates files and EOS EOS separates repos; the leading EOS (the separator) belongs to the repo. The path
header is the path plus "\\n" in the 32k BPE, dropped for `header_drop` of the files (seeded per pass and file). An
English document is `EOS text EOS` without a header. A sequence may start at a "cut": just after the EOS that
starts a file, so its r_0 (the real preceding token) is that EOS.

**Exactly one EOS before every repo / document**, wherever it lands. Mid-sequence the separator is its first token
(the EOS before it ends the previous doc, which the doc mask hides). At a sequence start the separator is not
emitted as a token: it becomes the sequence's r_0 (which belongs to the first doc), and the tokens begin with the
doc's first real token (path header or text).

**The repo cap**: an item longer than `cap_tokens` is cut into consecutive units of at most `length` tokens (each
ending at a cut when one lies in its last `cut_window` tokens); a seeded subset of units (per pass) is kept, at most
`cap_tokens` in all, in Rails order. Each run of consecutive kept units is its own piece with its own doc id, and its
r_0 is the real token before it in the repo.

**The packer** (`SequencePacker`) fills sequences of `length` tokens greedily, without padding. A piece that does not
fit is cut, and every sequence boundary splits at most one doc. The candidate cuts are the piece's file starts in the
sequence's last `cut_window` tokens (and its very start, when the sequence already holds tokens and the piece starts
at a file start). For each, whole pieces from the next `lookahead` ones (largest first, each taken while it fits;
moved forward out of order) fill the room after the cut; the cut leaving the smallest residual wins. The residual
room is taken by the piece's own next tokens, so the piece stays contiguous, the fillers end the sequence, and the
piece's remainder starts the next sequence at the file start (exactly, when the residual is 0) or a few tokens
after it. Without a candidate that has fillers, the piece is cut where the sequence ends. Each sequence records r_0
(the real token before its first token: EOS at a true start) and its doc segments (start, doc id); a sequence's
first segment may continue a doc, a later one starts a doc or a capped run. The output is a pure function of the
piece order: the packer steps only when `lookahead` pieces follow the current one (or at the end)."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import numpy as np

from ncm_train.m3data.order import bucket, pack_rank


@dataclass
class RepoFile:
    language: str
    lang_index: int  # the language's place in the run's language list (merge tie-break)
    stream_index: int  # the file's index in its language split (stream order)
    path: str
    source: str
    tokens: np.ndarray  # uint16, without the EOS


@dataclass
class Piece:
    tokens: np.ndarray  # uint16
    doc: int
    prev: int  # the real token before tokens[0]
    cuts: np.ndarray  # int64, sorted, in (0, len): where a sequence may start (just after a file's EOS)
    start: bool = False  # tokens[0] is the doc's separator EOS (offset 0 of its layout): its true start

    def __len__(self) -> int:
        return len(self.tokens)

    def split(self, k: int) -> tuple[Piece, Piece]:
        i = int(np.searchsorted(self.cuts, k, side="left"))
        j = int(np.searchsorted(self.cuts, k, side="right"))
        head = Piece(self.tokens[:k], self.doc, self.prev, self.cuts[:i], self.start)
        if k == 0:  # nothing moves: the piece stays as it is
            return head, self
        tail = Piece(self.tokens[k:], self.doc, int(self.tokens[k - 1]), self.cuts[j:] - k)
        return head, tail

    def without_separator(self) -> Piece:
        """A true start at a sequence start: its separator EOS becomes the sequence's r_0 instead of a token, so the
        doc sees exactly one EOS before its first real token (as it does when it starts mid-sequence)."""
        cuts = self.cuts[self.cuts > 1] - 1
        return Piece(self.tokens[1:], self.doc, int(self.tokens[0]), cuts)

    def last_cut(self, lo: int, hi: int) -> int | None:
        """The largest cut c with max(lo, 1) <= c <= hi, or None."""
        i = int(np.searchsorted(self.cuts, hi, side="right")) - 1
        if i >= 0 and self.cuts[i] >= max(lo, 1):
            return int(self.cuts[i])
        return None


@dataclass
class PackedSequence:
    tokens: np.ndarray  # uint16 [length]
    prev: int  # r_0
    seg_starts: list[int]
    seg_docs: list[int]
    seg_prevs: list[int]  # per segment: the real token before its first token (EOS at a doc start)

    def doc_ids(self) -> np.ndarray:
        return doc_ids_from_segments(self.seg_starts, self.seg_docs, len(self.tokens))


def doc_ids_from_segments(starts, docs, length: int) -> np.ndarray:
    starts = np.asarray(starts, np.int64)
    bounds = np.append(starts, length)
    return np.repeat(np.asarray(docs, np.int64), np.diff(bounds))


@dataclass
class PackStats:
    sequences: int = 0
    tokens_in: int = 0
    dropped_tail_tokens: int = 0
    aligned_cuts: int = 0  # the next sequence starts exactly at a file start
    near_cuts: int = 0  # fillers moved the cut toward a file start, not onto it
    plain_cuts: int = 0  # cut where the sequence ends
    filler_pieces: int = 0
    separators_as_r0: int = 0  # true starts at a sequence start: their separator is r_0, not a token


class SequencePacker:
    def __init__(self, length: int, cut_window: int = 1024, lookahead: int = 16, eos: int = 0) -> None:
        if length <= 0 or cut_window < 0 or cut_window >= length or lookahead < 0:
            raise ValueError("need 0 <= cut_window < length and lookahead >= 0")
        self.length = length
        self.eos = eos
        self.cut_window = cut_window
        self.lookahead = lookahead
        self.queue: deque[Piece] = deque()
        self.parts: list[np.ndarray] = []
        self.fill = 0
        self.seg_starts: list[int] = []
        self.seg_docs: list[int] = []
        self.seg_prevs: list[int] = []
        self.prev: int | None = None
        self.stats = PackStats()
        self.folded = False  # the sequence being filled began with a separator folded into its r_0

    def add(self, piece: Piece) -> Iterator[PackedSequence]:
        if len(piece) == 0:
            return
        self.queue.append(piece)
        self.stats.tokens_in += len(piece)
        while len(self.queue) > self.lookahead:
            yield from self._step()

    def finish(self) -> Iterator[PackedSequence]:
        while self.queue:
            yield from self._step()
        if self.fill:  # the last, partial sequence is dropped, with the separator folded into its r_0
            self.stats.dropped_tail_tokens += self.fill + int(self.folded)
            self.stats.separators_as_r0 -= int(self.folded)
        self._reset()

    def _reset(self) -> None:
        self.parts, self.fill, self.prev, self.folded = [], 0, None, False
        self.seg_starts, self.seg_docs, self.seg_prevs = [], [], []

    def _place(self, piece: Piece) -> None:
        if self.fill == 0:
            self.prev = piece.prev
        if not (self.seg_docs and self.seg_docs[-1] == piece.doc):
            self.seg_starts.append(self.fill)
            self.seg_docs.append(piece.doc)
            self.seg_prevs.append(piece.prev)
        self.parts.append(piece.tokens)
        self.fill += len(piece)

    def _fillers(self, room: int) -> list[int]:
        """Queue indices (in queue order) of whole pieces among the next `lookahead` that fill `room` best:
        largest first, each taken when it still fits."""
        candidates = [(len(self.queue[i]), i) for i in range(1, min(len(self.queue), self.lookahead + 1))
                      if len(self.queue[i]) <= room]
        chosen = []
        for size, i in sorted(candidates, key=lambda c: (-c[0], c[1])):
            if size <= room:
                chosen.append(i)
                room -= size
        return sorted(chosen)

    def _candidate_cuts(self, piece: Piece, free: int) -> list[int]:
        """Cuts in the sequence's last `cut_window` tokens, largest first; 0 too (the whole piece waits for the next
        sequence) when the sequence already holds tokens and the piece starts at a file start."""
        lo = max(free - self.cut_window, 1)
        i = int(np.searchsorted(piece.cuts, lo, side="left"))
        j = int(np.searchsorted(piece.cuts, free, side="right"))
        cuts = piece.cuts[i:j][::-1].tolist()
        if self.fill > 0 and piece.prev == self.eos and free <= self.cut_window:
            cuts.append(0)
        return cuts

    def _step(self) -> Iterator[PackedSequence]:
        if self.fill == 0 and self.queue[0].start and len(self.queue[0]) > 1:
            self.queue[0] = self.queue[0].without_separator()
            self.stats.separators_as_r0 += 1
            self.folded = True
        piece = self.queue[0]
        free = self.length - self.fill
        if len(piece) <= free:
            self._place(self.queue.popleft())
        else:
            cuts = self._candidate_cuts(piece, free)
            best: tuple[int, int, list[int]] | None = None  # (residual, cut, filler indices)
            if cuts and cuts[0] == free:
                best = (0, free, [])
            else:
                for cut in cuts:
                    fillers = self._fillers(free - cut)
                    if not fillers:
                        continue
                    residual = free - cut - sum(len(self.queue[k]) for k in fillers)
                    if best is None or residual < best[0]:
                        best = (residual, cut, fillers)
                    if residual == 0:
                        break
            if best is not None:
                residual, cut, fillers = best
                taken = [self.queue[k] for k in fillers]
                for k in reversed(fillers):
                    del self.queue[k]
                head, rest = piece.split(cut + residual)
                if len(head):
                    self._place(head)
                for f in taken:
                    self._place(f)
                self.queue[0] = rest
                self.stats.filler_pieces += len(taken)
                if residual == 0:
                    self.stats.aligned_cuts += 1
                else:
                    self.stats.near_cuts += 1
            else:
                self.stats.plain_cuts += 1
                head, rest = piece.split(free)
                self._place(head)
                self.queue[0] = rest
        if self.fill == self.length:
            yield self._emit()

    def _emit(self) -> PackedSequence:
        tokens = np.concatenate(self.parts).astype(np.uint16, copy=False)
        assert len(tokens) == self.length
        out = PackedSequence(tokens, int(self.prev), self.seg_starts, self.seg_docs, self.seg_prevs)  # type: ignore[arg-type]
        self._reset()
        self.stats.sequences += 1
        return out


# --------------------------------------------------------------------------------------------
# repo items
# --------------------------------------------------------------------------------------------
def merged_order(files: list[RepoFile], train_ready_rank: Callable[[str], int]) -> list[RepoFile]:
    """The repo's files in the merged train-ready order: (rank, path), ties by language and stream order (inside one
    language this is exactly its stream order)."""
    return sorted(files, key=lambda f: (train_ready_rank(f.path), f.path, f.lang_index, f.stream_index))


def rerank(files: list[RepoFile]) -> list[RepoFile]:
    """The packer's order: pack_rank, then path; ties keep the given (merged) order."""
    return sorted(files, key=lambda f: (pack_rank(f.path), f.path))


@dataclass
class RepoLayout:
    tokens: np.ndarray
    cuts: np.ndarray
    lang_tokens: dict[str, int] = field(default_factory=dict)
    header_tokens: int = 0
    headers_dropped: int = 0
    headers_refused: int = 0  # paths with special-token text


def header_dropped(seed: int, pass_index: int, group: str, path: str, drop: float) -> bool:
    return bucket(seed, f"header\n{pass_index}\n{group}\n{path}") < drop


def layout_repo(files: list[RepoFile], eos: int, header: Callable[[RepoFile], np.ndarray | None]) -> RepoLayout:
    """EOS, then per file [header] tokens EOS. `header(file)` gives the header ids, or None for no header."""
    parts: list[np.ndarray] = [np.asarray([eos], np.uint16)]
    cuts: list[int] = []
    pos = 1
    lang_tokens: dict[str, int] = {}
    header_tokens = 0
    eos_arr = np.asarray([eos], np.uint16)
    for i, f in enumerate(files):
        cuts.append(pos)
        h = header(f)
        n = len(f.tokens) + 1 + (0 if h is None else len(h))
        if h is not None and len(h):
            parts.append(h)
            header_tokens += len(h)
        parts.append(f.tokens)
        parts.append(eos_arr)
        lang_tokens[f.language] = lang_tokens.get(f.language, 0) + n + (1 if i == 0 else 0)
        pos += n
    tokens = np.concatenate(parts).astype(np.uint16, copy=False)
    return RepoLayout(tokens, np.asarray(cuts, np.int64), lang_tokens, header_tokens)


def cap_units(length: int, cuts: np.ndarray, unit: int, cut_window: int) -> list[tuple[int, int]]:
    """Consecutive ranges of at most `unit` tokens covering [0, length), each ending at a cut when one lies in its
    last `cut_window` tokens."""
    out = []
    start = 0
    while start < length:
        end = min(start + unit, length)
        if end < length:
            i = int(np.searchsorted(cuts, end, side="right")) - 1
            if i >= 0 and cuts[i] > start and cuts[i] >= end - cut_window:
                end = int(cuts[i])
        out.append((start, end))
        start = end
    return out


def cap_select(units: list[tuple[int, int]], cap: int, seed: int, pass_index: int, group: str) -> list[int]:
    """A seeded subset of the units (indices, in order) of at most `cap` tokens: units in hash order, each taken
    when it still fits."""
    order = sorted(range(len(units)), key=lambda k: (bucket(seed, f"cap\n{pass_index}\n{group}\n{k}"), k))
    chosen, total = [], 0
    for k in order:
        size = units[k][1] - units[k][0]
        if total + size <= cap:
            chosen.append(k)
            total += size
    return sorted(chosen)


def capped_runs(units: list[tuple[int, int]], chosen: list[int]) -> list[tuple[int, int]]:
    """Runs of consecutive chosen units, as (start, end) token ranges."""
    runs: list[tuple[int, int]] = []
    previous = None
    for k in chosen:
        s, e = units[k]
        if previous is not None and k == previous + 1:
            runs[-1] = (runs[-1][0], e)
        else:
            runs.append((s, e))
        previous = k
    return runs


def run_piece(tokens: np.ndarray, cuts: np.ndarray, start: int, end: int, doc: int, eos: int) -> Piece:
    """The tokens [start, end) of a repo layout as a piece. A part of the layout (a capped run) is a copy, so the
    whole layout is not kept alive while the piece waits in a queue or a shuffle buffer."""
    inner = cuts[(cuts > start) & (cuts < end)] - start
    prev = eos if start == 0 else int(tokens[start - 1])
    part = tokens if (start, end) == (0, len(tokens)) else tokens[start:end].copy()
    return Piece(part, doc, prev, inner.astype(np.int64), start == 0)
