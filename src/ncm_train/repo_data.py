"""Training sequences of the ncm-repo generator from the packed output (`ncm_train.m3data.packed`, design section 4).

**Order** (the manifests' loader rule, `packed.LOADER_RULE`). The parts of every pass of every stream of a split are
read in `parts_order` (a seeded permutation, blake2b per part); the order is cut into consecutive groups of
`buffer_parts` parts (a short last group joins the one before), and the items of a group (its sequences, or at a
shorter sequence length the `pieces` they are cut into) are read in a seeded permutation. So every item is shuffled
among the items of at least `buffer_parts` parts, as a shuffle buffer of that many parts does, and the order is a pure
function of (seed, epoch, group, length): item n of a phase is found without reading what came before it, so a
resumed run reads the same items the uninterrupted run would have read, and prefetching ahead is safe. After the last
group an epoch ends and the next one draws a new part order (seed, epoch).

**Phases.** Each training phase (`train.phases`: 2k, then 8k) reads its own items: phase 0 starts at the first group,
a later phase at the group after the one that held the previous phase's last item. Update u of a phase reads its
items u x G .. (u + 1) x G - 1 (G the phase's global batch), micro-batch m of process r the rows
m x b x N + r x b .. + b (b the per-process batch, N processes).

**Validation**: a fixed subset of the validation split (`PackedSplit.spread_sample`): sequences picked by a fixed
seed, stratified by stream (each stream's share of the split's sequences) and spread over all of a stream's parts
(one pick in each of n equal slices of its sequences), in a seeded order. A phase takes the first sequences of that
list it needs and cuts them into pieces: 1,024 2k pieces are the first 256 8k sequences cut in four, so the 2k and the
8k validation sets hold the same text.

**A batch** (`RepoBatch`) holds what the trainer needs of each sequence: the raw stream r_p = t_{p-1} and its doc ids
(doc(r_0) = the first segment's doc, `packed.raw_stream`), and the tokens of every window (the targets' tokens; for a
pretraining sequence the tokens reshaped into windows of 128, ctx_end = 128 j). Fine-tuning on pairs v2 plugs in
here: a source that yields `RepoBatch`es with its own ctx_end (the prompt's end) and absent windows. Its loss must then
be normalised over the present windows of the whole update, not of each micro-batch (the trainer's `repo_loss` is a
mean per micro-batch, right for pretraining where every micro-batch has the same number of windows)."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ncm_train.m3data.packed import PackedError, PackedPass, parts_order, pieces, raw_stream


@dataclass
class RepoBatch:
    """Sequences in host memory. `ctx_end` None: pretraining (window j after raw index 128 j, every window present)."""

    raw: torch.Tensor            # [batch, S] int64, r_p = t_{p-1}
    raw_doc: torch.Tensor        # [batch, S] int64
    windows: torch.Tensor        # [batch, W, window] int64, the tokens of every window (what its codes encode)
    ctx_end: torch.Tensor | None = None  # [batch, W] int64, -1 for an absent window
    replacements: torch.Tensor | None = None  # [batch * W, conditioning codes] int64 corruption draws, -1 = kept

    def tensors(self):
        return (self.raw, self.raw_doc, self.windows, self.ctx_end, self.replacements)

    @classmethod
    def from_tensors(cls, values) -> RepoBatch:
        return cls(*values)


def find_pass_dirs(paths) -> list[Path]:
    """The packed pass folders under `paths`: each path is a pass folder (it holds manifest.json) or a folder holding
    them at most two levels down (`<stream>/pass-N` or `pass-N`)."""
    found: list[Path] = []
    for given in paths:
        root = Path(given).expanduser()
        if (root / "manifest.json").is_file():
            found.append(root)
            continue
        below = sorted(root.glob("pass-*/manifest.json")) + sorted(root.glob("*/pass-*/manifest.json"))
        if not below:
            raise FileNotFoundError(f"{root}: no packed pass (a folder with manifest.json, or <stream>/pass-N "
                                    f"below it)")
        found.extend(path.parent for path in below)
    unique = list(dict.fromkeys(path.resolve() for path in found))
    if not unique:
        raise FileNotFoundError("no packed data given")
    return unique


def _seed_bytes(*parts) -> int:
    text = "\n".join(str(p) for p in parts).encode()
    return int.from_bytes(hashlib.blake2b(text, digest_size=8).digest(), "little")


class PackedSplit:
    """Every pass of one split (one or more streams) of the packed output, read in the loader order (module docstring).
    Parts are read through `PackedPass` (one instance per part held, so each keeps its one part decompressed; at most
    `cache_parts` are held). Safe to use from the prefetch thread and the training thread at once."""

    def __init__(self, paths, seed: int, buffer_parts: int = 4, verify: bool = True, cache_parts: int | None = None,
                 eos: int = 0):
        if buffer_parts < 1:
            raise ValueError(f"buffer_parts must be at least 1, got {buffer_parts}")
        self.dirs = find_pass_dirs(paths)
        self.seed = int(seed)
        self.buffer_parts = int(buffer_parts)
        self.verify = bool(verify)
        self.eos = int(eos)  # r_0 of a piece that starts a doc run without a recorded prev (`packed.pieces`)
        self.headers = {}
        for directory in self.dirs:
            header = PackedPass(directory, verify=False)
            key = (header.manifest["stream"], int(header.manifest["pass"]))
            if key in self.headers:
                raise PackedError(f"{directory}: stream {key[0]} pass {key[1]} is given twice")
            self.headers[key] = header
        manifests = [h.manifest for h in self.headers.values()]
        self.split = manifests[0]["split"]
        lengths = {int(m["seq_len"]) for m in manifests}
        if len(lengths) != 1:
            raise PackedError(f"the packed passes have different sequence lengths {sorted(lengths)}")
        self.seq_len = lengths.pop()
        self.manifests = manifests
        self.fingerprints = sorted({(m["stream"], m["fingerprint"]) for m in manifests})
        self._orders: dict[int, list[tuple[str, int, int]]] = {}
        self._groups: dict[int, list[list[tuple[str, int, int]]]] = {}
        self._cumulative: dict[tuple[int, int], np.ndarray] = {}
        self._lock = threading.Lock()
        self._cache: OrderedDict = OrderedDict()
        self._permutations: OrderedDict = OrderedDict()
        self.cache_parts = int(cache_parts) if cache_parts else self.buffer_parts + 2
        self.n_parts = len(self.order(0))
        self.n_sequences = sum(self.part_sequences(part) for part in self.order(0))

    # --- order ----------------------------------------------------------------------------------------------------

    def order(self, epoch: int) -> list[tuple[str, int, int]]:
        """Every part as (stream, pass, part index), in the loader order of `epoch` (epoch 0: the run's seed)."""
        if epoch not in self._orders:
            seed = self.seed if epoch == 0 else _seed_bytes("epoch", self.seed, epoch) % (2**31)
            self._orders[epoch] = parts_order(self.manifests, seed)
        return self._orders[epoch]

    def part_sequences(self, part: tuple[str, int, int]) -> int:
        stream, pass_index, index = part
        return int(self.headers[(stream, pass_index)].parts[index]["sequences"])

    def groups(self, epoch: int) -> list[list[tuple[str, int, int]]]:
        """The parts of `epoch` in groups of `buffer_parts` consecutive parts (a short last group joins the one
        before)."""
        if epoch not in self._groups:
            order = self.order(epoch)
            groups = [order[i:i + self.buffer_parts] for i in range(0, len(order), self.buffer_parts)]
            if len(groups) > 1 and len(groups[-1]) < self.buffer_parts:
                groups[-2].extend(groups.pop())
            self._groups[epoch] = groups
        return self._groups[epoch]

    def pieces_per_sequence(self, length: int) -> int:
        if length < 1 or self.seq_len % length:
            raise ValueError(f"the packed sequences of {self.seq_len} tokens do not cut into pieces of {length}")
        return self.seq_len // length

    def group_items(self, epoch: int, group: int, length: int) -> int:
        return sum(self.part_sequences(p) for p in self.groups(epoch)[group]) * self.pieces_per_sequence(length)

    def cumulative(self, epoch: int, length: int) -> np.ndarray:
        """[groups + 1]: the items before each group of `epoch` at `length`."""
        key = (epoch, length)
        if key not in self._cumulative:
            counts = [self.group_items(epoch, g, length) for g in range(len(self.groups(epoch)))]
            self._cumulative[key] = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        return self._cumulative[key]

    def epoch_items(self, epoch: int, length: int) -> int:
        return int(self.cumulative(epoch, length)[-1])

    def locate(self, start: tuple[int, int], length: int, item: int) -> tuple[int, int, int]:
        """(epoch, group, item within the group) of item `item` of a run of items starting at group start =
        (epoch, group) at `length`."""
        epoch, group = start
        if item < 0:
            raise IndexError(item)
        offset = int(self.cumulative(epoch, length)[group]) + int(item)
        while offset >= self.epoch_items(epoch, length):
            offset -= self.epoch_items(epoch, length)
            epoch += 1
        cumulative = self.cumulative(epoch, length)
        group = int(np.searchsorted(cumulative, offset, side="right")) - 1
        return epoch, group, offset - int(cumulative[group])

    def next_group(self, epoch: int, group: int) -> tuple[int, int]:
        group += 1
        if group >= len(self.groups(epoch)):
            return epoch + 1, 0
        return epoch, group

    def permutation(self, epoch: int, group: int, length: int) -> np.ndarray:
        """The order of a group's items (seeded by seed, split, epoch, group and length; the last few are kept)."""
        key = (epoch, group, length)
        with self._lock:
            if key in self._permutations:
                return self._permutations[key]
        count = self.group_items(epoch, group, length)
        rng = np.random.default_rng(_seed_bytes("items", self.seed, self.split, epoch, group, length))
        order = rng.permutation(count)
        with self._lock:
            self._permutations[key] = order
            while len(self._permutations) > 4:
                self._permutations.popitem(last=False)
        return order

    # --- reading --------------------------------------------------------------------------------------------------

    def _pass_for(self, part: tuple[str, int, int]) -> PackedPass:
        with self._lock:
            if part in self._cache:
                self._cache.move_to_end(part)
                return self._cache[part]
            stream, pass_index, _ = part
            reader = PackedPass(self.headers[(stream, pass_index)].dir, verify=self.verify)
            self._cache[part] = reader
            while len(self._cache) > self.cache_parts:
                self._cache.popitem(last=False)
            return reader

    def sequence(self, part: tuple[str, int, int], local: int):
        """Sequence `local` of a part (`packed.Sequence`)."""
        stream, pass_index, index = part
        reader = self._pass_for(part)
        first = int(reader.starts[index])
        with self._lock:  # one part per reader: its loads must not interleave
            return reader.sequence(first + local)

    def group_item(self, epoch: int, group: int, length: int, position: int):
        """The `position`-th item of a group in its permuted order: a `packed.Sequence` of `length` tokens."""
        item = int(self.permutation(epoch, group, length)[position])
        per = self.pieces_per_sequence(length)
        sequence_index, piece = divmod(item, per)
        for part in self.groups(epoch)[group]:
            count = self.part_sequences(part)
            if sequence_index < count:
                sequence = self.sequence(part, sequence_index)
                return sequence if per == 1 else pieces(sequence, length, eos=self.eos)[piece]
            sequence_index -= count
        raise IndexError(item)

    def spread_sample(self, count: int, seed: int) -> list:
        """`count` packed sequences (`packed.Sequence`, full length) picked by `seed`: stratified by stream (largest
        remainder of each stream's share, at least one per stream while count allows), within a stream one pick in
        each of n equal slices of its sequences (all its passes and parts in order), returned in a seeded order. The
        same arguments give the same list."""
        streams: dict[str, list[tuple[str, int, int]]] = {}
        for part in sorted(self.order(0), key=lambda p: (p[0], p[1], p[2])):
            streams.setdefault(part[0], []).append(part)
        totals = {name: sum(self.part_sequences(p) for p in parts) for name, parts in streams.items()}
        count = min(int(count), sum(totals.values()))
        if count <= 0:
            return []
        names = sorted(totals)
        shares = {name: count * totals[name] / sum(totals.values()) for name in names}
        quota = {name: min(totals[name], int(shares[name])) for name in names}
        if count >= len(names):
            for name in names:
                quota[name] = max(quota[name], 1)
        while sum(quota.values()) > count:
            name = max((n for n in names if quota[n] > 1), key=lambda n: quota[n] - shares[n])
            quota[name] -= 1
        while sum(quota.values()) < count:
            name = max((n for n in names if quota[n] < totals[n]), key=lambda n: shares[n] - quota[n])
            quota[name] += 1
        rng = np.random.default_rng(_seed_bytes("spread", seed, self.split))
        picks = []
        for name in names:
            n, total = quota[name], totals[name]
            positions = np.floor((np.arange(n) + rng.random(n)) * total / max(n, 1)).astype(np.int64)
            bounds = np.cumsum([0] + [self.part_sequences(p) for p in streams[name]])
            for position in positions.tolist():
                part = int(np.searchsorted(bounds, position, side="right")) - 1
                picks.append((streams[name][part], position - int(bounds[part])))
        order = rng.permutation(len(picks))
        by_part = sorted(range(len(picks)), key=lambda i: picks[i])  # read part by part
        read = {}
        for index in by_part:
            read[index] = self.sequence(*picks[index])
        return [read[int(i)] for i in order]

    def in_order(self, length: int, count: int, epoch: int = 0):
        """The first `count` items at `length` in the part order of `epoch`, sequences in their order, pieces in theirs
        (no shuffle): the fixed validation subset."""
        per = self.pieces_per_sequence(length)
        out = []
        for part in self.order(epoch):
            for local in range(self.part_sequences(part)):
                sequence = self.sequence(part, local)
                out.extend([sequence] if per == 1 else pieces(sequence, length, eos=self.eos))
                if len(out) >= count:
                    return out[:count]
        return out


def phase_starts(split: PackedSplit, phases) -> list[tuple[int, int]]:
    """(epoch, group) where each phase's items start: phase 0 at the first group, a later phase at the group after the
    one holding the previous phase's last item (module docstring)."""
    starts = [(0, 0)]
    for phase in list(phases)[:-1]:
        last = int(phase.steps) * int(phase.global_batch_size) - 1
        if last < 0:
            starts.append(starts[-1])
            continue
        epoch, group, _ = split.locate(starts[-1], int(phase.seq_len), last)
        starts.append(split.next_group(epoch, group))
    return starts


def phase_capacity(split: PackedSplit, phases) -> int:
    """How many items the last phase can read in the first epoch (from its start group to the epoch's end): 0 when the
    phases before it already read past it."""
    epoch, group = phase_starts(split, phases)[-1]
    if epoch > 0:
        return 0
    length = int(list(phases)[-1].seq_len)
    return split.epoch_items(0, length) - int(split.cumulative(0, length)[group])


def batch_of(sequences, window: int) -> RepoBatch:
    """A pretraining `RepoBatch` of `packed.Sequence`s of one length (a multiple of `window`)."""
    raws, docs, tokens = [], [], []
    for sequence in sequences:
        raw, doc = raw_stream(sequence)
        raws.append(raw.astype(np.int64))
        docs.append(np.asarray(doc, dtype=np.int64))
        tokens.append(np.asarray(sequence.tokens, dtype=np.int64))
    length = len(tokens[0])
    if length % window:
        raise ValueError(f"a sequence of {length} tokens does not hold whole windows of {window}")
    stacked = torch.from_numpy(np.stack(tokens))
    return RepoBatch(torch.from_numpy(np.stack(raws)), torch.from_numpy(np.stack(docs)),
                     stacked.view(len(tokens), length // window, window))
