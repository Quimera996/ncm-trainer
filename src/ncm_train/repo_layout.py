"""The sequence layout, attention mask and positions of the M3 generator `ncm-repo` (design: the M3 design notes,
section 2, option D).

A sequence is a token-causal raw stream followed by the code blocks of its windows:

    [raw r_0 .. r_{S-1}][window 0: levels 1 .. K-1][window 1: levels 1 .. K-1] ... [window W-1: levels 1 .. K-1]

The raw stream is the data tokens shifted by one (r_p = t_{p-1}; r_0 is the real preceding token, EOS only at a true
start).
Window w has a `ctx_end`: the raw index of the last token before it. Its level 0 is read from the hidden state at raw
position ctx_end (upstream's `predict_level0`, from the stream); levels 1 .. K-1 are its code block, laid out level by
level as upstream lays out one window's targets. A window with ctx_end -1 is absent (padding of a batch whose
sequences have fewer windows): its codes see only their own level, and its outputs are not targets.

The mask has one rule. Every position carries three numbers:
    doc    raw: the document of the token; code: the document of r_ctx_end (by definition the window's document)
    limit  raw: its own index; code: the window's ctx_end
    block  raw: -1; code: the id of its (window, level) block
and a query sees a key when
    the key is raw (block -1), in the query's document, at an index <= the query's limit, or
    the key is a code of the query's own block.
So a raw position sees the earlier raw positions of its document (itself included), and a code sees the raw positions
<= ctx_end of its window's document plus the codes of its own level of its own window. No row is ever fully masked: a
raw row sees itself, a code row its own block. Padding raw positions carry doc -1: they see only earlier padding,
and nothing real sees them (real documents are >= 0).

`allowed` is that rule. The FlexAttention `mask_mod` and the dense reference mask both call it, on per-position tables,
so the two cannot drift apart; the tests also check it against a plain loop over the design's table.

Positions (RoPE on the token axis): raw r_p sits at p; code i of level k (length l_k) of a window at `ctx_end` sits at
    baseline  ctx_end + 1 + i                                  (upstream's level-local index moved to the window)
    centres   ctx_end + 0.5 + (i + 0.5) * window / l_k         (the centre of the tokens the code covers)
Both agree at the finest level (l_k = window). `level_positions` is the one function the trainer and the runtime
(chunk 7) both use. Positions are absolute raw indices rounded to float32, and RoPE turns them into float32 angles
(upstream's `precompute_rope_cos_sin`): the same token pattern at raw index 0 and at raw index 5,000 gets slightly
different angles (float32 spacing is ~5e-4 at 5,000). A test that compares the teacher-forced logits of a window
in a training sequence with the runtime's for the same prompt must place the document at the same raw index in both
(e.g. 0), or allow a tolerance. Packed pairs do that for every pair: `build_layout(..., restart_positions=True)`
counts positions from 0 again at each document's first raw position (RoPE is relative, so this changes nothing but
the float32 rounding), and a pair's logits then equal the runtime's for its prompt wherever it was packed.

The block mask FlexAttention skips blocks with is built from the same rule a few query blocks at a time
(`RepoLayout.block_mask`), never as a dense N^2 mask: torch's eager `create_block_mask` materialises one (2.4 G
booleans plus temporaries per 8k sequence).

Nothing here imports upstream: the runtime reuses this module as it is.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

POSITION_VARIANTS = ("baseline", "centres")
RAW_BLOCK = -1     # `block` of a raw position
PAD_DOC = -1       # `doc` of a padding raw position
ABSENT = -1        # ctx_end of an absent window
DEFAULT_FLEX_BLOCK = 128
# Booleans per temporary when the block mask is built: a slab of query rows times every key. `allowed` makes a few
# temporaries of this size, so the extra memory stays a small multiple of it whatever the sequence length.
BLOCK_MASK_SLAB = 4 * 1024 * 1024


def level_positions(ctx_end: torch.Tensor, length: int, window: int, variant: str) -> torch.Tensor:
    """The RoPE positions of the `length` codes of one level of windows that start after raw index `ctx_end`
    (a tensor of any shape): [..., length], float32. `window` is the number of tokens a window holds (128).

    baseline: ctx_end + 1 + i. centres: ctx_end + 0.5 + (i + 0.5) * window / length. Computed in float64 and rounded
    once to float32, so the trainer and the runtime get the same bits from the same inputs."""
    if variant not in POSITION_VARIANTS:
        raise ValueError(f"position variant must be one of {POSITION_VARIANTS}, got {variant!r}")
    if length < 1 or window < 1:
        raise ValueError(f"length and window must be positive, got length {length}, window {window}")
    index = torch.arange(length, dtype=torch.float64, device=ctx_end.device)
    if variant == "baseline":
        offsets = 1.0 + index
    else:
        offsets = 0.5 + (index + 0.5) * (float(window) / float(length))
    return (ctx_end.to(torch.float64).unsqueeze(-1) + offsets).to(torch.float32)


def code_positions(ctx_end: torch.Tensor, lengths: Sequence[int], window: int, variant: str) -> torch.Tensor:
    """`level_positions` of every level in `lengths`, concatenated in that order: [..., sum(lengths)]."""
    return torch.cat([level_positions(ctx_end, int(length), window, variant) for length in lengths], dim=-1)


def allowed(doc_q: torch.Tensor, limit_q: torch.Tensor, block_q: torch.Tensor,
            doc_k: torch.Tensor, block_k: torch.Tensor, index_k: torch.Tensor) -> torch.Tensor:
    """The mask rule (module docstring), elementwise and broadcasting: True where the query may attend to the key."""
    raw_key = block_k == RAW_BLOCK
    return (raw_key & (doc_k == doc_q) & (index_k <= limit_q)) | (~raw_key & (block_k == block_q))


@dataclass(eq=False)
class RepoLayout:
    """The layout of a batch of `ncm-repo` sequences, all of the same shape: S raw positions and W windows of
    `sum(levels[1:])` codes each. Build it with `build_layout` or `pretraining_layout`.

    ctx_end    [batch, W] long, ABSENT for an absent window
    window_doc [batch, W] long, the document of r_ctx_end (PAD_DOC for an absent window)
    doc, limit, block  [batch, N] long: the mask tables (module docstring), N = S + W * sum(levels[1:])
    positions  [N] float32 when every sequence of the batch has the same ctx_end (pretraining), else [batch, N]
    """

    raw_length: int
    window: int
    levels: tuple[int, ...]
    variant: str
    ctx_end: torch.Tensor
    window_doc: torch.Tensor
    doc: torch.Tensor
    limit: torch.Tensor
    block: torch.Tensor
    positions: torch.Tensor
    _block_masks: dict = field(default_factory=dict, repr=False)

    @property
    def batch(self) -> int:
        return int(self.doc.shape[0])

    @property
    def windows(self) -> int:
        return int(self.ctx_end.shape[1])

    @property
    def code_length(self) -> int:
        """Codes per window: the predicted levels 1 .. K-1."""
        return sum(self.levels[1:])

    @property
    def length(self) -> int:
        return int(self.doc.shape[1])

    def to(self, device: torch.device | str) -> RepoLayout:
        """The same layout on `device` (block masks are made again there)."""
        moved = {name: getattr(self, name).to(device)
                 for name in ("ctx_end", "window_doc", "doc", "limit", "block", "positions")}
        return RepoLayout(self.raw_length, self.window, self.levels, self.variant, **moved)

    def dense_mask(self) -> torch.Tensor:
        """The mask as a dense boolean tensor [batch, 1, N, N] (True: attend), for SDPA. The reference path: it
        holds N^2 booleans per sequence (2.4 GB at 8k), so it is for tests and short sequences."""
        index = torch.arange(self.length, device=self.doc.device)
        mask = allowed(self.doc[:, :, None], self.limit[:, :, None], self.block[:, :, None],
                       self.doc[:, None, :], self.block[:, None, :], index[None, None, :])
        return mask[:, None]

    def mask_mod(self):
        """The FlexAttention `mask_mod` of this layout: `allowed` on the tables, indexed per sequence. Indices past
        the end (FlexAttention rounds lengths up to its block size) are clamped to the last position."""
        doc, limit, block, last = self.doc, self.limit, self.block, self.length - 1

        def mask_mod(b, h, q_idx, kv_idx):
            q = torch.clamp(q_idx, max=last)
            kv = torch.clamp(kv_idx, max=last)
            return allowed(doc[b, q], limit[b, q], block[b, q], doc[b, kv], block[b, kv], kv)

        return mask_mod

    def block_mask(self, block_size: int = DEFAULT_FLEX_BLOCK, slab: int = BLOCK_MASK_SLAB):
        """The FlexAttention block mask of this layout (made once per block size and kept). Make it outside any
        compiled region.

        The same BlockMask torch's `create_block_mask(self.mask_mod(), B=batch, H=None, ...)` makes (the tests compare
        the two), without its dense [batch, N, N] mask: the rule is evaluated for a slab of whole query blocks at a
        time (about `slab` booleans), reduced to per-block counts, and dropped. A block is full when the rule allows
        every one of its pairs, partial when it allows some; blocks over the end of the sequence count their padding
        as masked, as torch's does."""
        if block_size not in self._block_masks:
            self._block_masks[block_size] = self._build_block_mask(int(block_size), int(slab))
        return self._block_masks[block_size]

    def block_counts(self, block_size: int, slab: int = BLOCK_MASK_SLAB) -> torch.Tensor:
        """How many pairs the rule allows in each (query block, key block) tile: [batch, query blocks, key blocks]
        int32. Built slab by slab (see `block_mask`)."""
        if block_size < 1:
            raise ValueError(f"block_size must be positive, got {block_size}")
        batch, length, device = self.batch, self.length, self.doc.device
        blocks = -(-length // block_size)
        rows_per_slab = max(1, slab // max(1, batch * length * block_size)) * block_size
        index = torch.arange(length, device=device)
        counts = torch.empty(batch, blocks, blocks, dtype=torch.int32, device=device)
        pad_keys = blocks * block_size - length
        for start in range(0, length, rows_per_slab):
            end = min(start + rows_per_slab, length)
            mask = allowed(self.doc[:, start:end, None], self.limit[:, start:end, None],
                           self.block[:, start:end, None], self.doc[:, None, :], self.block[:, None, :],
                           index[None, None, :])
            pad_rows = -(-(end - start) // block_size) * block_size - (end - start)
            if pad_keys or pad_rows:
                mask = torch.nn.functional.pad(mask, (0, pad_keys, 0, pad_rows))
            tiles = mask.view(batch, -1, block_size, blocks, block_size).sum(dim=(2, 4), dtype=torch.int32)
            first = start // block_size
            counts[:, first:first + tiles.shape[1]] = tiles
        return counts

    def _build_block_mask(self, block_size: int, slab: int):
        from torch.nn.attention.flex_attention import BlockMask

        counts = self.block_counts(block_size, slab)[:, None]          # [batch, 1, query blocks, key blocks]
        full = counts == block_size * block_size
        partial = (counts > 0) & ~full

        def ordered(dense: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Per query block: how many key blocks, and their indices first (torch's `_dense_to_ordered`)."""
            dense = dense.to(torch.int32)
            indices = torch.argsort(dense, dim=-1, descending=True, stable=True)
            return dense.sum(dim=-1).to(torch.int32).contiguous(), indices.to(torch.int32).contiguous()

        kv_num, kv_indices = ordered(partial)
        full_num, full_indices = ordered(full)
        return BlockMask.from_kv_blocks(kv_num, kv_indices, full_num, full_indices, BLOCK_SIZE=(block_size, block_size),
                                        mask_mod=self.mask_mod(), seq_lengths=(self.length, self.length))

    def check_block_mask(self, block_mask) -> None:
        """Refuse a block mask that cannot belong to this layout: another sequence length or batch size."""
        lengths = tuple(int(n) for n in block_mask.seq_lengths)
        batch = int(block_mask.kv_num_blocks.shape[0])
        if lengths != (self.length, self.length) or batch != self.batch:
            raise ValueError(f"the block mask is for {batch} sequences of {lengths} positions; the layout has "
                             f"{self.batch} of {self.length}. Use layout.block_mask().")


def build_layout(raw_doc: torch.Tensor, ctx_end: torch.Tensor, levels: Sequence[int], window: int,
                 variant: str = "baseline", restart_positions: bool = False) -> RepoLayout:
    """The layout of a batch: `raw_doc` [batch, S] the document of every raw position (PAD_DOC for padding, else
    >= 0), `ctx_end` [batch, W] the raw index of the last token before each window (ABSENT for an absent window),
    `levels` all of the compressor's level lengths (level 0 first; it must have length 1: it is read at ctx_end),
    `window` the tokens per window, `variant` the code positions (POSITION_VARIANTS).

    The doc-id contract (checked): raw_doc[b, p] is the document of the token r_p holds, t_{p-1} (r_0: the token
    before the sequence, so the separator EOS at a document's start already carries the new document's id); within
    a row every document id other than PAD_DOC forms one contiguous run (a document never comes back after another
    one; ids may repeat across rows). Padding may sit anywhere.

    Pretraining: `pretraining_layout`. Pairs: ctx_end is the prompt's last raw index, the doc the pair's id; only
    target windows have code blocks.

    `restart_positions`: positions count from 0 again at the first raw position of every run of one document id
    (`document_positions`), and code positions follow from that local ctx_end. The mask is unchanged (it uses raw
    indices). For packed pairs (`ncm_train.pairs_v2`): each pair then sits at the positions the runtime gives the
    same prompt (its stream from position 0), so a pair's logits do not depend on where it was packed (RoPE angles
    are float32: see the module docstring)."""
    levels = tuple(int(length) for length in levels)
    if len(levels) < 2 or levels[0] != 1:
        raise ValueError(f"levels must start with a level of length 1 (read at r_ctx_end) and have at least two "
                         f"levels, got {list(levels)}")
    if variant not in POSITION_VARIANTS:
        raise ValueError(f"position variant must be one of {POSITION_VARIANTS}, got {variant!r}")
    if raw_doc.dim() != 2 or ctx_end.dim() != 2 or raw_doc.shape[0] != ctx_end.shape[0]:
        raise ValueError(f"raw_doc must be [batch, S] and ctx_end [batch, W], got {tuple(raw_doc.shape)} and "
                         f"{tuple(ctx_end.shape)}")
    raw_doc, ctx_end = raw_doc.long().contiguous(), ctx_end.long().contiguous()
    batch, raw_length = raw_doc.shape
    windows = ctx_end.shape[1]
    device = raw_doc.device
    if bool((raw_doc < PAD_DOC).any()):
        raise ValueError("raw_doc holds a document id below -1")
    check_contiguous_documents(raw_doc)
    if bool(((ctx_end < ABSENT) | (ctx_end >= raw_length)).any()):
        raise ValueError(f"ctx_end must be -1 (absent) or a raw index in 0 .. {raw_length - 1}")
    present = ctx_end != ABSENT
    window_doc = torch.where(present, raw_doc.gather(1, ctx_end.clamp(min=0)), torch.full_like(ctx_end, PAD_DOC))
    if bool((present & (window_doc == PAD_DOC)).any()):
        raise ValueError("a window's ctx_end points at a padding raw position (doc -1)")

    predicted = levels[1:]
    code_length = sum(predicted)
    level_of_code = torch.cat([torch.full((length,), k, dtype=torch.long, device=device)
                               for k, length in enumerate(predicted)])                       # [code_length]
    window_index = torch.arange(windows, device=device)
    block_ids = (window_index[:, None] * len(predicted) + level_of_code[None, :]).reshape(-1)  # [W * code_length]

    raw_index = torch.arange(raw_length, device=device)
    doc = torch.cat([raw_doc, window_doc.repeat_interleave(code_length, dim=1)], dim=1)
    limit = torch.cat([raw_index.expand(batch, -1), ctx_end.repeat_interleave(code_length, dim=1)], dim=1)
    block = torch.cat([torch.full((batch, raw_length), RAW_BLOCK, dtype=torch.long, device=device),
                       block_ids.expand(batch, -1)], dim=1)

    if restart_positions:
        raw_positions = document_positions(raw_doc)
        local_end = torch.where(present, raw_positions.gather(1, ctx_end.clamp(min=0)), torch.zeros_like(ctx_end))
        codes = code_positions(local_end, predicted, window, variant).reshape(batch, -1)
        positions = torch.cat([raw_positions.to(torch.float32), codes], dim=1)
        if bool(torch.equal(positions, positions[:1].expand_as(positions))):
            positions = positions[0]
    else:
        shared = bool(torch.equal(ctx_end, ctx_end[:1].expand_as(ctx_end)))
        ends = ctx_end[:1] if shared else ctx_end
        codes = code_positions(ends.clamp(min=0), predicted, window, variant).reshape(ends.shape[0], -1)
        positions = torch.cat([raw_index.to(torch.float32).expand(ends.shape[0], -1), codes], dim=1)
        if shared:
            positions = positions[0]
    return RepoLayout(raw_length, int(window), levels, variant, ctx_end, window_doc, doc.contiguous(),
                      limit.contiguous(), block.contiguous(), positions.contiguous())


def document_positions(raw_doc: torch.Tensor) -> torch.Tensor:
    """[batch, S] long: every raw index minus the first index of its run of one document id (padding runs too), so
    each document's positions start at 0."""
    batch, length = raw_doc.shape
    index = torch.arange(length, device=raw_doc.device).expand(batch, -1)
    starts = torch.ones_like(raw_doc, dtype=torch.bool)
    starts[:, 1:] = raw_doc[:, 1:] != raw_doc[:, :-1]
    first = torch.where(starts, index, torch.zeros_like(index)).cummax(dim=1).values
    return index - first


def check_contiguous_documents(raw_doc: torch.Tensor) -> None:
    """Refuse a [batch, S] doc-id table in which a document id (other than PAD_DOC) forms more than one run in a
    row: the mask's `index <= limit` would let a document's later run see its earlier one across another document."""
    real = raw_doc != PAD_DOC
    starts = real.clone()
    starts[:, 1:] &= raw_doc[:, 1:] != raw_doc[:, :-1]
    runs = starts.sum(dim=1)
    ordered = raw_doc.sort(dim=1).values
    first = ordered != PAD_DOC
    first[:, 1:] &= ordered[:, 1:] != ordered[:, :-1]
    distinct = first.sum(dim=1)
    bad = (runs != distinct).nonzero().flatten().tolist()
    if bad:
        raise ValueError(f"raw_doc row {bad[0]}: a document id forms more than one contiguous run "
                         f"({int(runs[bad[0]])} runs of {int(distinct[bad[0]])} documents)")


def pretraining_ctx_end(raw_length: int, window: int) -> torch.Tensor:
    """ctx_end of every window of a pretraining sequence of `raw_length` raw positions: 0, window, 2 window, ...
    (window j holds the tokens t_{window j} .., and r_{window j} = t_{window j - 1} is the last token before it)."""
    if raw_length % window:
        raise ValueError(f"a pretraining sequence holds whole windows: {raw_length} is not a multiple of {window}")
    return torch.arange(0, raw_length, window, dtype=torch.long)


def pretraining_layout(raw_doc: torch.Tensor, levels: Sequence[int], window: int,
                       variant: str = "baseline") -> RepoLayout:
    """The layout of a batch of packed pretraining sequences: `raw_doc` [batch, S] (S a multiple of `window`), one
    window per `window` tokens, ctx_end = window * j, the window's document that of r_ctx_end (a window where a repo
    ends and the next starts is predicted from the first one's context: accepted noise, design section 2)."""
    ends = pretraining_ctx_end(int(raw_doc.shape[1]), int(window)).to(raw_doc.device)
    return build_layout(raw_doc, ends.expand(raw_doc.shape[0], -1), levels, window, variant)
