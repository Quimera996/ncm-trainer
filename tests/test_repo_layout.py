"""The ncm-repo layout: positions (both variants), the one mask rule against the design's table, no fully-masked row,
and the FlexAttention block mask against the dense mask."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch

from conftest import LEVELS, WINDOW
from ncm_train.repo_layout import (
    ABSENT,
    PAD_DOC,
    RAW_BLOCK,
    build_layout,
    check_contiguous_documents,
    code_positions,
    level_positions,
    pretraining_ctx_end,
    pretraining_layout,
)
from repo_helpers import random_pair_layout, random_pretraining_layout, raw_docs_of, reference_mask

CODE_LENGTH = sum(LEVELS[1:])


def random_layouts(seed: int, count: int):
    """Pretraining layouts (random document boundaries, straddling windows) and pairs-style ones (any ctx_end,
    absent windows, padding), both position variants."""
    rng = np.random.default_rng(seed)
    for index in range(count):
        variant = ("baseline", "centres")[index % 2]
        if index % 3 == 2:
            yield random_pair_layout(rng, batch=int(rng.integers(1, 4)), raw_length=int(rng.integers(8, 60)),
                                     windows=int(rng.integers(1, 4)), variant=variant)
        else:
            yield random_pretraining_layout(rng, batch=int(rng.integers(1, 4)), windows=int(rng.integers(1, 5)),
                                            variant=variant)


# --- positions -------------------------------------------------------------------------------------------------------


def test_level_positions_baseline_and_centres():
    ctx_end = torch.tensor([5, 128])
    baseline = level_positions(ctx_end, 4, 16, "baseline")
    centres = level_positions(ctx_end, 4, 16, "centres")
    assert baseline.dtype == torch.float32 and baseline.shape == (2, 4)
    assert baseline.tolist() == [[6, 7, 8, 9], [129, 130, 131, 132]]
    # ctx_end + 0.5 + (i + 0.5) * 16 / 4: the centres of tokens 1..4, 5..8, 9..12, 13..16 after ctx_end
    assert centres.tolist() == [[7.5, 11.5, 15.5, 19.5], [130.5, 134.5, 138.5, 142.5]]


def test_variants_agree_at_the_finest_level_and_centres_stay_inside_the_window():
    ctx_end = torch.arange(0, 8192, 128)
    finest = 128
    baseline = level_positions(ctx_end, finest, 128, "baseline")
    assert torch.equal(baseline, level_positions(ctx_end, finest, 128, "centres"))
    for length in (1, 8, 16, 24, 52, 108):
        centres = level_positions(ctx_end, length, 128, "centres")
        offsets = centres - ctx_end[:, None].float()
        assert bool((offsets > 0.5).all()) and bool((offsets < 128.5).all())
        assert bool((centres.diff(dim=-1) > 0).all())


def test_level_positions_refuses_unknown_variant():
    with pytest.raises(ValueError, match="position variant"):
        level_positions(torch.tensor([0]), 4, 16, "scaled")


def test_layout_positions_raw_at_p_codes_by_the_shared_function():
    docs = torch.zeros(2, 3 * WINDOW, dtype=torch.long)
    for variant in ("baseline", "centres"):
        layout = pretraining_layout(docs, LEVELS, WINDOW, variant)
        assert layout.positions.dim() == 1  # every sequence has the same ctx_end: one shared table
        assert torch.equal(layout.positions[: 3 * WINDOW], torch.arange(3 * WINDOW, dtype=torch.float32))
        ends = pretraining_ctx_end(3 * WINDOW, WINDOW)
        expected = code_positions(ends, LEVELS[1:], WINDOW, variant).reshape(-1)
        assert torch.equal(layout.positions[3 * WINDOW :], expected)
    pairs = build_layout(torch.zeros(2, 20, dtype=torch.long), torch.tensor([[3, 9], [12, ABSENT]]), LEVELS, WINDOW,
                         "centres")
    assert pairs.positions.shape == (2, 20 + 2 * CODE_LENGTH)
    assert torch.equal(pairs.positions[1, 20 : 20 + CODE_LENGTH], code_positions(torch.tensor(12), LEVELS[1:], WINDOW,
                                                                                 "centres"))


# --- the mask --------------------------------------------------------------------------------------------------------


def test_pretraining_ctx_end_and_window_documents():
    docs = torch.tensor([[0] * 20 + [1] * 12 + [2] * 16])  # doc 1 starts inside window 1, doc 2 at window 2's ctx_end
    layout = pretraining_layout(docs, LEVELS, WINDOW)
    assert layout.ctx_end.tolist() == [[0, 16, 32]]
    assert layout.window_doc.tolist() == [[0, 0, 2]]  # window 1 straddles docs 0 and 1: predicted from doc 0
    assert layout.length == 48 + 3 * CODE_LENGTH
    assert bool((layout.block[:, :48] == RAW_BLOCK).all())
    assert layout.block[0, 48:].unique().numel() == 3 * (len(LEVELS) - 1)


def test_dense_mask_equals_the_design_table():
    for layout in random_layouts(seed=0, count=24):
        expected = reference_mask(raw_docs_of(layout), layout.ctx_end, LEVELS)
        assert torch.equal(layout.dense_mask(), expected)


def test_no_row_is_fully_masked_on_random_layouts():
    for layout in random_layouts(seed=1, count=200):
        mask = layout.dense_mask()
        assert bool(mask.any(dim=-1).all()), "a query row sees nothing"
        # every row sees itself, and every present window's codes see r_ctx_end
        assert bool(torch.diagonal(mask[:, 0], dim1=-2, dim2=-1).all())
        for b in range(layout.batch):
            for w, end in enumerate(layout.ctx_end[b].tolist()):
                if end != ABSENT:
                    start = layout.raw_length + w * CODE_LENGTH
                    assert bool(mask[b, 0, start : start + CODE_LENGTH, end].all())


def test_codes_never_see_their_own_window_tokens_or_other_documents():
    for layout in random_layouts(seed=2, count=40):
        mask = layout.dense_mask()[:, 0]
        raw = layout.raw_length
        for b in range(layout.batch):
            for w, end in enumerate(layout.ctx_end[b].tolist()):
                rows = mask[b, raw + w * CODE_LENGTH : raw + (w + 1) * CODE_LENGTH, :raw]
                assert not bool(rows[:, end + 1 :].any())  # nothing after ctx_end (end = -1: nothing at all)
                if end != ABSENT:
                    other = layout.doc[b, :raw] != layout.window_doc[b, w]
                    assert not bool(rows[:, other].any())
                    assert layout.window_doc[b, w] != PAD_DOC


def test_flex_block_mask_matches_the_dense_mask():
    """The block mask FlexAttention skips blocks with: a block it computes must hold an allowed pair, a block it
    skips none, and a block it marks full (no mask_mod call on the GPU) must be allowed everywhere."""
    block_size = 16
    for layout in random_layouts(seed=3, count=12):
        dense = layout.dense_mask()[:, 0]
        length = layout.length
        blocks = -(-length // block_size)
        padded = torch.zeros(layout.batch, blocks * block_size, blocks * block_size, dtype=torch.bool)
        padded[:, :length, :length] = dense
        tiles = padded.view(layout.batch, blocks, block_size, blocks, block_size)
        any_allowed = tiles.any(dim=(2, 4))
        valid = torch.zeros(blocks * block_size, dtype=torch.bool)
        valid[:length] = True
        inside = (valid.view(blocks, block_size)[:, None, :, None] & valid.view(blocks, block_size)[None, :, None, :])
        all_allowed = (tiles.permute(0, 1, 3, 2, 4) | ~inside).all(dim=(3, 4))

        block_mask = layout.block_mask(block_size)
        computed = block_mask.to_dense()[:, 0].bool()
        assert torch.equal(computed, any_allowed)
        full = torch.zeros_like(computed)
        if block_mask.full_kv_num_blocks is not None:
            for b in range(layout.batch):
                for row in range(blocks):
                    count = int(block_mask.full_kv_num_blocks[b, 0, row])
                    full[b, row, block_mask.full_kv_indices[b, 0, row, :count].long()] = True
        assert not bool((full & ~all_allowed).any())


def test_block_mask_equals_torchs_create_block_mask():
    """Slab by slab, the same BlockMask torch's eager `create_block_mask` makes from the dense mask: every index
    table, for query and key blocks, partial and full, at block sizes that do and do not divide the length."""
    from torch.nn.attention.flex_attention import create_block_mask

    for index, layout in enumerate(random_layouts(seed=4, count=10)):
        block_size = (16, 7, 128, 2)[index % 4]  # 2: a diagonal raw tile allows 3 of its 4 pairs (not full)
        ours = layout.block_mask(block_size, slab=block_size * layout.length)  # one query block per slab
        theirs = create_block_mask(layout.mask_mod(), B=layout.batch, H=None, Q_LEN=layout.length,
                                   KV_LEN=layout.length, device="cpu", BLOCK_SIZE=block_size)
        assert tuple(ours.seq_lengths) == tuple(theirs.seq_lengths) and ours.BLOCK_SIZE == theirs.BLOCK_SIZE
        for name in ("kv_num_blocks", "kv_indices", "full_kv_num_blocks", "full_kv_indices", "q_num_blocks",
                     "q_indices", "full_q_num_blocks", "full_q_indices"):
            assert torch.equal(getattr(ours, name), getattr(theirs, name)), name
        # a slab of several query blocks gives the same counts as one block at a time
        assert torch.equal(layout.block_counts(block_size, slab=10**9), layout.block_counts(block_size, slab=1))


_MEMORY_PROBE = textwrap.dedent("""
    import json, resource, sys
    import torch
    from ncm_train.repo_layout import pretraining_layout

    def peak():
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return value if sys.platform == "darwin" else value * 1024   # bytes on macOS, KiB on Linux

    levels = [1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128]   # M3: 640 codes per window
    docs = torch.zeros(1, 1536, dtype=torch.long)
    docs[0, 700:] = 1
    layout = pretraining_layout(docs, levels, 128)                # 1,536 raw + 12 x 640 codes = 9,216 positions
    mask_mod = layout.mask_mod()
    before = peak()
    if sys.argv[1] == "ours":
        layout.block_mask(128)
    else:
        from torch.nn.attention.flex_attention import create_block_mask
        create_block_mask(mask_mod, B=1, H=None, Q_LEN=layout.length, KV_LEN=layout.length, device="cpu")
    print(json.dumps({"length": layout.length, "extra": peak() - before}))
""")


def _block_mask_memory(which: str) -> dict:
    """Peak memory a fresh process adds while it builds the block mask of one ~9k-position sequence."""
    out = subprocess.run([sys.executable, "-c", _MEMORY_PROBE, which], capture_output=True, text=True, check=True,
                         timeout=300)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_block_mask_needs_no_dense_mask():
    """At ~9k positions (an M3 2k sequence is 12,288) the slab build adds well under 0.2 GB; torch's eager
    `create_block_mask` adds several times more (its dense N^2 mask and temporaries): the control that shows the
    measurement sees it."""
    ours, eager = _block_mask_memory("ours"), _block_mask_memory("eager")
    assert ours["length"] == 9216
    assert ours["extra"] < 0.12e9, ours  # measured ~0.06 GB (eager: ~0.76 GB)
    assert eager["extra"] > 2 * max(ours["extra"], 0.1e9), (ours, eager)


def test_mask_mod_clamps_indices_past_the_end():
    """FlexAttention evaluates mask_mod on lengths rounded up to its block size: indices past N must not fail, and
    read the last position."""
    layout = random_pretraining_layout(np.random.default_rng(5), batch=2, windows=2)
    mask_mod, last = layout.mask_mod(), layout.length - 1
    q = torch.tensor([0, last, last + 1, last + 300])
    kv = torch.tensor([last + 7, 0, last + 1, 3])
    b = torch.tensor([1, 0, 1, 0])
    got = mask_mod(b, torch.zeros_like(b), q, kv)
    expected = mask_mod(b, torch.zeros_like(b), q.clamp(max=last), kv.clamp(max=last))
    assert torch.equal(got, expected)
    dense = layout.dense_mask()[:, 0]
    assert got.tolist() == [bool(dense[i, min(j, last), min(k, last)]) for i, j, k in zip(b, q, kv, strict=True)]


# --- validation ------------------------------------------------------------------------------------------------------


def test_documents_must_be_contiguous_runs():
    check_contiguous_documents(torch.tensor([[3, 3, 5, 5, -1, -1], [5, 5, -1, 7, 7, -1]]))  # ids repeat across rows
    with pytest.raises(ValueError, match="row 1"):
        check_contiguous_documents(torch.tensor([[0, 0, 1, 1], [0, 1, 1, 0]]))
    with pytest.raises(ValueError, match="contiguous run"):
        build_layout(torch.tensor([[0, 0, 1, 1, 0, 0]]), torch.tensor([[2]]), LEVELS, WINDOW)
    with pytest.raises(ValueError, match="contiguous run"):  # a run interrupted by padding comes back
        check_contiguous_documents(torch.tensor([[2, 2, -1, 2]]))



def test_build_layout_refuses_bad_input():
    docs = torch.zeros(1, 20, dtype=torch.long)
    with pytest.raises(ValueError, match="ctx_end"):
        build_layout(docs, torch.tensor([[20]]), LEVELS, WINDOW)
    with pytest.raises(ValueError, match="length 1"):
        build_layout(docs, torch.tensor([[3]]), [2, 4, 16], WINDOW)
    padded = docs.clone()
    padded[0, 10:] = PAD_DOC
    with pytest.raises(ValueError, match="padding"):
        build_layout(padded, torch.tensor([[12]]), LEVELS, WINDOW)
    with pytest.raises(ValueError, match="whole windows"):
        pretraining_layout(torch.zeros(1, 20, dtype=torch.long), LEVELS, WINDOW)
