"""Random layouts and a plain-loop reference of the ncm-repo mask, for test_repo_layout.py and test_repo_model.py."""

from __future__ import annotations

import numpy as np
import torch

from conftest import LEVELS, WINDOW
from ncm_train.repo_layout import ABSENT, PAD_DOC, build_layout, pretraining_layout


def random_docs(rng: np.random.Generator, batch: int, raw_length: int, mean_doc: int) -> torch.Tensor:
    """Document ids of packed sequences: increasing within a sequence, boundaries anywhere (inside windows too, and
    now and then exactly at a window start), mean length `mean_doc`."""
    rows = []
    for _ in range(batch):
        starts = rng.random(raw_length) < 1.0 / mean_doc
        starts[0] = False
        if raw_length >= 2 * WINDOW and rng.random() < 0.5:  # a boundary exactly at a window start
            starts[WINDOW * int(rng.integers(1, raw_length // WINDOW))] = True
        rows.append(np.cumsum(starts) + int(rng.integers(0, 3)))
    return torch.as_tensor(np.stack(rows), dtype=torch.long)


def random_pretraining_layout(rng: np.random.Generator, batch: int, windows: int, variant: str = "baseline"):
    """A pretraining layout with random document boundaries (windows straddling documents among them)."""
    docs = random_docs(rng, batch, windows * WINDOW, mean_doc=int(rng.choice([6, 20, 50])))
    return pretraining_layout(docs, LEVELS, WINDOW, variant)


def random_pair_layout(rng: np.random.Generator, batch: int, raw_length: int, windows: int,
                       variant: str = "baseline"):
    """A pairs-style layout: several pairs per sequence (one document each), padding (doc -1) at the end of some
    sequences, windows with any ctx_end inside a pair (not a multiple of the window), some windows absent."""
    raw_doc = torch.full((batch, raw_length), PAD_DOC, dtype=torch.long)
    ctx_end = torch.full((batch, windows), ABSENT, dtype=torch.long)
    for b in range(batch):
        used = int(rng.integers(raw_length // 2, raw_length + 1))
        cuts = np.sort(rng.choice(np.arange(1, used), size=min(3, used - 1), replace=False))
        bounds = [0, *cuts.tolist(), used]
        for doc, (start, end) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
            raw_doc[b, start:end] = doc + 10 * b
        present = int(rng.integers(1, windows + 1))
        ctx_end[b, :present] = torch.as_tensor(rng.integers(0, used, size=present))
    return build_layout(raw_doc, ctx_end, LEVELS, WINDOW, variant)


def reference_mask(raw_doc: torch.Tensor, ctx_end: torch.Tensor, levels) -> torch.Tensor:
    """The design's mask table, by plain loops (design section 2, "Mask: one rule"):
        raw position p sees raw positions q <= p with doc(q) = doc(p);
        a code of block (ctx_end, d, k, w) sees raw positions q <= ctx_end with doc(q) = d, plus codes of its own
        (w, k) block, where d = doc(r_ctx_end).
    Returns [batch, 1, N, N] bool."""
    batch, raw_length = raw_doc.shape
    windows = ctx_end.shape[1]
    entries = []  # per position of one sequence: ("raw", p) or ("code", w, k)
    for p in range(raw_length):
        entries.append(("raw", p))
    for w in range(windows):
        for k, length in enumerate(levels[1:]):
            entries.extend(("code", w, k) for _ in range(length))
    size = len(entries)
    mask = torch.zeros(batch, 1, size, size, dtype=torch.bool)
    for b in range(batch):
        docs = raw_doc[b].tolist()
        ends = ctx_end[b].tolist()
        for qi, q in enumerate(entries):
            for ki, key in enumerate(entries):
                if q[0] == "raw":
                    ok = key[0] == "raw" and key[1] <= q[1] and docs[key[1]] == docs[q[1]]
                else:
                    end = ends[q[1]]
                    if key[0] == "raw":
                        ok = end >= 0 and key[1] <= end and docs[key[1]] == docs[end]
                    else:
                        ok = key[1:] == q[1:]
                mask[b, 0, qi, ki] = ok
    return mask


def raw_docs_of(layout) -> torch.Tensor:
    return layout.doc[:, : layout.raw_length]
