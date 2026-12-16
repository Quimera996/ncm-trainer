"""Conditioning corruption for generator training (paper section 3.4 and appendix F.3).

A fraction of the codes the generator is conditioned on is replaced by codes drawn uniformly from the
same level's codebook. The targets stay clean, so the caller keeps the original tensor as labels.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def corruption_rates(num_levels: int, start: float, end: float) -> list[float]:
    """Replacement probability of each conditioning level: a straight line from `start` to `end`.

    Only levels 1..K-1 condition a prediction (the finest level is never an input), so `num_levels`
    is K-1 and the list has one rate per conditioning level, coarse to fine.
    """
    for name, value in (("start", start), ("end", end)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"corruption.{name} must be in [0, 1], got {value}")
    if num_levels == 1:
        return [float(start)]
    return [start + (end - start) * i / (num_levels - 1) for i in range(num_levels)]


def corruption_replacements(level_lengths: Sequence[int], codebook_sizes: Sequence[int], rates: Sequence[float],
                            generator: torch.Generator, batch: int,
                            rows: tuple[int, int] | None = None) -> torch.Tensor:
    """The random draws of `corrupt_codes`, on the CPU: an int64 tensor [batch, sum of the conditioning levels'
    lengths] holding the code that replaces each conditioning code, or -1 where the code is kept.

    The draws depend on nothing but `generator` and the arguments (per conditioning level with a rate above 0,
    in order: a uniform number per code, then a random code per code, for all `total` rows of `rows`), so they can
    be made ahead of the batch they corrupt (`train.prefetch_batches`). `rows`: see `corrupt_codes`."""
    if len(rates) != len(level_lengths) - 1:
        raise ValueError(f"Need {len(level_lengths) - 1} rates (one per conditioning level), got {len(rates)}")
    if generator is None and any(rate > 0.0 for rate in rates):
        raise ValueError("corruption needs its own generator (or replacements drawn ahead): torch's global one would "
                         "make the draws depend on everything else that draws from it")
    first, total = (0, batch) if rows is None else (int(rows[0]), int(rows[1]))
    if first < 0 or first + batch > total:
        raise ValueError(f"rows {first}..{first + batch - 1} are not inside a micro-batch of {total}")
    mine = slice(first, first + batch)
    replacements = torch.full((batch, sum(int(n) for n in level_lengths[:-1])), -1, dtype=torch.int64)
    offset = 0
    for length, size, rate in zip(level_lengths[:-1], codebook_sizes[:-1], rates, strict=True):
        if rate > 0.0:
            replace = torch.rand(total, length, generator=generator)[mine] < rate
            random_codes = torch.randint(0, int(size), (total, length), generator=generator)[mine]
            replacements[:, offset : offset + length] = torch.where(replace, random_codes, -1)
        offset += length
    return replacements


def apply_replacements(codes: torch.Tensor, replacements: torch.Tensor, level_lengths: Sequence[int]) -> torch.Tensor:
    """A copy of `codes` with the conditioning codes replaced where `replacements` (from `corruption_replacements`,
    on the device of `codes`) holds a code; the finest level and the kept codes are untouched. Both widths are
    checked against `level_lengths`: the codes hold every level, the replacements every level but the finest."""
    width, total = sum(int(n) for n in level_lengths[:-1]), sum(int(n) for n in level_lengths)
    if codes.dim() != 2 or codes.shape[1] != total:
        raise ValueError(f"codes of shape {tuple(codes.shape)} do not hold levels {list(level_lengths)} "
                         f"({total} codes per window)")
    if replacements.shape != (codes.shape[0], width):
        raise ValueError(f"replacements of shape {tuple(replacements.shape)} do not fit {codes.shape[0]} windows of "
                         f"levels {list(level_lengths)}: expected ({codes.shape[0]}, {width}), the conditioning levels")
    corrupted = codes.clone()
    corrupted[:, :width] = torch.where(replacements >= 0, replacements, codes[:, :width])
    return corrupted


def corrupt_codes(codes: torch.Tensor, level_lengths: Sequence[int], codebook_sizes: Sequence[int],
                  rates: Sequence[float], generator: torch.Generator | None,
                  rows: tuple[int, int] | None = None, replacements: torch.Tensor | None = None) -> torch.Tensor:
    """Return a copy of `codes` with conditioning codes replaced at each level's rate.

    `codes` is [batch, sum(level_lengths)] on any device; the random numbers come from the CPU
    `generator`, so the result is the same on every device. The finest level is returned untouched.

    `rows` = (first, total): `codes` are rows first .. first + batch - 1 of a micro-batch of `total`
    windows split over several processes. The random numbers are drawn for all `total` rows and these
    rows are taken, so every process corrupts its windows as one process corrupts the whole micro-batch.

    `replacements`: the draws made ahead by `corruption_replacements` (the same arguments, the same generator), on
    the device of `codes`; then `generator` is not used."""
    if replacements is None:
        replacements = corruption_replacements(level_lengths, codebook_sizes, rates, generator, codes.shape[0], rows)
        replacements = replacements.to(codes.device)
    return apply_replacements(codes, replacements, level_lengths)
