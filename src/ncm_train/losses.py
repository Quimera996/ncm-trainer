"""Loss pieces for both training stages."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F


def level_weights(level_lengths: Sequence[int], alpha: float) -> list[float]:
    """Weight of one code position at each predicted level, paper eq. 10.

    w_k = l_k^(-alpha) / sum_j l_j^(1 - alpha), so the weights of all positions sum to 1:
    alpha = 0 weights every position equally, alpha = 1 weights every level equally.
    """
    total = sum(float(n) ** (1.0 - alpha) for n in level_lengths)
    return [float(n) ** (-alpha) / total for n in level_lengths]


def position_weights(level_lengths: Sequence[int], alpha: float) -> torch.Tensor:
    """`level_weights` spread over the positions: a vector of length sum(level_lengths) that sums to 1."""
    return torch.cat([
        torch.full((int(n),), w) for n, w in zip(level_lengths, level_weights(level_lengths, alpha), strict=True)
    ])


def per_position_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Cross-entropy of every position, [batch, positions], computed in FP32."""
    batch, positions, vocab = logits.shape
    flat = F.cross_entropy(logits.float().reshape(-1, vocab), targets.reshape(-1), reduction="none")
    return flat.view(batch, positions)


def generator_loss(logits: torch.Tensor, targets: torch.Tensor,
                   weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted cross-entropy over all predicted levels.

    Returns the loss and the batch-mean cross-entropy of every position (detached), from which the
    caller derives per-level numbers.
    """
    per_position = per_position_cross_entropy(logits, targets).mean(dim=0)
    return (per_position * weights.to(per_position.device)).sum(), per_position.detach()


def per_level_mean(per_position: torch.Tensor, level_lengths: Sequence[int]) -> list[float]:
    """Mean of a per-position vector within each level."""
    means, offset = [], 0
    for length in level_lengths:
        means.append(float(per_position[offset : offset + length].mean()))
        offset += length
    return means


def tokenizer_loss(logits: torch.Tensor, tokens: torch.Tensor, vq_loss: torch.Tensor,
                   ignore_token_id: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Token cross-entropy plus the quantizer's loss. Returns (total, cross-entropy).

    With `ignore_token_id` (the pad token) positions holding that token are not reconstruction
    targets: the cross-entropy is the mean over the other positions. The quantizer's loss is
    upstream's and covers every position.
    """
    cross_entropy = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), tokens.reshape(-1),
        ignore_index=-100 if ignore_token_id is None else int(ignore_token_id),
    )
    return cross_entropy + vq_loss.float(), cross_entropy.detach()


def tokenizer_loss_part(logits: torch.Tensor, tokens: torch.Tensor, vq_loss: torch.Tensor,
                        ignore_token_id: int | None, world_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """This process's part of `tokenizer_loss` when a micro-batch is split over `world_size` processes.

    The cross-entropy of the whole micro-batch is a mean over the positions counted in all processes,
    and processes hold different numbers of pad positions. So each process takes the sum over its own
    positions times `world_size`, divided by the count of all processes (one all-reduce): the mean of
    these parts over the processes, which the gradient all-reduce takes, is the whole micro-batch's
    cross-entropy. The quantizer's loss is a mean over equally many elements in every process, so the
    mean of the processes' values is the whole micro-batch's already. Returns (part, cross-entropy part).
    """
    flat_tokens = tokens.reshape(-1)
    summed = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), flat_tokens,
        ignore_index=-100 if ignore_token_id is None else int(ignore_token_id), reduction="sum",
    )
    counted = (flat_tokens != int(ignore_token_id)).sum() if ignore_token_id is not None \
        else torch.tensor(flat_tokens.numel(), device=tokens.device)
    counted = counted.to(torch.int64)
    dist.all_reduce(counted, op=dist.ReduceOp.SUM)
    cross_entropy = summed * world_size / counted.to(summed.dtype)
    return cross_entropy + vq_loss.float(), cross_entropy.detach()
