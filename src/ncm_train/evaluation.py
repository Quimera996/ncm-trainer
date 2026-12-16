"""Validation metrics, shared by the trainers and the check script.

Everything here runs the models in eval mode through upstream's public inference methods
(`encode`, `encode_z`, `decode`, `vq.z_to_idx`), so it works the same on the official checkpoint
and on ours, and never touches training state (codebook statistics, hit counters).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch

from ncm_train.conditioning import generator_inputs, generator_inputs_from_codes
from ncm_train.losses import per_level_mean, per_position_cross_entropy
from ncm_train.runtime import Precision
from ncm_train.upstream import codebook_sizes, encode_chunk_size, level_lengths


@torch.no_grad()
def tokenizer_metrics(vqvae: torch.nn.Module, batches: Iterable[np.ndarray], per_level: bool = True,
                      ignore_token_id: int | None = None) -> dict:
    """Reconstruction and codebook use of a tokenizer on fixed windows.

    Positions holding `ignore_token_id` (the pad token) are not text: they are left out of accuracy
    and cross-entropy. `positions` is the number of positions counted, `ignored_positions` the rest.

    accuracy              share of tokens recovered exactly from the full hierarchy
    cross_entropy         token cross-entropy of the full hierarchy
    accuracy_by_level     the same accuracy when only levels 1..k are decoded (cumulative)
    utilization_by_level  share of each level's codebook entries chosen at least once on these windows
    perplexity_by_level   perplexity of each level's code distribution, as a share of the codebook size
    """
    was_training = vqvae.training
    vqvae.eval()
    device = next(vqvae.parameters()).device
    lengths, sizes = level_lengths(vqvae), codebook_sizes(vqvae)
    correct = torch.zeros(len(lengths), dtype=torch.float64)
    counts = [torch.zeros(size, dtype=torch.float64) for size in sizes]
    cross_entropy, tokens_seen, ignored, windows_seen = 0.0, 0, 0, 0
    chunk = encode_chunk_size(vqvae)
    for batch in batches:
        for tokens in torch.from_numpy(batch).to(device).split(chunk):
            z = vqvae.encode_z(tokens)
            codes, z_hats = vqvae.vq.z_to_idx(z, return_zhats=True)
            counted = torch.ones_like(tokens, dtype=torch.bool) if ignore_token_id is None \
                else tokens != int(ignore_token_id)
            for level in (range(len(lengths)) if per_level else [len(lengths) - 1]):
                logits = vqvae.decoder(z_hats[level])
                correct[level] += float(((logits.argmax(dim=-1) == tokens) & counted).sum())
                if level == len(lengths) - 1:
                    cross_entropy += float((per_position_cross_entropy(logits, tokens) * counted).sum())
            offset = 0
            for level, (length, size) in enumerate(zip(lengths, sizes, strict=True)):
                flat = codes[:, offset : offset + length].reshape(-1).cpu()
                counts[level] += torch.bincount(flat, minlength=size).double()
                offset += length
            tokens_seen += int(counted.sum())
            ignored += tokens.numel() - int(counted.sum())
            windows_seen += tokens.shape[0]
    vqvae.train(was_training)
    if tokens_seen == 0:
        raise ValueError("No evaluation positions")
    utilization = [float((c > 0).double().mean()) for c in counts]
    perplexity = []
    for c in counts:
        p = c / c.sum()
        entropy = -(p[p > 0] * p[p > 0].log()).sum()
        perplexity.append(float(entropy.exp() / len(c)))
    by_level = (correct / tokens_seen).tolist()
    result = {
        "windows": windows_seen,
        "positions": tokens_seen,
        "ignored_positions": ignored,
        "accuracy": by_level[-1],
        "cross_entropy": cross_entropy / tokens_seen,
        "utilization_by_level": utilization,
        "utilization_mean": float(np.mean(utilization)),
        "perplexity_by_level": perplexity,
        "perplexity_mean": float(np.mean(perplexity)),
    }
    if per_level:
        result["accuracy_by_level"] = by_level
    return result


def stored_utilization(vqvae: torch.nn.Module) -> dict | None:
    """Share of each codebook hit during training, from the counters upstream keeps in the checkpoint."""
    hits = [getattr(vqvae.vq, f"codebook_hit_{i}", None) for i in range(len(level_lengths(vqvae)))]
    if any(h is None for h in hits):
        return None
    by_level = [float(h.float().mean()) for h in hits]
    return {"utilization_by_level": by_level, "utilization_mean": float(np.mean(by_level))}


@torch.no_grad()
def generator_metrics(vqvae: torch.nn.Module, model: torch.nn.Module, batches: Iterable[np.ndarray],
                      eos_token_id: int, precision: Precision, encoded: bool = False) -> dict:
    """Validation cross-entropy of the generator with clean conditioning.

    `batches` are token windows, or with `encoded` their codes (as a codes cache holds them).

    cross_entropy            mean over all predicted code positions (the loss with alpha = 0)
    cross_entropy_by_level   mean within each predicted level (levels 2..K)
    accuracy_by_level        share of codes whose most likely prediction is the true code
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    lengths = level_lengths(vqvae)[1:]
    positions = sum(lengths)
    loss_sum = torch.zeros(positions, dtype=torch.float64)
    hit_sum = torch.zeros(positions, dtype=torch.float64)
    windows_seen = 0
    for batch in batches:
        values = torch.from_numpy(np.asarray(batch, dtype=np.int64)).to(device)
        if encoded:
            inputs, targets = generator_inputs_from_codes(vqvae, model, values, eos_token_id)
        else:
            inputs, targets = generator_inputs(vqvae, model, values, eos_token_id)
        with precision.autocast():
            logits = model(inputs)
        loss_sum += per_position_cross_entropy(logits, targets).sum(dim=0).cpu().double()
        hit_sum += (logits.argmax(dim=-1) == targets).sum(dim=0).cpu().double()
        windows_seen += values.shape[0]
    model.train(was_training)
    if windows_seen == 0:
        raise ValueError("No evaluation windows")
    per_position = loss_sum / windows_seen
    return {
        "windows": windows_seen,
        "cross_entropy": float(per_position.mean()),
        "cross_entropy_by_level": per_level_mean(per_position, lengths),
        "accuracy_by_level": per_level_mean(hit_sum / windows_seen, lengths),
        "predicted_level_lengths": lengths,
    }
