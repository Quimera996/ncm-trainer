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


def entropy_of_counts(counts) -> float:
    """Entropy, in nats, of the distribution that `counts` (how often each outcome occurred) estimates."""
    counts = np.asarray(counts, dtype=np.float64).reshape(-1)
    counts = counts[counts > 0]
    if counts.size == 0:
        raise ValueError("No counts")
    shares = counts / counts.sum()
    return float(-(shares * np.log(shares)).sum())


class LeftNeighbourCounts:
    """How often each (code to the left, code) pair occurs at one level, over the windows added so far.

    From these counts: the conditional entropy of a code given the code to its left at the same level,
    H(pairs) - H(left codes), in nats. The left codes are those of the pairs: every position of a window
    but the last. Pairs never cross a window boundary.

    The estimate is biased low on few windows. There are codebook size squared possible pairs (16.8
    million at 4,096 codes), far more than a few thousand windows show, and an entropy estimated from
    counts cannot exceed the logarithm of the number of pairs counted. So the number compares tokenizers
    measured on the same windows; it is not the entropy of the code source.

    Only pairs that occur are stored (their ids and counts, merged whenever `COMPACT_AT` new pairs have
    come in), so memory follows the number of distinct pairs seen, not the square of the codebook size.
    """

    COMPACT_AT = 1 << 22

    def __init__(self, codebook_size: int):
        self.codebook_size = int(codebook_size)
        self._ids = np.empty(0, dtype=np.int64)
        self._counts = np.empty(0, dtype=np.int64)
        self._pending: list[np.ndarray] = []
        self._pending_pairs = 0

    def add(self, codes) -> None:
        """Count the pairs of `codes`, [windows, level length] code ids of one level."""
        codes = np.asarray(codes, dtype=np.int64)
        if codes.ndim != 2:
            raise ValueError(f"codes must be [windows, level length], got shape {codes.shape}")
        if codes.size and (codes.min() < 0 or codes.max() >= self.codebook_size):
            raise ValueError(f"codes must be in 0..{self.codebook_size - 1}")
        if codes.shape[1] < 2 or codes.shape[0] == 0:
            return
        self._pending.append((codes[:, :-1] * self.codebook_size + codes[:, 1:]).reshape(-1))
        self._pending_pairs += self._pending[-1].size
        if self._pending_pairs >= self.COMPACT_AT:
            self._compact()

    def _compact(self) -> None:
        if not self._pending:
            return
        ids, counts = np.unique(np.concatenate(self._pending), return_counts=True)
        self._pending, self._pending_pairs = [], 0
        if self._ids.size:
            ids, inverse = np.unique(np.concatenate([self._ids, ids]), return_inverse=True)
            counts = np.bincount(inverse.reshape(-1), weights=np.concatenate([self._counts, counts]),
                                 minlength=ids.size).astype(np.int64)
        self._ids, self._counts = ids, counts.astype(np.int64)

    @property
    def pairs(self) -> int:
        """The number of pairs counted."""
        self._compact()
        return int(self._counts.sum())

    def conditional_entropy(self) -> float | None:
        """H(code | code to its left) in nats; None when no pair was counted (a level of one code)."""
        self._compact()
        if self._counts.size == 0:
            return None
        left = np.bincount(self._ids // self.codebook_size, weights=self._counts, minlength=self.codebook_size)
        # never below 0 in exact arithmetic; the two sums round apart by a few ulp
        return max(0.0, entropy_of_counts(self._counts) - entropy_of_counts(left))


def entropy_given_left(codes, codebook_size: int) -> float | None:
    """Conditional entropy, in nats, of a code given the code to its left, estimated from the pair counts of
    `codes` ([windows, level length] code ids of one level): H(pairs) - H(left codes). None when the level
    has one code per window. See `LeftNeighbourCounts` for the bias of the estimate."""
    counts = LeftNeighbourCounts(codebook_size)
    counts.add(codes)
    return counts.conditional_entropy()


@torch.no_grad()
def tokenizer_metrics(vqvae: torch.nn.Module, batches: Iterable[np.ndarray], per_level: bool = True,
                      ignore_token_id: int | None = None, code_entropy: bool = False) -> dict:
    """Reconstruction and codebook use of a tokenizer on fixed windows.

    Positions holding `ignore_token_id` (the pad token) are not text: they are left out of accuracy
    and cross-entropy. `positions` is the number of positions counted, `ignored_positions` the rest.

    accuracy              share of tokens recovered exactly from the full hierarchy
    cross_entropy         token cross-entropy of the full hierarchy
    accuracy_by_level     the same accuracy when only levels 1..k are decoded (cumulative)
    utilization_by_level  share of each level's codebook entries chosen at least once on these windows
    perplexity_by_level   perplexity of each level's code distribution, as a share of the codebook size

    With `code_entropy` (`ncm-train check`), from the code counts of these windows, pad positions included:

    code_entropy_by_level             entropy of each level's code distribution, in nats
    code_entropy_given_left_by_level  entropy of a code given the code to its left at the same level, in
                                      nats: H(pairs) - H(left codes); None for a level of one code. Biased
                                      low on few windows (`LeftNeighbourCounts`): it compares tokenizers
                                      measured on the same windows.
    """
    was_training = vqvae.training
    vqvae.eval()
    device = next(vqvae.parameters()).device
    lengths, sizes = level_lengths(vqvae), codebook_sizes(vqvae)
    correct = torch.zeros(len(lengths), dtype=torch.float64)
    counts = [torch.zeros(size, dtype=torch.float64) for size in sizes]
    neighbours = [LeftNeighbourCounts(size) for size in sizes] if code_entropy else None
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
                if neighbours is not None:
                    neighbours[level].add(flat.reshape(-1, length).numpy())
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
    if neighbours is not None:
        result["code_entropy_by_level"] = [entropy_of_counts(c.numpy()) for c in counts]
        result["code_entropy_given_left_by_level"] = [n.conditional_entropy() for n in neighbours]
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


def mismatched_indices(pairs, indices: np.ndarray) -> np.ndarray:
    """For every pair of `indices` another pair of the set whose prompt comes from a different story: the pair half
    the set away, or the first one after it from another story. Needs pairs of at least two stories."""
    stories = pairs.stories(indices)
    if len(np.unique(stories)) < 2:
        raise ValueError(f"the mismatched-prompt metric needs evaluation pairs of at least two stories; these "
                         f"{len(indices)} pair(s) are all from one (raise eval.max_windows)")
    count, others = len(indices), np.empty_like(indices)
    for position in range(count):
        other = (position + count // 2) % count
        while stories[other] == stories[position]:
            other = (other + 1) % count
        others[position] = indices[other]
    return others


def prompt_length_buckets(width: int) -> list[tuple[int, int]]:
    """The prompt-length buckets of the short-prompt metrics, (first, last) tokens: 1-15, 16-31, 32-63, 64-95 and
    96 up to `width` - 1 (those below `width`)."""
    edges = sorted({1, *(edge for edge in (16, 32, 64, 96) if edge < width), width})
    return [(low, high - 1) for low, high in zip(edges, edges[1:], strict=False)]


@torch.no_grad()
def _pair_sums(vqvae: torch.nn.Module, model: torch.nn.Module, pairs, indices: np.ndarray, eos_token_id: int,
               precision: Precision, batch_size: int, codes=None, pad_token_id: int | None = None) -> dict:
    """The sums behind `continuation_metrics` over the pairs `indices`: per predicted position the cross-entropy
    (`loss`), the hits and the cross-entropy under a mismatched prompt (`mismatched_indices`), and every pair's total
    cross-entropy (`rows`). With `pad_token_id` (short prompts) the prompt positions holding it are masked, as
    upstream's generation masks them (`forward(x, prefix_pad_mask=...)`)."""
    from ncm_train.conditioning import predicted_lengths

    device = next(model.parameters()).device
    others = mismatched_indices(pairs, indices)
    sums = {name: torch.zeros(sum(predicted_lengths(vqvae, model)), dtype=torch.float64)
            for name in ("loss", "hits", "mismatched")}
    rows = []
    for start in range(0, len(indices), batch_size):
        part = indices[start : start + batch_size]
        values = codes.get(part) if codes is not None else pairs.get(part)
        values = torch.from_numpy(np.asarray(values, dtype=np.int64)).to(device)
        for prompt_indices, name in ((part, "loss"), (others[start : start + batch_size], "mismatched")):
            prompts = torch.from_numpy(pairs.prompts(prompt_indices)).to(device)
            if codes is not None:
                inputs, targets = generator_inputs_from_codes(vqvae, model, values, eos_token_id, prompts=prompts)
            else:
                inputs, targets = generator_inputs(vqvae, model, values, eos_token_id, prompts=prompts)
            with precision.autocast():
                if pad_token_id is None:
                    logits = model(inputs)
                else:
                    logits = model(inputs, prefix_pad_mask=prompts == pad_token_id)
            per_position = per_position_cross_entropy(logits, targets)
            sums[name] += per_position.sum(dim=0).cpu().double()
            if name == "loss":
                sums["hits"] += (logits.argmax(dim=-1) == targets).sum(dim=0).cpu().double()
                rows.append(per_position.double().sum(dim=1).cpu())
    sums["rows"] = torch.cat(rows)
    return sums


@torch.no_grad()
def continuation_metrics(vqvae: torch.nn.Module, model: torch.nn.Module, pairs, eos_token_id: int,
                         precision: Precision, batch_size: int, max_windows: int = 0, codes=None,
                         short_windows: int | None = None, prompt_pad_token_id: int | None = None) -> dict:
    """Validation cross-entropy of a continuation model on the first `max_windows` pairs of `pairs` (`WindowPairs`;
    0 = all), with clean conditioning: the next window given its prompt. `codes`: the cached codes of the successor
    windows (a `CodesCache` over the same pairs), else they are encoded.

    cross_entropy                   mean over all predicted code positions, the first level included
    cross_entropy_by_level          mean within each level (levels 1..K)
    accuracy_by_level               share of codes whose most likely prediction is the true code
    cross_entropy_after_first       mean over levels 2..K: the positions an unconditional generator predicts. Not
                                    comparable with an unconditional run's `valid_cross_entropy`: these windows are
                                    later windows of stories, most of them padded story ends, not story starts.
                                    `ncm-train continue-eval --baseline` scores both models on the same windows.
    mismatched_cross_entropy        `cross_entropy` with every successor given the prompt of a pair of another story
                                    (about half the set away): how much the model uses its prompt (equal = not at all)

    These are measured on full prompts. With `short_windows` (not None; 0 = all) the same metrics of the first
    `short_windows` short pairs (`WindowPairs.short_evaluation_indices`: a file's first tokens as the prompt, padded
    and masked) follow with the prefix `short_` (`short_windows` their count), and the short pairs' cross-entropy by
    prompt length (`prompt_length_buckets`): `short_cross_entropy_by_prompt_length` and
    `short_windows_by_prompt_length`, keyed "first-last" tokens (empty buckets left out).

    `prompt_pad_token_id`: the prompts of the main set are padded with it and masked (pairs from files,
    `ncm_train.pairs.PromptPairs`, whose prompts have the data's own lengths). Pairs with kinds (`pairs.kinds`) add
    `cross_entropy_by_kind` and `windows_by_kind`, keyed by kind name (`ncm_train.pairs.KINDS`; absent kinds left
    out)."""
    from ncm_train.conditioning import predicted_lengths

    was_training = model.training
    model.eval()
    lengths = predicted_lengths(vqvae, model)
    first = level_lengths(vqvae)[0] if model.predict_level0 else 0
    indices = pairs.evaluation_indices(max_windows)
    if len(indices) == 0:
        raise ValueError("No evaluation windows")
    sums = _pair_sums(vqvae, model, pairs, indices, eos_token_id, precision, batch_size, codes,
                      pad_token_id=prompt_pad_token_id)
    count = len(indices)
    per_position = sums["loss"] / count
    result = {
        "windows": count,
        "cross_entropy": float(per_position.mean()),
        "cross_entropy_by_level": per_level_mean(per_position, lengths),
        "accuracy_by_level": per_level_mean(sums["hits"] / count, lengths),
        "cross_entropy_after_first": float(per_position[first:].mean()),
        "mismatched_cross_entropy": float((sums["mismatched"] / count).mean()),
        "predicted_level_lengths": lengths,
    }
    if hasattr(pairs, "kinds"):
        from ncm_train.pairs import KINDS

        kinds = torch.from_numpy(pairs.kinds(indices))
        result["cross_entropy_by_kind"], result["windows_by_kind"] = {}, {}
        for number, name in enumerate(KINDS):
            inside = kinds == number
            if inside.any():
                result["cross_entropy_by_kind"][name] = float(sums["rows"][inside].sum()
                                                              / (int(inside.sum()) * sum(lengths)))
                result["windows_by_kind"][name] = int(inside.sum())
    if short_windows is not None:
        short = pairs.short_evaluation_indices(short_windows)
        if len(short) == 0:
            raise ValueError("No short evaluation pairs (continuation.short_prompt_fraction / min_prompt_tokens)")
        sums = _pair_sums(vqvae, model, pairs, short, eos_token_id, precision, batch_size, codes,
                          pad_token_id=pairs.short_prompts.pad_token_id)
        count = len(short)
        per_position = sums["loss"] / count
        prompt_lengths = pairs.prompt_lengths(short)
        by_length, windows_by_length = {}, {}
        for low, high in prompt_length_buckets(pairs.spec.length * pairs.prompt_windows):
            inside = torch.from_numpy((prompt_lengths >= low) & (prompt_lengths <= high))
            if inside.any():
                label = f"{low}-{high}"
                by_length[label] = float(sums["rows"][inside].sum() / (int(inside.sum()) * sum(lengths)))
                windows_by_length[label] = int(inside.sum())
        result.update({
            "short_windows": count,
            "short_cross_entropy": float(per_position.mean()),
            "short_cross_entropy_by_level": per_level_mean(per_position, lengths),
            "short_accuracy_by_level": per_level_mean(sums["hits"] / count, lengths),
            "short_cross_entropy_after_first": float(per_position[first:].mean()),
            "short_mismatched_cross_entropy": float((sums["mismatched"] / count).mean()),
            "short_cross_entropy_by_prompt_length": by_length,
            "short_windows_by_prompt_length": windows_by_length,
        })
    model.train(was_training)
    return result
