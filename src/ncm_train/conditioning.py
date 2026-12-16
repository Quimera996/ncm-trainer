"""Inputs of the generator's training forward pass, built the way upstream `generate()` builds them."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ncm_train.corruption import corrupt_codes
from ncm_train.runtime import no_autocast
from ncm_train.upstream import codebook_sizes, encode_codes, level_lengths


def require_supported(model: torch.nn.Module) -> None:
    """We train the unconditional setup of the released checkpoints; refuse the others loudly."""
    unsupported = {
        "ctx_encoder.enabled": model.use_ctx_encoder,
        "contextual_prefix": model.contextual_prefix,
        "query_level0": model.query_level0,
        "predict_level0": model.predict_level0,
        "prefix_len != 1": model.prefix_len != 1,
    }
    active = [name for name, on in unsupported.items() if on]
    if active:
        raise NotImplementedError(
            f"Generator training supports the unconditional model only (first level drawn from the "
            f"unigram, a one-token null prefix). Not supported: {', '.join(active)}"
        )


@torch.no_grad()
def null_prefix(vqvae: torch.nn.Module, model: torch.nn.Module, batch: int, eos_token_id: int) -> torch.Tensor:
    """The prefix of the unconditional model: one end-of-story token, embedded as `generate()` does.

    Upstream samples with `prefix_tokens = [[eos]]`; with `raw_token_prefix` the prefix vector is the
    tokenizer's token embedding of it, otherwise the encoder output. Returns [batch, 1, latent width].
    """
    device = next(vqvae.parameters()).device
    tokens = torch.full((batch, model.prefix_len), int(eos_token_id), dtype=torch.long, device=device)
    if model.raw_token_prefix:
        z_prefix = vqvae.encoder.wte(tokens)
    else:
        z_prefix = vqvae.encode_z(tokens)
    return z_prefix[:, : model.prefix_len, :].float()


@torch.no_grad()
def inputs_from_codes(vqvae: torch.nn.Module, model: torch.nn.Module, conditioning: torch.Tensor,
                      eos_token_id: int) -> torch.Tensor:
    """The generator's input for given conditioning codes: the null prefix, then for every predicted
    level the cumulative reconstruction of the levels before it, resized to that level's length."""
    with no_autocast(conditioning.device.type):
        level_inputs = vqvae.vq.idx_to_ncm_input(conditioning)
        prefix = null_prefix(vqvae, model, conditioning.shape[0], eos_token_id)
    return torch.cat([prefix, level_inputs.float()], dim=1)


@torch.no_grad()
def generator_inputs(vqvae: torch.nn.Module, model: torch.nn.Module, tokens: torch.Tensor, eos_token_id: int,
                     rates: Sequence[float] | None = None, generator: torch.Generator | None = None,
                     rows: tuple[int, int] | None = None, replacements: torch.Tensor | None = None,
                     ) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn a batch of token windows into the generator's input and its targets.

    tokens -> frozen tokenizer codes -> (optionally) corrupted conditioning codes -> generator input.
    The targets are the clean codes of levels 2..K. Runs in FP32, outside autocast. `rows`: see
    `corrupt_codes` (a process's part of a micro-batch split over several processes); `replacements`: the
    corruption drawn ahead (`corruption_replacements`), used instead of drawing from `generator`.
    """
    with no_autocast(tokens.device.type):
        codes = encode_codes(vqvae, tokens)
    return generator_inputs_from_codes(vqvae, model, codes, eos_token_id, rates, generator, rows, replacements)


@torch.no_grad()
def generator_inputs_from_codes(vqvae: torch.nn.Module, model: torch.nn.Module, codes: torch.Tensor,
                                eos_token_id: int, rates: Sequence[float] | None = None,
                                generator: torch.Generator | None = None, rows: tuple[int, int] | None = None,
                                replacements: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """`generator_inputs` for windows already encoded by the frozen tokenizer (int64 codes of all
    levels, [batch, sum of level lengths]), e.g. read from a codes cache."""
    lengths = level_lengths(vqvae)
    conditioning = codes
    if rates is not None and any(rate > 0.0 for rate in rates):
        conditioning = corrupt_codes(codes, lengths, codebook_sizes(vqvae), rates, generator, rows, replacements)
    return inputs_from_codes(vqvae, model, conditioning, eos_token_id), codes[:, lengths[0]:]
