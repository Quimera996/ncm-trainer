"""Inputs of the generator's training forward pass, built the way upstream `generate()` builds them."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ncm_train.corruption import corrupt_codes
from ncm_train.runtime import no_autocast
from ncm_train.upstream import codebook_sizes, encode_codes, level_lengths


def require_supported(model: torch.nn.Module, conditional: bool = False) -> None:
    """We train the unconditional setup of the released checkpoints (first level drawn from the unigram, a one-token
    null prefix) and, with `conditional`, the continuation setup (a prompt of `prefix_len` tokens as the prefix, the
    first level predicted from it: upstream's `predict_level0`). Refuse the others loudly."""
    unsupported = {
        "ctx_encoder.enabled": model.use_ctx_encoder,
        "contextual_prefix": model.contextual_prefix,
        "query_level0": model.query_level0,
    }
    if not conditional:
        unsupported.update({"predict_level0": model.predict_level0, "prefix_len != 1": model.prefix_len != 1})
    active = [name for name, on in unsupported.items() if on]
    if active:
        setup = ("the unconditional model (first level drawn from the unigram, a one-token null prefix) and "
                 "continuation (continuation.enabled: a prompt prefix, model.predict_level0)") if conditional else \
            "the unconditional model only (first level drawn from the unigram, a one-token null prefix)"
        raise NotImplementedError(f"Generator training supports {setup}. Not supported: {', '.join(active)}")


def is_continuation_model(predict_level0: bool, prefix_len: int, window_length: int) -> bool:
    """A continuation model as `continuation.enabled` trains it: the first level predicted from a prompt of exactly one
    tokenizer window (`model.prefix_len` == `tokenizer.vqvae.context_length`, which training requires). Upstream's
    other conditional models are not: XSum and Sudoku have no predict_level0, WMT14 has it with a 96-token source for a
    64-token window (upstream keeps a source's first tokens, a continuation prompt keeps its last)."""
    return bool(predict_level0) and int(prefix_len) > 1 and int(prefix_len) == int(window_length)


@torch.no_grad()
def prefix_latents(vqvae: torch.nn.Module, model: torch.nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    """The prefix vectors of prefix tokens [batch, prefix_len], as upstream `generate()` makes them: with
    `raw_token_prefix` the tokenizer's token embeddings, otherwise the tokenizer's encoder output. Returns
    [batch, prefix_len, latent width] in FP32."""
    if model.raw_token_prefix:
        z_prefix = vqvae.encoder.wte(tokens)
    else:
        z_prefix = vqvae.encode_z(tokens)
    return z_prefix[:, : model.prefix_len, :].float()


@torch.no_grad()
def null_prefix(vqvae: torch.nn.Module, model: torch.nn.Module, batch: int, eos_token_id: int) -> torch.Tensor:
    """The prefix of the unconditional model: one end-of-story token, embedded as `generate()` does
    (upstream samples with `prefix_tokens = [[eos]]`). Returns [batch, 1, latent width]."""
    device = next(vqvae.parameters()).device
    tokens = torch.full((batch, model.prefix_len), int(eos_token_id), dtype=torch.long, device=device)
    return prefix_latents(vqvae, model, tokens)


@torch.no_grad()
def prompt_prefix(vqvae: torch.nn.Module, model: torch.nn.Module, prompts: torch.Tensor) -> torch.Tensor:
    """The prefix of a continuation model: the prompt's tokens [batch, prefix_len] (the window before), embedded
    as `generate()` embeds `prefix_tokens`. Returns [batch, prefix_len, latent width]."""
    if prompts.dim() != 2 or prompts.shape[1] != int(model.prefix_len):
        raise ValueError(f"prompts must be [batch, {int(model.prefix_len)}] tokens (model.prefix_len), "
                         f"got {tuple(prompts.shape)}")
    return prefix_latents(vqvae, model, prompts)


@torch.no_grad()
def inputs_from_codes(vqvae: torch.nn.Module, model: torch.nn.Module, conditioning: torch.Tensor,
                      eos_token_id: int, prompts: torch.Tensor | None = None) -> torch.Tensor:
    """The generator's input for given conditioning codes: the prefix (the null prefix, or with `prompts` the
    prompt's tokens), then for every predicted level the cumulative reconstruction of the levels before it,
    resized to that level's length."""
    with no_autocast(conditioning.device.type):
        level_inputs = vqvae.vq.idx_to_ncm_input(conditioning)
        if prompts is None:
            prefix = null_prefix(vqvae, model, conditioning.shape[0], eos_token_id)
        else:
            prefix = prompt_prefix(vqvae, model, prompts)
    return torch.cat([prefix, level_inputs.float()], dim=1)


def target_codes(vqvae: torch.nn.Module, model: torch.nn.Module, codes: torch.Tensor) -> torch.Tensor:
    """The codes the generator predicts: levels 2..K, and with `predict_level0` (continuation) all levels."""
    return codes if model.predict_level0 else codes[:, level_lengths(vqvae)[0]:]


def predicted_lengths(vqvae: torch.nn.Module, model: torch.nn.Module) -> list[int]:
    """The lengths of the levels the generator predicts, in the order of its logits."""
    lengths = level_lengths(vqvae)
    return lengths if model.predict_level0 else lengths[1:]


@torch.no_grad()
def generator_inputs(vqvae: torch.nn.Module, model: torch.nn.Module, tokens: torch.Tensor, eos_token_id: int,
                     rates: Sequence[float] | None = None, generator: torch.Generator | None = None,
                     rows: tuple[int, int] | None = None, replacements: torch.Tensor | None = None,
                     prompts: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn a batch of token windows into the generator's input and its targets.

    tokens -> frozen tokenizer codes -> (optionally) corrupted conditioning codes -> generator input.
    The targets are the clean codes of levels 2..K (with `predict_level0`: of all levels). Runs in FP32, outside
    autocast. `rows`: see `corrupt_codes` (a process's part of a micro-batch split over several processes);
    `replacements`: the corruption drawn ahead (`corruption_replacements`), used instead of drawing from
    `generator`; `prompts`: the prompt tokens of a continuation model (the prefix), None for the null prefix.
    """
    with no_autocast(tokens.device.type):
        codes = encode_codes(vqvae, tokens)
    return generator_inputs_from_codes(vqvae, model, codes, eos_token_id, rates, generator, rows, replacements,
                                       prompts=prompts)


@torch.no_grad()
def generator_inputs_from_codes(vqvae: torch.nn.Module, model: torch.nn.Module, codes: torch.Tensor,
                                eos_token_id: int, rates: Sequence[float] | None = None,
                                generator: torch.Generator | None = None, rows: tuple[int, int] | None = None,
                                replacements: torch.Tensor | None = None,
                                prompts: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """`generator_inputs` for windows already encoded by the frozen tokenizer (int64 codes of all
    levels, [batch, sum of level lengths]), e.g. read from a codes cache."""
    lengths = level_lengths(vqvae)
    conditioning = codes
    if rates is not None and any(rate > 0.0 for rate in rates):
        conditioning = corrupt_codes(codes, lengths, codebook_sizes(vqvae), rates, generator, rows, replacements)
    return inputs_from_codes(vqvae, model, conditioning, eos_token_id, prompts), target_codes(vqvae, model, codes)
