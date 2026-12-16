"""Weight initialisation of the two models, as a config value (`train.init`).

upstream  Leave the weights as upstream's constructors make them: torch's defaults (Embedding N(0, 1),
          Linear uniform within 1/sqrt(fan_in), for weights and biases) plus the few things the
          constructors set themselves (scaled `c_proj` weights in the generator, identity or zero
          convolutions and N(0, 1) codebooks in the tokenizer). This is what the released code does
          when it builds a model, and the default for both stages.
normal    Linear and Embedding weights N(0, 0.02), Linear biases zero: the GPT-2 scheme. Upstream
          defines it as `Transformer._init_weights` but never calls it. For the generator we call
          that method and keep what the constructor set itself; the tokenizer has no such method
          upstream, so there the same rule is applied to its encoder and decoder (never to the
          codebooks or the quantizer's convolutions).

Which one the released checkpoints were trained with is not stated anywhere; docs/dev-notes.md lists the
evidence found in their weights.
"""

from __future__ import annotations

import torch

INIT_SCHEMES = ("upstream", "normal")
NORMAL_STD = 0.02


def _check(scheme: str) -> None:
    if scheme not in INIT_SCHEMES:
        raise ValueError(f"train.init must be one of {', '.join(INIT_SCHEMES)}, got {scheme!r}")


def _constructor_owned(name: str) -> bool:
    """Generator weights upstream's constructor initialises itself, after the point where a GPT-2
    style constructor would have applied the general rule."""
    return name.endswith("c_proj.weight") or name == "wpe.weight"


@torch.no_grad()
def init_generator(model: torch.nn.Module, scheme: str) -> None:
    """Initialise a freshly built upstream generator. The frozen tokenizer and the codebook copies
    in the tied heads are not parameters of the generator and stay as they are."""
    _check(scheme)
    if scheme == "upstream":
        return
    kept = {name: p.detach().clone() for name, p in model.named_parameters() if _constructor_owned(name)}
    model.apply(model._init_weights)
    for name, parameter in model.named_parameters():
        if name in kept:
            parameter.copy_(kept[name])


@torch.no_grad()
def init_tokenizer(vqvae: torch.nn.Module, scheme: str) -> None:
    """Initialise a freshly built upstream VQ-VAE."""
    _check(scheme)
    if scheme == "upstream":
        return
    for part in (vqvae.encoder, vqvae.decoder):
        for module in part.modules():
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=NORMAL_STD)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, torch.nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=NORMAL_STD)
