"""A running average of the generator's weights (`train.ema`), kept beside the weights being trained.

Not the codebook EMA of the tokenizer's quantizer (that one is upstream's and lives in the VQ-VAE).

What is averaged: the trainable floating-point parameters. Buffers are not averaged: wherever the
averaged weights are used (the evaluation during training, the export) the model keeps its own buffers.

When: once per update, after the optimizer step, whatever the number of micro-batches or processes. With
several processes the first one alone keeps the average: the weights are the same in all of them.

    average <- average + (1 - d_n) * (weights - average)        n = 1, 2, ... counts the EMA updates
    d_n = decay                                                 `train.ema.warmup: false`
    d_n = min(decay, (1 + n) / (10 + n))                        `train.ema.warmup: true`

The average starts as a copy of the initial weights. With a constant decay of 0.999 their share is
0.999^n: 37 % after 1,000 updates, 5 % after 3,000. With the warm-up the average covers about the last
n / 9 updates until `decay` takes over (at n = 8,990 for 0.999), and the initial weights are gone after
a few tens of updates.

Where: `train.ema.device: cpu` keeps the average in host memory (no GPU memory; every update copies the
parameters to the host, one parameter at a time); `model` keeps it on the model's device (one more copy
of the parameters there).
"""

from __future__ import annotations

import contextlib

import torch

DEVICES = ("cpu", "model")
CHECKPOINT_KEY = "weight_ema"  # in a generator checkpoint's `extra`, there only when the run keeps the average
WARMUP_NUMERATOR, WARMUP_DENOMINATOR = 1, 10


def decay_at(update: int, decay: float, warmup: bool) -> float:
    """The decay of EMA update `update` (1 is the first)."""
    if not warmup:
        return float(decay)
    return min(float(decay), (WARMUP_NUMERATOR + update) / (WARMUP_DENOMINATOR + update))


def averaged_parameters(model: torch.nn.Module) -> list[tuple[str, torch.nn.Parameter]]:
    """(name, parameter) of what the average covers: the trainable floating-point parameters, each once
    (a parameter two modules share has one name here, as in `named_parameters`)."""
    return [(name, parameter) for name, parameter in model.named_parameters()
            if parameter.requires_grad and parameter.is_floating_point()]


def _check_fits(model: torch.nn.Module, tensors: dict, what: str) -> None:
    """Refuse averaged weights that are not those of `model`'s parameters (names, shapes, types)."""
    expected = dict(averaged_parameters(model))
    missing, unexpected = sorted(set(expected) - set(tensors)), sorted(set(tensors) - set(expected))
    if missing or unexpected:
        shown = "; ".join(f"{label} {', '.join(names[:3])}{f' and {len(names) - 3} more' if len(names) > 3 else ''}"
                          for label, names in (("missing", missing), ("unexpected", unexpected)) if names)
        raise ValueError(f"{what} does not hold the model's trainable parameters: {shown}")
    for name, parameter in expected.items():
        tensor = tensors[name]
        if tuple(tensor.shape) != tuple(parameter.shape) or tensor.dtype != parameter.dtype:
            raise ValueError(f"{what}: {name} is {tuple(tensor.shape)} {tensor.dtype}, the model's parameter is "
                             f"{tuple(parameter.shape)} {parameter.dtype}")


class WeightEma:
    """The running average of one model's trainable parameters."""

    def __init__(self, model: torch.nn.Module, decay: float, warmup: bool = True,
                 device: torch.device | str = "cpu", state: dict | None = None):
        """Starts as a copy of the model's current weights, with no update counted; with `state` (a
        checkpoint's `state_dict`) as that average instead, which must fit the model."""
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.device = torch.device(device)
        self.updates = 0
        self.average: dict[str, torch.Tensor] = {}
        if state is not None:
            self.load_state_dict(state, model)
        else:
            self.average = {name: parameter.detach().to(self.device, copy=True)
                            for name, parameter in averaged_parameters(model)}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        """Move the average towards the model's current weights: one EMA update."""
        self.updates += 1
        weight = 1.0 - decay_at(self.updates, self.decay, self.warmup)
        for name, parameter in averaged_parameters(model):
            # one parameter at a time: at most one parameter's copy is alive beside the average
            self.average[name].lerp_(parameter.detach().to(self.device), weight)

    def state_dict(self) -> dict:
        """What a checkpoint stores: the number of updates and the averaged parameters on the CPU (the
        tensors themselves when the average lives there: write them before the next update)."""
        return {"updates": self.updates,
                "parameters": {name: tensor.detach().cpu() for name, tensor in self.average.items()}}

    def load_state_dict(self, state: dict, model: torch.nn.Module) -> None:
        """Take over a checkpoint's average; `model` is the model it must fit."""
        _check_fits(model, state["parameters"], "the checkpoint's weight EMA")
        self.updates = int(state["updates"])
        self.average = {name: state["parameters"][name].detach().to(self.device, copy=True)
                        for name, _ in averaged_parameters(model)}

    @contextlib.contextmanager
    def swapped_into(self, model: torch.nn.Module):
        """For the block, `model` holds the averaged weights; afterwards its own again, bit for bit, also
        when the block fails.

        The values are copied into the parameters in place, so the parameters stay the objects the
        optimizer and a compiled forward hold. The model's own weights wait in host memory meanwhile (the
        size of the parameters; no memory on the model's device). Nothing else of the training state is
        touched: no random number is drawn, the optimizer and the average itself are not changed."""
        parameters = averaged_parameters(model)
        own = {name: parameter.detach().to("cpu", copy=True) for name, parameter in parameters}
        try:
            with torch.no_grad():
                for name, parameter in parameters:
                    parameter.copy_(self.average[name])
            yield
        finally:
            with torch.no_grad():
                for name, parameter in parameters:
                    parameter.copy_(own[name])


def averaged_state(model: torch.nn.Module, state: dict) -> dict:
    """The state dict of `model` (already holding a checkpoint's weights and buffers) with its trainable
    parameters replaced by a checkpoint's averaged ones (`WeightEma.state_dict`): the same keys as the
    model's own state dict, buffers as they are. `model` is changed."""
    _check_fits(model, state["parameters"], "the checkpoint's weight EMA")
    with torch.no_grad():
        for name, parameter in averaged_parameters(model):
            parameter.copy_(state["parameters"][name])
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
