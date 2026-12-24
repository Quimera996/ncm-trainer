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

Which one the released checkpoints were trained with is not stated anywhere.
"""

from __future__ import annotations

from pathlib import Path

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


# --- starting from another generator (`train.init_from`) ------------------------------------------------------------

# Model settings that may differ between `train.init_from`'s source and the new model: those that make an unconditional
# generator a continuation model (the prefix, the first level's head and the sequence length).
INIT_FROM_MAY_DIFFER = ("prefix_len", "predict_level0", "context_length")
# Parameters the new model may have that the source has not: the first level's head of a continuation model.
INIT_FROM_NEW_PREFIXES = ("lm_head_l0.",)


NOT_RECORDED = "not recorded"  # `init_record["weights"]` of an export that does not say which weights it holds


def _init_source(path: str | Path, wanted: str | None = None) \
        -> tuple[Path, dict, str | None, dict | None, str, dict | None]:
    """The weights `train.init_from` names: a generator run directory (its newest checkpoint), a training
    checkpoint, an export directory (its generator.pt) or a generator.pt. Returns the file, the model state to copy,
    the fingerprint of the tokenizer it was trained on and its model config (None when the file does not record
    them), which weights the state holds: `raw`, `ema` or `NOT_RECORDED`, and with `ema` the average's record as an
    export's `weights_ema` holds it ({decay, warmup, updates}: how much of it is still the source's initial weights;
    None when the source does not record it).

    Which weights (`wanted`, `train.init_from_weights`): None takes a training checkpoint's weight EMA (`train.ema`)
    when it holds one, as `ncm-train export` does by default, else its raw weights; an export gives what it holds.
    `ema` or `raw` take those and refuse a source that does not hold them (an export holds one kind only: export the
    run again with `--weights`). The EMA replaces the trainable parameters of the model state; buffers and the rest
    stay."""
    from ncm_train.checkpoint import latest_checkpoint, load_checkpoint
    from ncm_train.export import WEIGHTS_EMA_KEY, _ema_record
    from ncm_train.weight_ema import CHECKPOINT_KEY as EMA_STATE_KEY

    if wanted not in (None, "ema", "raw"):
        raise ValueError(f"train.init_from_weights must be ema, raw or null, got {wanted!r}")
    path = Path(path)
    if path.is_dir():
        found = latest_checkpoint(path / "checkpoints") if (path / "checkpoints").is_dir() else None
        path = found if found is not None else path / "generator.pt"
    if not path.is_file():
        raise FileNotFoundError(f"train.init_from: no generator checkpoint at {path}")
    checkpoint = load_checkpoint(path)
    if "stage" in checkpoint:  # a training checkpoint
        if checkpoint["stage"] != "generator":
            raise ValueError(f"train.init_from: {path} is a {checkpoint['stage']} checkpoint, not a generator one")
        state, average = checkpoint["model"], checkpoint["extra"].get(EMA_STATE_KEY)
        if wanted == "ema" and average is None:
            raise ValueError(f"train.init_from_weights ema: {path} holds no weight EMA (trained with "
                             f"train.ema.enabled=false); leave train.init_from_weights null for its raw weights")
        weights = "raw" if wanted == "raw" or average is None else "ema"
        if weights == "ema":
            unknown = sorted(set(average["parameters"]) - set(state))
            if unknown:
                raise ValueError(f"train.init_from: the weight EMA of {path} holds weights its model does not: "
                                 f"{', '.join(unknown[:8])}")
            state = {**state, **average["parameters"]}
        return (path, state, checkpoint["extra"].get("tokenizer_fingerprint"),
                (checkpoint.get("config") or {}).get("model"), weights,
                _ema_record(checkpoint) if weights == "ema" else None)
    if "inference" in checkpoint and "model" in checkpoint:  # an export (ours or the official one)
        inference = checkpoint["inference"]
        weights = inference.get("weights") or NOT_RECORDED
        if wanted is not None and weights == NOT_RECORDED:
            raise ValueError(f"train.init_from_weights {wanted}: the export {path} does not say which weights it "
                             f"holds (an official or older export); leave train.init_from_weights null to take it "
                             f"as it is")
        if wanted is not None and weights != wanted:
            raise ValueError(f"train.init_from_weights {wanted}: the export {path} holds {weights} weights; export "
                             f"the run with --weights {wanted}, or point train.init_from at the run")
        return path, checkpoint["model"], inference.get("tokenizer_fingerprint"), \
            (inference.get("config") or {}).get("model"), weights, \
            inference.get(WEIGHTS_EMA_KEY) if weights == "ema" else None
    raise ValueError(f"train.init_from: {path} is neither a generator training checkpoint nor a generator.pt")


@torch.no_grad()
def init_from_checkpoint(model: torch.nn.Module, path: str | Path, tokenizer_fingerprint: str,
                         model_config: dict | None = None, weights: str | None = None) -> dict:
    """Copy the parameters of another generator into a freshly built one (`train.init_from`), e.g. an unconditional
    generator into a continuation model.

    Refused unless the two are the same architecture: the source's recorded model config must equal `model_config`
    except in `INIT_FROM_MAY_DIFFER`, every parameter of either must exist in the other with the same shape, and the
    only parameters the model may have on its own are the first level's head (`new_keys`, freshly initialised). No
    buffer is copied: the model keeps its own (`own_buffers`), above all the attention mask it built from its own
    config. The source must have been trained on the same tokenizer when it records which one. A source with a
    weight EMA gives its averaged weights unless `weights` (`train.init_from_weights`) says `raw` (`_init_source`).
    The model's own weight EMA, if any, is not taken from the source: the trainer starts it afterwards from the
    weights copied here. Returns what was done (`weights`: which of the source's weights were copied, `raw`, `ema`
    or `NOT_RECORDED`; `weights_ema`: with `ema`, the average's decay, warm-up and number of updates, as an export
    records them, else None)."""
    source_path, state, fingerprint, source_config, weights, weights_ema = _init_source(path, weights)
    if fingerprint is not None and fingerprint != tokenizer_fingerprint:
        raise ValueError(f"train.init_from: {source_path} was trained on another tokenizer (fingerprint "
                         f"{fingerprint[:12]}..., this run's {tokenizer_fingerprint[:12]}...)")
    if source_config is not None and model_config is not None:
        keys = (set(source_config) | set(model_config)) - set(INIT_FROM_MAY_DIFFER)
        differ = sorted(key for key in keys if source_config.get(key) != model_config.get(key))
        if differ:
            shown = ", ".join(f"{key} {source_config.get(key)!r} -> {model_config.get(key)!r}" for key in differ)
            raise ValueError(f"train.init_from: {source_path} is another model: {shown}")
    parameters = dict(model.named_parameters())
    buffers = {name for name, _ in model.named_buffers()}
    unknown = sorted(name for name in state if name not in parameters and name not in buffers)
    if unknown:
        raise ValueError(f"train.init_from: {source_path} has weights this model does not: {', '.join(unknown[:8])}"
                         f"{' ...' if len(unknown) > 8 else ''} (another architecture)")
    missing = sorted(name for name in parameters if name not in state and not name.startswith(INIT_FROM_NEW_PREFIXES))
    if missing:
        raise ValueError(f"train.init_from: {source_path} lacks weights of this model: {', '.join(missing[:8])}"
                         f"{' ...' if len(missing) > 8 else ''} (another architecture)")
    for name, parameter in parameters.items():
        if name in state and tuple(state[name].shape) != tuple(parameter.shape):
            raise ValueError(f"train.init_from: {name} is {tuple(state[name].shape)} in {source_path}, "
                             f"{tuple(parameter.shape)} in this model")
    for name, parameter in parameters.items():
        if name in state:
            parameter.copy_(state[name].to(parameter.device, parameter.dtype))
    return {
        "path": str(source_path.resolve()),
        "weights": weights,
        "weights_ema": weights_ema,
        "tokenizer_fingerprint_recorded": fingerprint is not None,
        "model_config_recorded": source_config is not None,
        "new_keys": sorted(name for name in parameters if name not in state),
        "own_buffers": sorted(name for name in model.state_dict() if name in buffers),
    }
