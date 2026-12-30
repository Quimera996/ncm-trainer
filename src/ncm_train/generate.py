"""`ncm-train generate`: sample text from a checkpoint directory in the official layout.

The sampling is upstream's own: its settings loader (`utils.sample_generation.load_generation_config`), its
inference class (`utils.generation.Generator`: loading, the prefix, the KV cache, decoding the latent to tokens
and text) and its sample loop (`generate_samples`: seeding, the first level drawn from the stored unigram
`inference.level0_unigram`, batching, the record of each sample). With default settings this command therefore
samples what upstream `generate.py` samples for the same checkpoint, settings and seed.

One setting is added: a temperature per level (1-based levels 2..K, the levels the generator predicts). A level
without one uses the global temperature. Temperature 0 takes the most likely code at that level (argmax), as
upstream does for a global temperature of 0; top-k and top-p then do not apply to that level. It is applied by
wrapping, on the loaded model instance only, upstream's `_sample_level`, which `NextConceptTransformer.generate`
calls once per predicted level, coarse to fine: the wrapper passes that level's temperature in place of the
global one and changes nothing else.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import math
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from ncm_train.upstream import use_upstream

GENERATION_FILE = "generation.yaml"
# upstream generate.py: `torch.set_num_threads(4)` before it loads the model
UPSTREAM_THREADS = 4
PRECISIONS = ("auto", "bf16", "fp32")


def parse_level_temperatures(texts: Sequence[str] | None) -> dict[int, float]:
    """`["9:0,10:0", "11:0.5"]` -> `{9: 0.0, 10: 0.0, 11: 0.5}`: 1-based levels and their temperatures.

    Each text is a comma-separated list of LEVEL:TEMPERATURE. A temperature must be finite and >= 0; a level may
    be given once. Whether a level exists is checked against the model (`check_levels`)."""
    temperatures: dict[int, float] = {}
    for text in texts or []:
        for part in text.split(","):
            level_text, colon, value_text = part.strip().partition(":")
            try:
                if not colon:
                    raise ValueError
                level, value = int(level_text), float(value_text)
            except ValueError:
                raise ValueError(f"level temperature {part.strip()!r} is not LEVEL:TEMPERATURE "
                                 f"(e.g. 9:0,10:0,11:0,12:0)") from None
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"level {level}: temperature must be finite and >= 0, got {value_text.strip()}")
            if level in temperatures:
                raise ValueError(f"level {level} is given more than once")
            temperatures[level] = value
    return temperatures


def check_levels(temperatures: dict[int, float], num_levels: int) -> None:
    """Refuse levels the generator does not predict: level 1 comes from the stored unigram, levels 2..K from
    the generator."""
    for level in sorted(temperatures):
        if level == 1:
            raise ValueError("level 1 is drawn from the stored unigram (inference.level0_unigram), not by the "
                             "generator: it has no temperature. Levels 2.."
                             f"{num_levels} can be given")
        if not 2 <= level <= num_levels:
            raise ValueError(f"level {level} does not exist: the generator predicts levels 2..{num_levels}")


def refuse_bypassing_settings(settings) -> None:
    """Refuse per-level temperatures with settings under which the sampled codes are not what is decoded.

    With `soft_decisions` upstream's `generate()` feeds the next level, and the final latent that is decoded,
    from the probability-weighted codebook mixture (`_soft_code_embedding` of the logits), not from the codes
    `_sample_level` picks: a per-level temperature would change nothing and the record would claim it did.
    The other sampling settings go through `_sample_level` (`cfg_scale`: guided logits inside it) or act on
    the decoded tokens (`frequency_penalty`, `frequency_deficit`, `adjacency_penalty`), and
    `soft_temperature` only matters with soft decisions."""
    if bool(settings.get("soft_decisions", False)):
        raise ValueError("--level-temperature does not apply with generation.soft_decisions: true (the next "
                         "level and the decoded latent are then built from the soft code mixture, not from the "
                         "sampled codes). Turn soft decisions off, or leave out the per-level temperatures")


@contextlib.contextmanager
def per_level_temperatures(model: torch.nn.Module, temperatures: dict[int, float]):
    """Within the block, `model.generate` samples level L at `temperatures[L]` (1-based) instead of its
    `temperature` argument; levels not named keep it. Only this model instance is changed, and only until the
    block ends. With no temperatures nothing is changed.

    `generate` must be given the first level's codes (`idx`, as the unconditional sampler does with the
    unigram draw): it then calls `_sample_level` exactly once per predicted level, in level order, and the
    wrapper counts the calls to know the level. Each call is checked against the level's length, and the
    number of calls against the number of levels.
    """
    if not temperatures:
        yield
        return
    lengths = [int(n) for n in model.levels]
    check_levels(temperatures, len(lengths))
    original_generate, original_sample = model.generate, model._sample_level
    state = {"level": None}

    def sample_level(logits, temperature, top_k, top_p):
        level = state["level"]
        if level is None or level > len(lengths) or logits.shape[-2] != lengths[level - 1]:
            raise RuntimeError(
                f"per-level temperatures: unexpected sampling call (level {level}, {logits.shape[-2]} positions; "
                f"level lengths {lengths}). Upstream's generate() no longer samples one level per call?")
        state["level"] = level + 1
        return original_sample(logits, temperatures.get(level, temperature), top_k, top_p)

    def generate(idx, prefix_tokens, *args, **kwargs):
        if idx is None:
            raise ValueError("per-level temperatures need the first level's codes (drawn from the unigram)")
        state["level"] = 2
        try:
            result = original_generate(idx, prefix_tokens, *args, **kwargs)
            if state["level"] != len(lengths) + 1:
                raise RuntimeError(f"per-level temperatures: generate() sampled levels 2..{state['level'] - 1}, "
                                   f"expected 2..{len(lengths)}")
        finally:
            state["level"] = None
        return result

    saved = {name: model.__dict__.get(name) for name in ("generate", "_sample_level")}
    model.generate, model._sample_level = generate, sample_level
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                del model.__dict__[name]
            else:
                model.__dict__[name] = value


@dataclass
class Settings:
    """What `generate` samples with, after the config, the options and the device are resolved."""

    checkpoint_dir: Path
    config_path: Path
    task: str
    samples: int
    batch_size: int
    seed: int
    temperature: float
    top_k: int
    top_p: float
    level_temperatures: dict[int, float]
    device: str
    precision: str

    def describe(self) -> str:
        levels = ", ".join(f"{level}:{value:g}" for level, value in sorted(self.level_temperatures.items()))
        return (f"[generate] {self.samples} sample(s) of {self.task} from {self.checkpoint_dir} (settings: "
                f"{self.config_path}); device {self.device}, precision {self.precision}, seed {self.seed}, "
                f"batch {self.batch_size}; temperature {self.temperature:g}, top-k {self.top_k}, "
                f"top-p {self.top_p:g}; per-level temperatures: {levels or 'none'}")


def _device_name(device: str) -> str | None:
    """The NCM_DEVICE value for upstream's loader; None for `auto` (upstream's own choice: $NCM_DEVICE, else
    CUDA, then MPS, then CPU)."""
    if device == "auto":
        return None
    try:
        kind = torch.device(device).type
    except RuntimeError as error:
        raise ValueError(f"unknown device {device!r}") from error
    if kind == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda: no CUDA device available")
    if kind == "mps" and not torch.backends.mps.is_available():
        raise ValueError("--device mps: MPS is not available")
    return device


@contextlib.contextmanager
def _upstream_device(name: str | None):
    """Upstream's loader takes its device from $NCM_DEVICE; set it for the block only."""
    if name is None:
        yield
        return
    before = os.environ.get("NCM_DEVICE")
    os.environ["NCM_DEVICE"] = name
    try:
        yield
    finally:
        if before is None:
            del os.environ["NCM_DEVICE"]
        else:
            os.environ["NCM_DEVICE"] = before


def _effective_precision(precision: str, device: torch.device) -> str:
    """Upstream inference autocasts to BF16 on CUDA only (`--precision bf16`, its default) and runs FP32
    elsewhere. `auto` is that default; the name returned is what actually runs."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r} (upstream inference has no "
                         f"FP16 path)")
    return "bf16" if precision in ("auto", "bf16") and device.type == "cuda" else "fp32"


def generate(checkpoint_dir: str | Path, *, config: str | Path | None = None, samples: int | None = None,
             batch_size: int | None = None, seed: int | None = None, temperature: float | None = None,
             top_k: int | None = None, top_p: float | None = None,
             level_temperatures: dict[int, float] | None = None, device: str = "auto", precision: str = "auto",
             kv_cache: bool = True, compile: bool = True, resize_matmul: bool = True, cuda_graphs: bool = True,
             upstream_path: str | None = None, quiet_load: bool = True) -> tuple[Settings, Iterator[dict]]:
    """Load a checkpoint directory with upstream's loader and return the settings and the samples (one record
    per sample, upstream's format, produced lazily).

    `config` is a generation config in upstream's format (model_config, samples, batch_size, seed,
    generation); by default `<checkpoint_dir>/generation.yaml`, which `ncm-train export` writes. Its
    `checkpoint_dir` is ignored: `checkpoint_dir` is used. The other arguments override the config, as
    upstream `generate.py`'s options do. The speed switches are upstream's (`add_speed_args`) with its
    defaults; `compile` and `cuda_graphs` act on CUDA only.
    """
    use_upstream(upstream_path)
    from utils.generation import Generator
    from utils.sample_generation import generate_samples, load_generation_config

    from ncm_train.conditioning import is_continuation_model

    level_temperatures = dict(level_temperatures or {})
    from omegaconf import OmegaConf

    checkpoint_dir = Path(checkpoint_dir).expanduser().resolve()
    export_config = checkpoint_dir / "config.yaml"
    if export_config.is_file() and (OmegaConf.load(export_config).get("model") or {}).get("arch") == "ncm-repo":
        raise ValueError(f"{checkpoint_dir} holds an ncm-repo (M3) model, which needs a prompt and our own runtime: "
                         f"use `ncm-train continue --checkpoint-dir {checkpoint_dir} --prompt ...`")
    config_path = Path(config).expanduser() if config else checkpoint_dir / GENERATION_FILE
    if not config_path.is_file():
        raise FileNotFoundError(
            f"No generation config at {config_path}. `ncm-train export` writes {GENERATION_FILE} into the "
            f"checkpoint directory; otherwise pass --config, e.g. the upstream checkout's "
            f"configs/generation/tinystories.yaml")
    arguments = argparse.Namespace(
        checkpoint_dir=str(checkpoint_dir), data_dir=None, samples=samples, batch_size=batch_size, seed=seed,
        temperature=temperature, top_k=top_k, top_p=top_p, cfg=None)
    generation_config, model_config = load_generation_config(config_path, arguments)
    model_block = model_config.get("model") or {}
    window = ((model_config.get("tokenizer") or {}).get("vqvae") or {}).get("context_length", 0)
    # a continuation model by the rule `ncm-train continue` loads it with; upstream's other conditional models (XSum,
    # Sudoku: no predict_level0; WMT14: a prefix longer than one window) meet the refusals below
    if is_continuation_model(model_block.get("predict_level0", False), model_block.get("prefix_len", 1), window):
        raise ValueError(f"this checkpoint holds a continuation model (model.prefix_len "
                         f"{model_block.get('prefix_len')}, predict_level0 {model_block.get('predict_level0')}): it "
                         f"needs a prompt. Use `ncm-train continue --checkpoint-dir {checkpoint_dir} --prompt ...`")
    if model_config.get("data"):
        raise ValueError("this checkpoint's config names conditioning data (data: ...): only unconditional "
                         "sampling is supported here; use upstream generate.py")
    num_levels = len(model_config.tokenizer.vqvae.vqvae_vocab_size)
    check_levels(level_temperatures, num_levels)  # before the slow load
    if level_temperatures:
        refuse_bypassing_settings(model_config.generation)

    device_name = _device_name(device)
    with _upstream_device(device_name):
        from utils.misc import default_device

        torch_device = default_device()
        effective = _effective_precision(precision, torch_device)
        options = argparse.Namespace(precision=effective, kv_cache=kv_cache, compile=compile,
                                     resize_matmul=resize_matmul, cuda_graphs=cuda_graphs)
        messages = io.StringIO()
        with contextlib.redirect_stdout(messages) if quiet_load else contextlib.nullcontext():
            runtime = Generator(model_config, generation_config.checkpoint_dir, options)
    if runtime.initial_probabilities is None:
        raise ValueError("generation.level0_unigram is not set: the first level cannot be drawn. Only the "
                         "unconditional model with a stored unigram is supported")
    if len(runtime.model.levels) != num_levels:
        raise ValueError(f"the config names {num_levels} levels, the loaded model has {len(runtime.model.levels)}")
    if level_temperatures:
        refuse_bypassing_settings(runtime.sampling)  # what the loaded sampler actually uses
        # recorded with every sample; upstream's sampler reads its settings at load time and ignores this key
        runtime.config.generation.level_temperatures = {
            str(level): value for level, value in sorted(level_temperatures.items())}
    settings = Settings(
        checkpoint_dir=checkpoint_dir, config_path=config_path.resolve(), task=str(model_config.task),
        samples=int(generation_config.samples), batch_size=int(generation_config.batch_size),
        seed=int(generation_config.seed), temperature=float(runtime.sampling["temperature"]),
        top_k=int(runtime.sampling["top_k"]), top_p=float(runtime.sampling["top_p"]),
        level_temperatures=level_temperatures, device=str(runtime.device), precision=effective)

    def records() -> Iterator[dict]:
        threads = torch.get_num_threads()
        torch.set_num_threads(UPSTREAM_THREADS)
        try:
            with per_level_temperatures(runtime.model, level_temperatures):
                yield from generate_samples(runtime, generation_config, None)
        finally:
            torch.set_num_threads(threads)

    return settings, records()


def format_text(record: dict, number: int, width: int) -> str:
    """One sample as upstream `generate.py` prints it."""
    from utils.sample_display import format_sample

    return format_sample(record, number, width)
