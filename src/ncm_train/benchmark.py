"""`ncm-train benchmark`: short training sessions that compare speed options on one machine.

Each variant is a list of config overrides (for example `train.compile=true` or `data.codes_dir=DIR`).
A variant trains `warmup + steps + profile_steps` updates of the config's model on its data, with one
micro-batch per update (the global batch is set to the physical batch), no checkpoints, no evaluation,
no training log, in a scratch run directory that is removed afterwards. Reported per variant:

- windows/s: the median over the `steps` timed updates after the warm-up (one device synchronisation
  per update, at its start: the trainer already waits for the device once per update);
- peak memory over the timed and profiled updates: CUDA's peak allocation (its statistics are reset at the
  first timed update); on MPS the driver's allocation sampled once per update; none on CPU. The peak of
  the set-up before it (model build, unigram, k-means init, warm-up and compile) is reported separately;
- a time breakdown over the last `profile_steps` updates: the parts of an update are wrapped with timers
  that synchronise the device before and after (which slows those updates a little, so they are not
  counted in windows/s). Parts that do not run in a stage (the generator's encode, say) are left out. "loss" is
  the loss after the forward (with `train.loss_chunk_windows` the generator's heads too).

With `train.compile` also what the compiler did during the variant (from dynamo's counters, which are
cleared when the variant starts): graph breaks met while compiling (each one splits a function into
graphs, with the Python between them run eagerly), recompiles (a function compiled again for new guards,
e.g. another shape), eager frames (functions whose compile failed on code dynamo does not support, which then
run eagerly: a graph break inside a loop, a generator, the recompile limit; a function dynamo skips because
it has no tensor operations to compile counts as compiled, as in dynamo's own frame counters) and, among
those, recompile-limit hits (a function that reached `torch._dynamo.config.recompile_limit`, see
`train.compile_cache_limit`). Dynamo's limits are put back after each variant, so a variant's
`train.compile_cache_limit` does not carry over to the next; so is `torch.backends.cudnn.benchmark`, which
`train.cudnn_benchmark` sets process-wide.

With `check_grads` (`--check-grads`), every compiled variant that ran is followed by a gradient check
(`check_gradients`): one update of two micro-batches, from the same weights, buffers and batch, eagerly and
through the compiled model (after three compiled runs of the same update, so CUDA graphs, in the modes that
record them, are replaying by then), comparing the loss of each micro-batch and every parameter's
accumulated gradient before clipping. Dropout is switched off for the check (the model block's dropout
settings set to 0) and inductor draws any other random numbers through eager's generator
(`torch._inductor.config.fallback_random`), so randomness does not make the two differ. The eager side is the
model's own forward and loss (`Trainer.eager_reference`: default attention, the plain loss), so a compiled
generator variant with level attention, FlexAttention or the chunked loss is compared with the default path. The
check runs with the training loop's process-wide settings (`Trainer.training_settings`: `train.cudnn_benchmark`).
The check builds a trainer of its own, so the timed run is not affected by it.

The wrappers are installed for one variant and removed afterwards, also when it fails. A variant that
fails (out of memory, a compile error) is reported with its error and the others still run. Config
errors, and a `data.codes_dir` whose training codes do not fit a variant, are reported before anything runs.
"""

from __future__ import annotations

import contextlib
import copy
import gc
import importlib
import json
import math
import re
import shlex
import shutil
import statistics
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import torch

# Parts of an update, in the order of the table. Names that start with two spaces are parts of the
# model forward above them and are not added up again.
PARTS = ("data", "encode", "corrupt", "level inputs", "forward", "  encoder", "  quantizer", "  decoder", "loss",
         "backward", "grad clip", "optimizer", "weight ema")

_FORCED = ("log.every_steps=0", "eval.every_steps=0", "checkpoint.every_steps=0", "checkpoint.every_minutes=0",
           "train.time_limit_minutes=null", "train.deadline_unix=null")


@dataclass
class Variant:
    name: str
    overrides: list[str] = field(default_factory=list)


def parse_variant(text: str) -> Variant:
    """`"NAME: key=value key=value"` (the name ends at the first colon before any `=`), `"NAME"` (no `=`:
    a variant without overrides) or `"key=value ..."` (the overrides are also the name)."""
    colon, equals = text.find(":"), text.find("=")
    if colon >= 0 and (equals < 0 or colon < equals):
        return Variant(text[:colon].strip() or "as configured", shlex.split(text[colon + 1 :]))
    if equals < 0:
        return Variant(text.strip() or "as configured", [])
    return Variant(text.strip(), shlex.split(text))


def variant_config(config_path: str | Path, variant: Variant, base_overrides: list[str], run_dir: Path,
                   total_steps: int, machine: str | None = None):
    """The config of one variant: file, machine settings, the base overrides, the variant's overrides,
    then the benchmark's own settings (no logs, checkpoints or evaluation; global batch = physical batch)."""
    from omegaconf import OmegaConf

    from ncm_train.config import load_config, machine_settings

    defaults = []
    file_config = OmegaConf.load(config_path)
    if file_config.get("stage") == "generator":
        defaults.append("train.level0_unigram_windows=256")  # the unigram is not what is measured
    overrides = [*defaults, *base_overrides, *variant.overrides, *_FORCED,
                 f"run_dir={run_dir}", f"train.max_steps={total_steps}"]
    # The physical batch as the variant will have it (file, machine settings, overrides), so the global
    # batch is set to it before validation: a batch that does not divide the config's global batch is fine.
    layers = [file_config]
    if machine is not None:
        settings = machine_settings(machine, file_config.get("stage"))
        layers.append(OmegaConf.from_dotlist([f"{key}={value}" for key, value in settings.items()]))
    layers.append(OmegaConf.from_dotlist(overrides))
    batch = OmegaConf.select(OmegaConf.merge(*layers), "train.batch_size", default=None)
    if isinstance(batch, int) and not isinstance(batch, bool):
        overrides.append(f"train.global_batch_size={batch}")
    return load_config(config_path, overrides, machine=machine)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class _Timers:
    """Synchronised timers around parts of an update, switched on for the profiled updates only."""

    def __init__(self, device: torch.device):
        self.device = device
        self.on = False
        self.totals: dict[str, float] = defaultdict(float)
        self.calls: dict[str, int] = defaultdict(int)

    def wrap(self, name: str, function):
        def timed(*args, **kwargs):
            if not self.on:
                return function(*args, **kwargs)
            synchronize(self.device)
            started = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                synchronize(self.device)
                self.totals[name] += time.perf_counter() - started
                self.calls[name] += 1

        return timed


def _patch(stack: contextlib.ExitStack, owner, attribute: str, replacement) -> None:
    """Set `owner.attribute` for the rest of the stack, then put back what was there (an attribute
    that only came from the class is removed again, so the class's is seen)."""
    had_own = attribute in getattr(owner, "__dict__", {})
    original = owner.__dict__[attribute] if had_own else None
    setattr(owner, attribute, replacement)

    def restore():
        if had_own:
            setattr(owner, attribute, original)
        else:
            delattr(owner, attribute)

    stack.callback(restore)


def _peak_memory(device: torch.device, sampled: list[int]) -> float | None:
    """Peak since the last reset in GB: CUDA's peak allocation, else the largest sample (None without)."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 1e9
    return max(sampled) / 1e9 if sampled else None


def _memory_now(device: torch.device) -> int | None:
    if device.type == "mps":
        return int(torch.mps.driver_allocated_memory())
    return None


# Process-wide backend flags a trainer may set (`train.cudnn_benchmark`): put back after each variant and each
# gradient check, so a variant's setting does not carry over to the next.
_BACKEND_FLAGS = ((torch.backends.cudnn, "benchmark"),)


@contextlib.contextmanager
def _backend_flags_kept():
    saved = [(owner, name, getattr(owner, name)) for owner, name in _BACKEND_FLAGS]
    try:
        yield
    finally:
        for owner, name, value in saved:
            setattr(owner, name, value)


_RECOMPILE_LIMITS = (("recompile_limit", "cache_size_limit"),
                     ("accumulated_recompile_limit", "accumulated_cache_size_limit"))
_FRAME_COMPILE = re.compile(r"^(\d+)/(\d+)$")  # dynamo's compile id: frame, then its compile count from 0


class _CompileCounts:
    """What dynamo does while a compiled variant runs: graph breaks, recompiles, eager frames, limit hits.

    `start` clears dynamo's counters, registers a callback on every frame compile and remembers the recompile
    limits; `stop` removes the callback, puts the limits back and returns the counts. A compile id `F/N`
    with N > 0 is the Nth recompile of frame F (counted once, also when dynamo restarts the analysis)."""

    def __init__(self):
        self.compile_ids: set[tuple[int, int]] = set()
        self.limits: dict[str, object] = {}
        self.callback = None

    def start(self) -> None:
        import torch._dynamo as dynamo
        import torch._dynamo.config as dynamo_config
        from torch._dynamo.utils import counters

        counters.clear()
        # both spellings (torch 2.15 keeps the old names as aliases); putting back an alias is harmless
        self.limits = {name: getattr(dynamo_config, name)
                       for pair in _RECOMPILE_LIMITS for name in pair if hasattr(dynamo_config, name)}

        def on_compile(args) -> None:
            found = _FRAME_COMPILE.match(str(args.compile_id))
            if found and getattr(args.callback_trigger, "name", "") == "DYNAMO":
                self.compile_ids.add((int(found[1]), int(found[2])))

        self.callback = dynamo.callback_handler.register_start_callback(on_compile)

    def stop(self) -> dict[str, int]:
        import torch._dynamo as dynamo
        import torch._dynamo.config as dynamo_config
        from torch._dynamo.utils import counters

        if self.callback is not None:
            dynamo.callback_handler.remove_start_callback(self.callback)
            self.callback = None
        for name, value in self.limits.items():
            setattr(dynamo_config, name, value)
        return {
            "graph_breaks": int(sum(counters["graph_break"].values())),
            "recompiles": sum(1 for _, count in self.compile_ids if count > 0),
            # every frame dynamo tried counts in total; ok counts the compiled ones and those it skipped on
            # purpose (no tensor operations), so the rest failed on unsupported code and runs eagerly
            "eager_frames": int(counters["frames"]["total"] - counters["frames"]["ok"]),
            "recompile_limit_hits": int(sum(value for reason, value in counters["unimplemented"].items()
                                            if "recompile limit" in reason.lower())),
            "graphs": int(counters["stats"]["unique_graphs"]),
        }


def run_variant(config, warmup: int, steps: int, profile_steps: int) -> dict:
    """Train one variant (its config already set up by `variant_config`) and measure it."""
    import ncm_train.conditioning as conditioning
    from ncm_train.runtime import pick_device, release_cached_memory

    device = pick_device(config.device)
    stage = str(config.stage)
    if stage == "tokenizer":
        from ncm_train.tokenizer_trainer import TokenizerTrainer as TrainerClass
    else:
        from ncm_train.generator_trainer import GeneratorTrainer as TrainerClass

    compile_counts = None
    if config.train.compile:
        import torch._dynamo as dynamo

        dynamo.reset()  # a fresh compile cache: earlier variants must not use up its size limit
        compile_counts = _CompileCounts()
    release_cached_memory(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    timers = _Timers(device)
    boundaries: dict[int, float] = {}
    sampled_memory: list[int] = []  # MPS: the driver's allocation at each update boundary
    setup_peak: list[float] = []  # build, unigram, k-means init and warm-up: not the training peak
    profile_from = warmup + steps
    built = time.perf_counter()
    compiled: dict[str, int] = {}
    try:
        if compile_counts is not None:
            compile_counts.start()  # in this try: a failing build still removes the callback, puts the limits back
        trainer = TrainerClass(config)
    except BaseException:
        if compile_counts is not None:
            compile_counts.stop()
        raise
    build_seconds = time.perf_counter() - built
    try:
        with contextlib.ExitStack() as stack:
            train_batch = trainer.train_batch

            def clocked_batch(step, micro, batch_size):
                if micro == 0:
                    synchronize(device)
                    boundaries[step] = time.perf_counter()
                    if step == warmup:  # the first timed update: the training peak starts here
                        setup_peak.append(_peak_memory(device, sampled_memory))
                        sampled_memory.clear()
                        if device.type == "cuda":
                            torch.cuda.reset_peak_memory_stats(device)
                    memory = _memory_now(device)
                    if memory is not None:
                        sampled_memory.append(memory)
                    timers.on = step >= profile_from
                return timers.wrap("data", train_batch)(step, micro, batch_size)

            _patch(stack, trainer, "train_batch", clocked_batch)
            _patch(stack, trainer, "save_checkpoint", lambda: "(not written: benchmark)")
            _patch(stack, trainer, "forward_model", timers.wrap("forward", trainer.forward_model))
            _patch(stack, trainer.optimizer, "step", timers.wrap("optimizer", trainer.optimizer.step))
            if getattr(trainer, "weight_ema", None) is not None:  # train.ema: the average's update after the step
                _patch(stack, trainer, "after_update", timers.wrap("weight ema", trainer.after_update))
            _patch(stack, torch.Tensor, "backward", timers.wrap("backward", torch.Tensor.backward))
            _patch(stack, torch.nn.utils, "clip_grad_norm_", timers.wrap("grad clip", torch.nn.utils.clip_grad_norm_))
            # the loss after the forward: the cross-entropy, and with train.loss_chunk_windows also the heads, which
            # then run outside `forward_model` (their recomputation in the backward counts under backward)
            trainer_module = importlib.import_module(type(trainer).__module__)
            for attribute in ("generator_loss", "chunked_generator_loss", "tokenizer_loss", "tokenizer_loss_part"):
                if hasattr(trainer_module, attribute):
                    _patch(stack, trainer_module, attribute, timers.wrap("loss", getattr(trainer_module, attribute)))
            if stage == "generator":
                for name, attribute in (("encode", "encode_codes"), ("corrupt", "corrupt_codes"),
                                        ("level inputs", "inputs_from_codes")):
                    _patch(stack, conditioning, attribute, timers.wrap(name, getattr(conditioning, attribute)))
            elif not config.train.compile:  # inside a compiled model the timers would break the graph
                for name, module in (("  encoder", trainer.model.encoder), ("  quantizer", trainer.model.vq),
                                     ("  decoder", trainer.model.decoder)):
                    _patch(stack, module, "forward", timers.wrap(name, module.forward))
            trainer.fit()
            synchronize(device)
            boundaries[int(config.train.max_steps)] = time.perf_counter()
            memory = _memory_now(device)
            if memory is not None:
                sampled_memory.append(memory)
    finally:
        timers.on = False
        if compile_counts is not None:
            compiled = compile_counts.stop()

    batch = int(config.train.batch_size)
    durations = {step: boundaries[step + 1] - boundaries[step] for step in range(int(config.train.max_steps))}
    timed = [durations[step] for step in range(warmup, profile_from)]
    profiled = [durations[step] for step in range(profile_from, profile_from + profile_steps)]
    step_seconds = statistics.median(timed)
    parts = {name: 1000.0 * timers.totals[name] / profile_steps for name in PARTS if timers.calls[name]}
    result = {
        "stage": stage,
        "batch_size": batch,
        "compile": bool(config.train.compile),
        "compile_mode": str(config.train.compile_mode) if config.train.compile else None,
        "graph_breaks": compiled.get("graph_breaks"),
        "recompiles": compiled.get("recompiles"),
        "eager_frames": compiled.get("eager_frames"),
        "recompile_limit_hits": compiled.get("recompile_limit_hits"),
        "graphs": compiled.get("graphs"),
        "codes_dir": config.data.get("codes_dir") if stage == "generator" else None,
        "precision": trainer.precision.name,
        "device": str(device),
        "windows_per_s": batch / step_seconds,
        "step_ms": 1000.0 * step_seconds,
        "step_ms_min": 1000.0 * min(timed),
        "step_ms_max": 1000.0 * max(timed),
        "warmup_s": boundaries[warmup] - boundaries[0],
        "build_s": build_seconds,
        "peak_memory_gb": _peak_memory(device, sampled_memory),
        "setup_peak_memory_gb": setup_peak[0] if setup_peak else None,
        "memory_note": None,
        "parts_ms": parts,
        "profiled_step_ms": 1000.0 * statistics.mean(profiled) if profiled else None,
        "error": None,
    }
    if profiled:
        counted = sum(value for name, value in parts.items() if not name.startswith("  "))
        result["parts_ms"]["other"] = result["profiled_step_ms"] - counted
    if device.type == "cuda":
        result["memory_note"] = (f"timed updates; reserved peak {torch.cuda.max_memory_reserved(device) / 1e9:.1f} "
                                 f"GB")
    elif result["peak_memory_gb"] is not None:
        result["memory_note"] = "MPS driver allocation, sampled once per update"
    del trainer
    gc.collect()
    release_cached_memory(device)
    return result


GRAD_CHECK_MICRO_BATCHES = 2
GRAD_CHECK_COMPILED_RUNS = 3  # compiled runs of the checked update before it: CUDA graphs are recorded by then
# Largest relative error allowed, by precision: FP32 differs only by the order of operations; under BF16/FP16
# autocast eager rounds every operation's output while compiled kernels keep fused intermediates in FP32.
# A gradient overwritten by a later micro-batch is off by the order of 1.
GRAD_CHECK_TOLERANCE = {"fp32": 1e-3, "bf16": 5e-2, "fp16": 5e-2}
GRAD_CHECK_FLOOR = 1e-3  # a parameter's gradient norm is counted as at least this share of the total norm


def _without_dropout(config):
    """A copy of `config` whose model block (`vqvae` or `model`) has every numeric `*dropout*` setting at 0."""
    config = copy.deepcopy(config)
    for block in ("vqvae", "model"):
        settings = config.get(block)
        if settings is None:
            continue
        for key in list(settings.keys()):
            value = settings[key]
            if "dropout" in str(key) and isinstance(value, (int, float)) and not isinstance(value, bool):
                settings[key] = 0.0
    return config


def compare_gradients(eager: tuple[list[float], dict], compiled: tuple[list[float], dict], precision: str) -> dict:
    """Compare (micro-batch losses, parameter gradients) of an eager and a compiled update.

    Per parameter the error is |g_compiled - g_eager| / max(|g_eager|, GRAD_CHECK_FLOOR x |all eager
    gradients|) (Euclidean norms, so a parameter with almost no gradient is not judged on noise); per
    micro-batch |loss_compiled - loss_eager| / |loss_eager|. Both must stay within the precision's tolerance,
    and both updates must give gradients to the same parameters."""
    (eager_losses, eager_grads), (compiled_losses, compiled_grads) = eager, compiled
    tolerance = GRAD_CHECK_TOLERANCE.get(precision, max(GRAD_CHECK_TOLERANCE.values()))
    total = math.sqrt(sum(float(g.double().norm()) ** 2 for g in eager_grads.values()))
    floor = max(GRAD_CHECK_FLOOR * total, 1e-30)
    errors = {
        name: float((compiled_grads[name].double() - grad.double()).norm()) / max(float(grad.double().norm()), floor)
        for name, grad in eager_grads.items() if name in compiled_grads
    }
    worst = max(errors, key=errors.get) if errors else None
    loss_error = max((abs(c - e) / max(abs(e), 1e-30) for e, c in zip(eager_losses, compiled_losses, strict=True)),
                     default=0.0)
    missing = sorted(set(eager_grads) ^ set(compiled_grads))
    grad_error = errors[worst] if worst is not None else 0.0
    return {
        "ok": not missing and grad_error <= tolerance and loss_error <= tolerance
              and all(map(math.isfinite, (grad_error, loss_error))),
        "max_rel_err_grads": grad_error,
        "worst_parameter": worst,
        "max_rel_err_loss": loss_error,
        "parameters_with_gradient_in_one_only": missing,
        "tolerance": tolerance,
        "precision": precision,
    }


def check_gradients(config, run_dir: Path) -> dict:
    """One update of GRAD_CHECK_MICRO_BATCHES micro-batches, eagerly and compiled, from the same weights,
    buffers and batch (update 0's windows and random seed), compared by `compare_gradients`.

    A trainer of its own is built from `config` with dropout off and with inductor's `fallback_random`, in
    `run_dir`. The compiled model runs the same update GRAD_CHECK_COMPILED_RUNS times first (CUDA graphs are
    recorded during the first calls and replay afterwards), then the eager update (`trainer.eager_reference`: the
    model itself, eagerly), then the checked compiled one, all inside `trainer.training_settings`; weights and
    buffers (the tokenizer's codebooks, EMA statistics and counters change in every training forward) are put back
    before each. Gradients are summed as the trainer sums them: `(loss / n).backward()`
    per micro-batch, gradients set to None before the first, no gradient scaler."""
    import torch._dynamo as dynamo
    import torch._inductor.config as inductor_config

    from ncm_train.runtime import release_cached_memory, seed_step

    if config.stage == "tokenizer":
        from ncm_train.tokenizer_trainer import TokenizerTrainer as TrainerClass
    else:
        from ncm_train.generator_trainer import GeneratorTrainer as TrainerClass

    check = _without_dropout(config)
    check.run_dir = str(run_dir)
    limits = _CompileCounts()  # only to put dynamo's limits back afterwards
    dynamo.reset()
    trainer = None
    try:
        limits.start()
        with inductor_config.patch(fallback_random=True):
            trainer = TrainerClass(check)
            tensors = [*trainer.model.parameters(), *trainer.model.buffers()]
            saved = [tensor.detach().to("cpu", copy=True) for tensor in tensors]
            seed, batch = int(check.seed), int(check.train.batch_size)

            def restore() -> None:
                with torch.no_grad():
                    for tensor, value in zip(tensors, saved, strict=True):
                        tensor.copy_(value)

            def one_update(reference: bool) -> tuple[list[float], dict]:
                restore()
                trainer.model.train()
                seed_step(seed, 0)
                trainer.optimizer.zero_grad(set_to_none=True)
                losses = []
                with trainer.eager_reference() if reference else contextlib.nullcontext():
                    for micro in range(GRAD_CHECK_MICRO_BATCHES):
                        loss, _ = trainer.micro_batch_loss(trainer.train_batch(0, micro, batch), 0, micro)
                        (loss / GRAD_CHECK_MICRO_BATCHES).backward()
                        losses.append(float(loss.detach()))
                grads = {name: parameter.grad.detach().float().to("cpu", copy=True)
                         for name, parameter in trainer.model.named_parameters() if parameter.grad is not None}
                trainer.optimizer.zero_grad(set_to_none=True)
                return losses, grads

            with trainer.training_settings():  # as in `fit`: train.cudnn_benchmark
                for _ in range(GRAD_CHECK_COMPILED_RUNS):
                    one_update(reference=False)
                eager = one_update(reference=True)
                result = compare_gradients(eager, one_update(reference=False), trainer.precision.name)
            restore()
    finally:
        device = trainer.device if trainer is not None else None
        trainer = None  # nothing of the check's model is kept
        limits.stop()
        dynamo.reset()
        gc.collect()
        if device is not None:
            release_cached_memory(device)
    return {**result, "micro_batches": GRAD_CHECK_MICRO_BATCHES, "compiled_runs_before": GRAD_CHECK_COMPILED_RUNS,
            "dropout": "off", "fallback_random": True, "error": None}


def _check_codes_caches(configs) -> None:
    """Open the training codes of every generator variant with `data.codes_dir` before anything runs, so a
    wrong directory in the last variant does not cost the runs before it. Raises as training would."""
    from ncm_train.codes_cache import open_codes
    from ncm_train.data import generator_windows, split_data_file
    from ncm_train.generator_trainer import load_frozen_tokenizer

    checked, tokenizers = set(), {}
    for config in configs:
        if config.stage != "generator" or not config.data.get("codes_dir"):
            continue
        data = config.data
        key = (str(data.codes_dir), str(config.tokenizer.path), str(data.train_bin), str(data.train_offsets),
               str(data.window.mode), str(data.window.short_stories), str(data.pad_token_id),
               str(config.get("continuation")), str(data.get("pairs_dir")))
        if key in checked:
            continue
        if str(config.tokenizer.path) not in tokenizers:
            vqvae, _, fingerprint = load_frozen_tokenizer(config.tokenizer.path, torch.device("cpu"))
            tokenizers[str(config.tokenizer.path)] = (vqvae, fingerprint)
        vqvae, fingerprint = tokenizers[str(config.tokenizer.path)]
        windows = generator_windows(config, "train", int(vqvae.context_length))  # pairs with continuation
        open_codes(str(data.codes_dir), "train", vqvae, fingerprint, windows, split_data_file(config, "train"),
                   required=True)
        checked.add(key)


def run_benchmark(config_path: str | Path, variants: list[Variant], base_overrides: list[str] | None = None,
                  machine: str | None = None, warmup: int = 5, steps: int = 20, profile_steps: int = 10,
                  run_dir: str | Path | None = None, check_grads: bool = False) -> list[dict]:
    """Run every variant and return one result per variant (with `error` set for a variant that failed).
    With `check_grads`, every compiled variant that ran gets a `grad_check` (see `check_gradients`)."""
    from ncm_train.runtime import pick_device, release_cached_memory
    from ncm_train.upstream import use_upstream

    if warmup < 1 or steps < 1 or profile_steps < 0:
        raise ValueError("--warmup and --steps must be at least 1, --profile-steps at least 0")
    base_overrides = list(base_overrides or [])
    variants = variants or [Variant("as configured")]
    scratch = Path(tempfile.mkdtemp(prefix="ncm-benchmark-", dir=run_dir))
    total = warmup + steps + profile_steps
    try:
        # every config first: a typo in the last variant must not cost the runs before it
        configs = [variant_config(config_path, variant, base_overrides, scratch / f"variant_{index}", total, machine)
                   for index, variant in enumerate(variants)]
        use_upstream(configs[0].upstream.path)
        _check_codes_caches(configs)
        results = []
        for variant, config in zip(variants, configs, strict=True):
            print(f"[benchmark] {variant.name}: {' '.join(variant.overrides) or '(no overrides)'}", flush=True)
            try:
                with _backend_flags_kept():
                    result = run_variant(config, warmup, steps, profile_steps)
            except Exception as error:  # noqa: BLE001 - one failing variant (OOM, compile) must not stop the rest
                message = str(error).strip().splitlines()[0][:300] if str(error).strip() else ""
                result = {"stage": str(config.stage), "batch_size": int(config.train.batch_size),
                          "compile": bool(config.train.compile), "error": f"{type(error).__name__}: {message}"}
                print(f"[benchmark] {variant.name} failed: {result['error']}", flush=True)
            # after the except block: its traceback no longer holds the failed variant's trainer
            gc.collect()
            release_cached_memory(pick_device(config.device))
            result["grad_check"] = None
            if check_grads and config.train.compile and not result.get("error"):
                index = len(results)
                try:
                    with _backend_flags_kept():
                        result["grad_check"] = check_gradients(config, scratch / f"variant_{index}_check")
                except Exception as error:  # noqa: BLE001 - reported as a failed check, the others still run
                    message = str(error).strip().splitlines()[0][:300] if str(error).strip() else ""
                    result["grad_check"] = {"ok": False, "error": f"{type(error).__name__}: {message}"}
                gc.collect()
                release_cached_memory(pick_device(config.device))
                shutil.rmtree(scratch / f"variant_{index}_check", ignore_errors=True)
                print(f"[benchmark] {variant.name} gradient check: {_grad_check_text(result['grad_check'])}",
                      flush=True)
            result = {"variant": variant.name, "overrides": variant.overrides, **result}
            results.append(result)
            shutil.rmtree(scratch / f"variant_{len(results) - 1}", ignore_errors=True)
        return results
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _grad_check_text(check: dict | None) -> str:
    if check is None:
        return "-"
    if check.get("error"):
        return f"CHECK FAILED ({check['error']})"
    if check["ok"]:
        return "grads ok"
    detail = f"max rel err {check['max_rel_err_grads']:.3g}, loss {check['max_rel_err_loss']:.3g}"
    if check.get("parameters_with_gradient_in_one_only"):
        detail += f", {len(check['parameters_with_gradient_in_one_only'])} parameter(s) with a gradient in one only"
    return f"grads MISMATCH ({detail})"


def format_table(results: list[dict]) -> str:
    """The results as two plain-text tables: speed and memory, then the time breakdown per update."""
    def number(value, digits=1):
        return "-" if value is None else f"{value:,.{digits}f}"

    width = max([len("variant"), *(len(r["variant"]) for r in results)])
    lines = [f"{'variant':<{width}}  {'stage':<9}  {'batch':>5}  {'windows/s':>9}  {'ms/update':>9}  "
             f"{'min..max':>15}  {'peak GB':>7}  {'setup GB':>8}  {'warm-up s':>9}  {'breaks':>6}  "
             f"{'recompiles':>10}  {'eager frames':>12}  {'limit hits':>10}  grads"]
    for r in results:
        if r.get("error"):
            lines.append(f"{r['variant']:<{width}}  {r['stage']:<9}  {r['batch_size']:>5}  failed: {r['error']}")
            continue
        spread = f"{r['step_ms_min']:.0f}..{r['step_ms_max']:.0f}"
        lines.append(f"{r['variant']:<{width}}  {r['stage']:<9}  {r['batch_size']:>5}  "
                     f"{number(r['windows_per_s']):>9}  {number(r['step_ms']):>9}  {spread:>15}  "
                     f"{number(r['peak_memory_gb'], 2):>7}  {number(r.get('setup_peak_memory_gb'), 2):>8}  "
                     f"{number(r['warmup_s']):>9}  {number(r.get('graph_breaks'), 0):>6}  "
                     f"{number(r.get('recompiles'), 0):>10}  {number(r.get('eager_frames'), 0):>12}  "
                     f"{number(r.get('recompile_limit_hits'), 0):>10}  {_grad_check_text(r.get('grad_check'))}")
    shown = [name for name in (*PARTS, "other") if any(name in (r.get("parts_ms") or {}) for r in results)]
    if shown:
        lines.append("")
        lines.append("ms per update, profiled updates (indented parts are inside forward):")
        names = [name.strip() if not name.startswith("  ") else ">" + name.strip() for name in shown]
        lines.append(f"{'variant':<{width}}  " + "  ".join(f"{name:>10}" for name in names))
        for r in results:
            parts = r.get("parts_ms") or {}
            if parts:
                lines.append(f"{r['variant']:<{width}}  "
                             + "  ".join(f"{number(parts.get(name)):>10}" for name in shown))
    if any(r.get("compile") and not r.get("error") for r in results):
        lines.append("compiled variants: breaks = graph breaks met while compiling; eager frames = functions "
                     "whose compile failed on unsupported code (run eagerly); limit hits = those that reached "
                     "the recompile limit (train.compile_cache_limit)")
    checked = [r for r in results if r.get("grad_check")]
    if checked:
        tolerances = sorted({r["grad_check"]["tolerance"] for r in checked if "tolerance" in r["grad_check"]})
        lines.append(f"grads: one update of {GRAD_CHECK_MICRO_BATCHES} micro-batches, eager vs compiled, dropout off, "
                     f"inductor fallback_random; max relative error of any parameter's gradient and of the loss, "
                     f"tolerance {', '.join(f'{t:g}' for t in tolerances) or '-'}")
    failed = [r["variant"] for r in checked if not r["grad_check"]["ok"]]
    if failed:
        lines.append(f"!!! GRADIENT CHECK NOT PASSED: {', '.join(failed)}. The compiled update's gradients differ "
                     f"from eager's (or the check failed): do not train with these settings.")
    if any((r.get("memory_note") or "").startswith("MPS") for r in results):
        lines.append("peak GB on MPS: the driver's allocation, sampled once per update")
    return "\n".join(lines)


def write_results(results: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
