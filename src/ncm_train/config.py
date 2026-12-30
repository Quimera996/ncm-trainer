"""Load a training config: defaults for the shared settings, merged with the YAML file."""

from __future__ import annotations

import math
from pathlib import Path

from omegaconf import DictConfig, ListConfig, OmegaConf

STAGES = ("tokenizer", "generator")
COMPILE_MODES = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")
CUDA_GRAPH_COMPILE_MODES = ("reduce-overhead", "max-autotune")  # the modes that record CUDA graphs (on CUDA)
# Settings of how the model is compiled, not of what is trained: not compared on resume.
COMPILE_KEYS = ("train.compile", "train.compile_mode", "train.compile_cache_limit",
                "train.compile_allow_cudagraph_accumulation")
# Speed settings that change nothing that is computed and nothing about repeatability (the same numbers, in another
# order of work): not compared on resume either. Not here: train.cudnn_benchmark (no other arithmetic, but cuDNN
# may pick another algorithm in every run, so CUDA runs are no longer bitwise repeatable: a resume that switches it
# says so), train.level_attention, train.flex_attention and train.loss_chunk_windows (other rounding) and the
# quantizer options.
SPEED_KEYS = ("train.prefetch_batches",)

# Settings shared by both stages. "???" marks a value the YAML file must give.
_SHARED_DEFAULTS = """
stage: ???
task: ???
seed: 42
device: auto            # auto = cuda, then mps, then cpu
run_dir: ???
upstream:
  path: null            # null = $NCM_UPSTREAM, else vendor/ncm beside the package or in the working directory
data:
  train_bin: ???
  valid_bin: ???
  dtype: uint16
  train_offsets: null   # null = find the story starts from the end-of-story tokens
  valid_offsets: null
  eos_token_id: ???
  pad_token_id: null
  window:
    mode: story_start
    short_stories: skip
train:
  max_steps: ???
  global_batch_size: ???
  batch_size: ???       # physical batch per process; global / (batch_size x processes) micro-batches per update
  grad_clip: 1.0
  precision: auto       # auto | bf16 | fp16 | fp32 (autocast is used on CUDA only)
  compile: false        # torch.compile the trained model
  compile_mode: default # torch.compile mode: default | reduce-overhead | max-autotune | max-autotune-no-cudagraphs
  compile_cache_limit: 64  # with compile: raise dynamo's recompile limits to at least this (its default is 8)
  compile_allow_cudagraph_accumulation: false  # true: allow a CUDA-graph compile_mode with accumulation
  time_limit_minutes: null   # stop cleanly (with a checkpoint) after this much wall time
  deadline_unix: null   # or at this wall-clock time (seconds since 1970, UTC), e.g. a job's end
  init: upstream        # weight initialisation: upstream | normal (see ncm_train/initialization.py)
  lr:
    peak: ???
    floor: ???
    warmup_steps: ???
    shape: cosine       # cosine | linear | constant
  optimizer:
    betas: [0.9, 0.95]
    weight_decay: ???
    eps: 1.0e-8
    decay_1d: false     # false = no weight decay on biases, norm gains and other 1-D parameters
log:
  every_steps: 50       # 0 = no training log
checkpoint:
  every_steps: 1000     # 0 = no checkpoints by update count
  every_minutes: 30     # 0 = no checkpoints by time
  keep: 2               # 0 = keep all
  keep_milestones: false  # true: keep counts only the other saves; every checkpoint at a multiple of every_steps stays
eval:
  every_steps: 1000     # 0 = no evaluation during training
  max_windows: 2048     # 0 = all validation windows
  batch_size: 16        # the generator's attention needs about 125 MB per window at 641 positions
"""

_TOKENIZER_DEFAULTS = """
pre_tokenizer: ???      # upstream pre_tokenizer block, written into the export
vqvae: ???              # upstream VQVAE block (architecture, quantizer, nested dropout)
export_files: {}        # name -> file copied into the export and listed under `checkpoints`
data:
  window:
    short_stories: pad       # tokenizer default; the generator default is skip
  # M3: windows from the packed output instead of the .bin files (ncm_train/packed_windows.py); then train_bin and
  # valid_bin are null and data.window is not used. A mapping: train, valid (lists of pass folders, e.g.
  # <packed>/train/code/pass-0), buffer_parts (8), updates_per_part (25), verify (true: check every part's SHA-256)
  packed: null
train:
  ignore_pad_in_loss: true   # pad positions are no reconstruction targets and are not scored
  quantizer_fp32: true
  lean_quantizer: false      # true: the codebook EMA without one-hot matrices (ncm_train/lean_quant.py)
  fast_code_search: false    # true: nearest codes from a certified FP16 shortlist; needs lean_quantizer
  prefetch_batches: true     # prepare the next batch while the current update runs (the same batches)
  cudnn_benchmark: false     # true: cuDNN tries its algorithms per shape and keeps the fastest (CUDA only)
  ema_accumulation: power    # power | linear | none
  lr:
    shape: constant          # tokenizer default; the generator default is cosine
  kmeans_init:
    enabled: false
    num_windows: 1024
    iters: 10
"""

_GENERATOR_DEFAULTS = """
tokenizer:
  path: ???             # an exported tokenizer.pt (ours or the official one); frozen
data:
  codes_dir: null       # codes of the frozen tokenizer written by `ncm-train encode-codes`; null = encode every batch
  pairs_dir: null       # continuation pairs from files (pairs_{train,validation}.npz, manifest.json, see
                        # ncm_train/pairs.py) instead of the .bin windows; null = pairs cut from data.*_bin
model: ???              # upstream model block
generation:             # written into the export
  temperature: 1.0
  top_k: 0
  top_p: 1.0
  cfg_scale: 0.0
export_eval: {}         # written into the export as upstream's `eval` block (for upstream evaluate.py)
continuation:
  enabled: false        # true: the prefix is the window before (the prompt), the generator writes the next one
  min_successor_tokens: null  # tokens of the story the next window must hold (its end token counts); null = a
                              # full window; fewer than the window length are filled with data.pad_token_id
  short_prompt_fraction: 0.0  # share of training pairs with a short prompt: a file's first L tokens (L below the
                              # window), padded with model.prefix_pad_token_id and masked; 0 = full prompts only
  min_prompt_tokens: 16       # least L of a short prompt
  short_prompt_line_end: 0.9  # probability of cutting a short prompt at a line end (as `continue --prompts-jsonl`
                              # cuts a prompt), when the file has one; else anywhere. Reads the tokenizer's BPE vocab
train:
  init_from: null            # a generator run, checkpoint or export to start from (fresh starts only)
  init_from_weights: null    # which of its weights: null = its weight EMA when it has one, else its raw weights;
                             # ema | raw = those, refused when the source does not hold them
  prefetch_batches: true     # prepare the next batch (windows or codes, corruption draws) while the current one runs
  level_attention: false     # true: attention level by level in training (same math and dropout)
  flex_attention: false      # true: FlexAttention in training (needs model.dropout 0 and CUDA)
  loss_chunk_windows: 0      # >0: heads and cross-entropy this many windows at a time (less memory); 0 = all at once
  corruption:
    start: 0.8
    end: 0.2
  loss_alpha: 0.0
  level0_unigram_windows: 65536
  ema:                       # a running average of the weights, beside the trained ones (ncm_train/weight_ema.py)
    enabled: false           # true: update it after every optimizer step, save it, evaluate it, export it
    decay: 0.999             # GUESS: neither the paper nor upstream states a decay
    warmup: true             # true: decay min(decay, (1 + n) / (10 + n)) at EMA update n; false: constant decay
    device: cpu              # cpu: in host memory (no GPU memory) | model: on the model's device
checkpoint:
  keep_best_kinds: null      # with data.pairs_dir: kinds (function, repair, continuation) whose validation
                             # cross-entropy (EMA weights when there are) picks the best checkpoint, copied to
                             # <run_dir>/best/best.pt at every evaluation that improves it; null = none
"""


# Blocks passed to upstream (or into the export) as they are; their keys are upstream's, not ours.
_UPSTREAM_BLOCKS = ("pre_tokenizer", "vqvae", "model", "generation", "export_files", "export_eval")


def load_config(path: str | Path, overrides: list[str] | None = None, machine: str | Path | None = None) -> DictConfig:
    """Read `path`, apply the machine settings (see `machine_settings`), then the `key=value`
    overrides, fill in defaults and check the result. Overrides win over machine settings."""
    file_config = OmegaConf.load(path)
    overrides, indexed = split_indexed_overrides(overrides)
    override_config = OmegaConf.from_dotlist(list(overrides)) if overrides else OmegaConf.create({})
    if machine is not None:
        stage = OmegaConf.merge(file_config, override_config).get("stage")
        settings = machine_settings(machine, stage)
        machine_config = OmegaConf.create({})
        for key, value in settings.items():
            OmegaConf.update(machine_config, key, value)
        file_config = OmegaConf.merge(file_config, machine_config)
    file_config = OmegaConf.merge(file_config, override_config)
    apply_indexed_overrides(file_config, indexed)
    if file_config.get("model_file"):  # an ncm-repo config: a relative model file is looked up beside the config first
        from ncm_train.repo_config import resolve_model_file

        resolve_model_file(file_config, Path(path).resolve().parent)
    try:
        return finalize_config(file_config)
    except ValueError as error:
        if machine is not None and settings:
            given = ", ".join(f"{key}={value}" for key, value in settings.items())
            raise ValueError(f"{error} (machine settings {machine_path(machine).stem}: {given})") from None
        raise


def split_indexed_overrides(overrides) -> tuple[list[str], list[str]]:
    """The `key=value` overrides without and with a list index in their key (e.g. `train.phases.1.batch_size=2`): a
    dotlist makes a mapping of an index, which does not merge into a list, so those are applied one by one."""
    plain, indexed = [], []
    for item in overrides or []:
        key = str(item).split("=", 1)[0]
        (indexed if any(part.isdigit() for part in key.split(".")) else plain).append(item)
    return plain, indexed


def apply_indexed_overrides(config: DictConfig, indexed: list[str]) -> None:
    """Set each `key=value` (value parsed as a dotlist parses it) into `config`, through list indices."""
    for item in indexed:
        if "=" not in item:
            raise ValueError(f"an override must be key=value, got {item!r}")
        key, _ = item.split("=", 1)
        value = OmegaConf.from_dotlist([f"value{item[len(key):]}"]).value
        try:
            OmegaConf.update(config, key, value, force_add=True)
        except Exception as error:  # an index past a list's end, a key into a scalar
            raise ValueError(f"override {item}: {error}") from None


# --- machine settings ----------------------------------------------------------------------------
# Known-good speed and memory settings per machine, kept out of the stage configs so the configs stay
# the paper's recipe. A machine file has one section per stage; only the keys below may be set: the
# global batch and the schedule stay the config's and the accumulation adapts to the physical batch.
# A different physical batch still draws other windows per micro-batch (and the tokenizer's codebook
# EMA runs once per forward), so runs at different batch sizes are not bit-identical.

MACHINES_DIR = Path(__file__).resolve().parents[2] / "configs" / "machines"
# Not here, though they are speed settings: train.lean_quantizer and train.fast_code_search (they change the
# arithmetic of the codebook EMA and of the code search) and train.cudnn_benchmark (no other arithmetic, but
# cuDNN may pick another algorithm in every run, so CUDA runs are not bitwise repeatable): a run gets them
# from its config or command line, where they are seen.
MACHINE_KEYS = ("train.batch_size", "train.compile", "train.compile_mode", "train.compile_cache_limit",
                "train.precision", "eval.batch_size")
_MACHINE_TOP_LEVEL = ("description", *STAGES)


def machine_dirs() -> list[Path]:
    """Where machine names are looked up: configs/machines beside the package (a source checkout), then
    in the working directory."""
    dirs = []
    for directory in (MACHINES_DIR, Path.cwd() / "configs" / "machines"):
        if all(directory.resolve() != known.resolve() for known in dirs):
            dirs.append(directory)
    return dirs


def machine_names() -> list[str]:
    return sorted({path.stem for directory in machine_dirs() for path in directory.glob("*.yaml")})


def machine_path(machine: str | Path) -> Path:
    """A machine name (a file in one of `machine_dirs()`) or the path of a machine file."""
    text = str(machine)
    has_directory = "/" in text or "\\" in text
    if text.endswith((".yaml", ".yml")) or has_directory:
        if Path(text).is_file():
            return Path(text)
        if has_directory:
            raise ValueError(f"No machine settings file {text!r}")
        text = Path(text).stem  # `h100.yaml` with no file of that name here: the machine named h100
    for directory in machine_dirs():
        if (directory / f"{text}.yaml").is_file():
            return directory / f"{text}.yaml"
    raise ValueError(
        f"No machine settings {text!r} (looked in {' and '.join(str(d) for d in machine_dirs())}); "
        f"known machines: {', '.join(machine_names()) or 'none'}"
    )


def machine_settings(machine: str | Path, stage: str | None) -> dict[str, object]:
    """The settings of `machine` for `stage`, as dotted keys (e.g. {"train.batch_size": 64})."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
    path = machine_path(machine)
    content = OmegaConf.load(path)
    if not isinstance(content, DictConfig):
        raise ValueError(f"{path} must be a mapping")
    unknown = [str(key) for key in content if key not in _MACHINE_TOP_LEVEL]
    if unknown:
        raise ValueError(
            f"{path}: unknown top-level keys {', '.join(unknown)}; allowed: {', '.join(_MACHINE_TOP_LEVEL)}")
    section = content.get(stage)
    if section is None:
        return {}
    if not isinstance(section, DictConfig):
        raise ValueError(f"{path}: {stage} must be a mapping")
    settings = _flatten(OmegaConf.to_container(section))
    refused = [key for key in settings if key not in MACHINE_KEYS]
    if refused:
        raise ValueError(
            f"{path}: {', '.join(f'{stage}.{key}' for key in refused)} cannot be set by machine settings; "
            f"allowed: {', '.join(MACHINE_KEYS)}"
        )
    return settings


def _flatten(tree: dict, prefix: str = "") -> dict[str, object]:
    flat = {}
    for key, value in tree.items():
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def stage_defaults(stage: str) -> DictConfig:
    """The defaults of a stage's config (shared and stage keys; "???" where the YAML file must give a value)."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
    own = _TOKENIZER_DEFAULTS if stage == "tokenizer" else _GENERATOR_DEFAULTS
    return OmegaConf.merge(OmegaConf.create(_SHARED_DEFAULTS), OmegaConf.create(own))


# Keys added to the config after the first commit, with what the code before them did: a checkpoint written by that
# code has no such key, and resume compares the config with it as if it held this value. Not always today's
# default: the generator did not prefetch before train.prefetch_batches existed (default true now), and dynamo's own
# recompile limit (8) held before train.compile_cache_limit (default 64).
LEGACY_VALUES = {
    "shared": {
        "checkpoint.keep_milestones": False,
        "train.compile_mode": "default",
        "train.compile_cache_limit": 8,
        "train.compile_allow_cudagraph_accumulation": False,
    },
    "tokenizer": {
        "data.packed": None,
        "train.lean_quantizer": False,
        "train.fast_code_search": False,
        "train.prefetch_batches": False,
        "train.cudnn_benchmark": False,
    },
    "generator": {
        "data.codes_dir": None,
        "data.pairs_dir": None,
        "checkpoint.keep_best_kinds": None,
        "train.prefetch_batches": False,
        "train.level_attention": False,
        "train.flex_attention": False,
        "train.loss_chunk_windows": 0,
        # no weight EMA before train.ema; with it off the other three keys do nothing (today's defaults)
        "train.ema.enabled": False,
        "train.ema.decay": 0.999,
        "train.ema.warmup": True,
        "train.ema.device": "cpu",
        "train.init_from": None,
        "train.init_from_weights": None,
        "continuation.enabled": False,
        "continuation.min_successor_tokens": None,
        # no short prompts before continuation.short_prompt_fraction; with it 0 the other two keys do nothing
        "continuation.short_prompt_fraction": 0.0,
        "continuation.min_prompt_tokens": 16,
        "continuation.short_prompt_line_end": 0.9,
    },
}
# Keys whose absence changes nothing whatever their default is: filled with today's default.
NEUTRAL_KEYS = ("train.deadline_unix",)


def with_defaults(saved: dict, stage: str) -> dict:
    """A config saved by a checkpoint, as resume compares it: every key of `LEGACY_VALUES` it does not have (it was
    written by code from before that key) set to what that code did, every `NEUTRAL_KEYS` key it does not have set to
    today's default. Any other missing key stays missing (a change resume reports). Keys it has are kept as they
    are."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
    from ncm_train.repo_config import is_repo_saved, repo_defaults

    if stage == "generator" and is_repo_saved(saved):  # ncm-repo configs: no keys from before them
        config = OmegaConf.create(saved)
        for key in NEUTRAL_KEYS:
            if OmegaConf.select(config, key, default="__missing__") == "__missing__":
                OmegaConf.update(config, key, OmegaConf.select(repo_defaults(), key), force_add=True)
        return OmegaConf.to_container(config, resolve=True)
    config = OmegaConf.create(saved)
    defaults = stage_defaults(stage)
    fill = {**LEGACY_VALUES["shared"], **LEGACY_VALUES[stage],
            **{key: OmegaConf.select(defaults, key) for key in NEUTRAL_KEYS}}
    for key, value in fill.items():
        if OmegaConf.select(config, key, default="__missing__") == "__missing__":
            OmegaConf.update(config, key, value, force_add=True)
    return OmegaConf.to_container(config, resolve=True)


def finalize_config(config) -> DictConfig:
    """Fill in defaults and check a config given as a dict or DictConfig."""
    config = config if isinstance(config, DictConfig) else OmegaConf.create(config)
    stage = config.get("stage")
    from ncm_train.repo_config import finalize_repo_config, is_repo_config

    if is_repo_config(config):  # model.arch ncm-repo (M3): its own keys (ncm_train/repo_config.py)
        return finalize_repo_config(config)
    defaults = stage_defaults(stage)
    unknown = _unknown_keys(defaults, config)
    if unknown:
        raise ValueError(f"Unknown config keys for the {stage} stage: {', '.join(unknown)}")
    merged = OmegaConf.merge(defaults, config)
    missing = sorted(OmegaConf.missing_keys(merged))
    if missing:
        raise ValueError(f"Config is missing: {', '.join(missing)}")
    _validate(merged)
    return merged


def _number(config: DictConfig, key: str, *, minimum: float | None = None, above: float | None = None,
            maximum: float | None = None, whole: bool = False, optional: bool = False) -> None:
    """Check that `key` holds a number in range; the error names the key and the value."""
    value = OmegaConf.select(config, key)
    if value is None:
        if optional:
            return
        raise ValueError(f"{key} must be set")
    if whole:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{key} must be a whole number, got {value!r}")
    else:
        try:
            if isinstance(value, bool):
                raise TypeError
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a number, got {value!r}") from None
        if not math.isfinite(value):
            raise ValueError(f"{key} must be finite, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{key} must be at least {minimum}, got {value!r}")
    if above is not None and value <= above:
        raise ValueError(f"{key} must be greater than {above}, got {value!r}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{key} must be at most {maximum}, got {value!r}")


def _choice(config: DictConfig, key: str, choices: tuple[str, ...]) -> None:
    value = OmegaConf.select(config, key)
    if value not in choices:
        raise ValueError(f"{key} must be one of {', '.join(choices)}, got {value!r}")


def _validate(config: DictConfig) -> None:
    """Refuse values that would only fail (or silently misbehave) later. Every error names its key."""
    from ncm_train.data import SHORT_STORY_MODES, WINDOW_MODES
    from ncm_train.initialization import INIT_SCHEMES
    from ncm_train.runtime import PRECISIONS
    from ncm_train.schedule import SHAPES

    blocks = ["data", "data.window", "train", "train.lr", "train.optimizer", "log", "checkpoint", "eval", "upstream"]
    blocks += ["train.kmeans_init"] if config.stage == "tokenizer" else ["tokenizer", "train.corruption", "train.ema",
                                                                         "continuation"]
    for key in blocks:
        value = OmegaConf.select(config, key)
        if not isinstance(value, DictConfig):
            raise ValueError(f"{key} must be a mapping, got {value!r}")
    _number(config, "seed", minimum=0, whole=True)
    _choice(config, "data.window.mode", WINDOW_MODES)
    _choice(config, "data.window.short_stories", SHORT_STORY_MODES)
    padded = config.data.window.mode == "story_start" and config.data.window.short_stories == "pad"
    if padded and config.data.pad_token_id is None:
        raise ValueError("data.pad_token_id must be set when data.window.short_stories is pad")
    _number(config, "data.eos_token_id", minimum=0, whole=True)
    _number(config, "data.pad_token_id", minimum=0, whole=True, optional=True)
    if config.data.pad_token_id is not None and config.data.pad_token_id == config.data.eos_token_id:
        raise ValueError(
            f"data.pad_token_id must differ from data.eos_token_id (both are {config.data.eos_token_id}): "
            f"pad positions are told from text by the pad token's id"
        )

    # sizes and counts: whole numbers of at least 1
    for key in ("train.max_steps", "train.global_batch_size", "train.batch_size", "train.lr.warmup_steps",
                "eval.batch_size"):
        _number(config, key, minimum=1, whole=True)
    # whole numbers where 0 means off (every_steps) or all (keep, max_windows)
    for key in ("log.every_steps", "checkpoint.every_steps", "checkpoint.keep", "eval.every_steps",
                "eval.max_windows"):
        _number(config, key, minimum=0, whole=True)
    _number(config, "checkpoint.every_minutes", minimum=0)
    _number(config, "train.time_limit_minutes", minimum=0, optional=True)
    _number(config, "train.deadline_unix", minimum=0, optional=True)
    if not isinstance(OmegaConf.select(config, "checkpoint.keep_milestones", default=False), bool):
        raise ValueError("checkpoint.keep_milestones must be true or false, got "
                         f"{OmegaConf.select(config, 'checkpoint.keep_milestones')!r}")
    if not isinstance(OmegaConf.select(config, "train.compile"), bool):
        raise ValueError(f"train.compile must be true or false, got {OmegaConf.select(config, 'train.compile')!r}")
    # checked with compile off too (then they are not used): a typo should not wait for the day compile is on
    _choice(config, "train.compile_mode", COMPILE_MODES)
    _number(config, "train.compile_cache_limit", minimum=1, whole=True)
    allow = OmegaConf.select(config, "train.compile_allow_cudagraph_accumulation")
    if not isinstance(allow, bool):
        raise ValueError(f"train.compile_allow_cudagraph_accumulation must be true or false, got {allow!r}")
    _number(config, "train.grad_clip", minimum=0)
    _number(config, "train.lr.peak", above=0)
    _number(config, "train.lr.floor", minimum=0)
    _number(config, "train.optimizer.weight_decay", minimum=0)
    _number(config, "train.optimizer.eps", above=0)
    betas = OmegaConf.select(config, "train.optimizer.betas")
    if not isinstance(betas, ListConfig) or len(betas) != 2:
        raise ValueError(f"train.optimizer.betas must be two numbers, got {betas!r}")
    for index in (0, 1):
        _number(config, f"train.optimizer.betas.{index}", minimum=0)
        if float(betas[index]) >= 1:
            raise ValueError(f"train.optimizer.betas.{index} must be below 1, got {betas[index]!r}")
    _choice(config, "train.precision", PRECISIONS)
    _choice(config, "train.lr.shape", SHAPES)
    _choice(config, "train.init", INIT_SCHEMES)
    train = config.train
    if train.global_batch_size % train.batch_size != 0:
        raise ValueError(
            f"train.global_batch_size ({train.global_batch_size}) must be a multiple of "
            f"train.batch_size ({train.batch_size})"
        )
    # micro-batches per update of each process (WORLD_SIZE processes when launched by torchrun; an
    # indivisible split is refused by the trainer)
    from ncm_train.distributed import launched_world_size

    accumulation = max(1, train.global_batch_size // (train.batch_size * launched_world_size()))
    if (train.compile and train.compile_mode in CUDA_GRAPH_COMPILE_MODES and accumulation > 1
            and not train.compile_allow_cudagraph_accumulation):
        raise ValueError(
            f"train.compile_mode {train.compile_mode} records CUDA graphs, and with {accumulation} micro-batches "
            f"per update per process it is not yet known that their replays leave the accumulated gradients "
            f"intact. Run `ncm-train benchmark --check-grads` with this mode on the GPU; when its row says "
            f"`grads ok`, set train.compile_allow_cudagraph_accumulation=true. Or use compile_mode default or "
            f"max-autotune-no-cudagraphs, or a train.batch_size equal to train.global_batch_size"
        )
    if config.stage == "tokenizer":
        from ncm_train.tokenizer_trainer import EMA_ACCUMULATION_MODES

        _choice(config, "train.ema_accumulation", EMA_ACCUMULATION_MODES)
        if not isinstance(OmegaConf.select(config, "train.lean_quantizer"), bool):
            raise ValueError("train.lean_quantizer must be true or false, got "
                             f"{OmegaConf.select(config, 'train.lean_quantizer')!r}")
        if config.train.lean_quantizer and not config.train.quantizer_fp32:
            raise ValueError(
                "train.lean_quantizer needs train.quantizer_fp32: true: under autocast upstream's codebook EMA "
                "sums are rounded to FP16/BF16 and the lean FP32 sums would drift from them"
            )
        for key in ("train.fast_code_search", "train.prefetch_batches", "train.cudnn_benchmark"):
            if not isinstance(OmegaConf.select(config, key), bool):
                raise ValueError(f"{key} must be true or false, got {OmegaConf.select(config, key)!r}")
        if config.train.fast_code_search and not config.train.lean_quantizer:
            raise ValueError(
                "train.fast_code_search needs train.lean_quantizer: true: it replaces the nearest-code search of "
                "the lean quantizer forward (upstream's forward is not touched)"
            )
        _number(config, "train.kmeans_init.num_windows", minimum=1, whole=True)
        _number(config, "train.kmeans_init.iters", minimum=1, whole=True)
        _validate_packed(config)
    else:
        _number(config, "train.level0_unigram_windows", minimum=1, whole=True)
        for key in ("train.prefetch_batches", "train.level_attention", "train.flex_attention"):
            if not isinstance(OmegaConf.select(config, key), bool):
                raise ValueError(f"{key} must be true or false, got {OmegaConf.select(config, key)!r}")
        _number(config, "train.loss_chunk_windows", minimum=0, whole=True)
        if OmegaConf.select(config, "model.use_flex_attention", default=False):
            raise ValueError(
                "model.use_flex_attention must be false: the model block goes into checkpoints and the export, and "
                "upstream's FlexAttention path has no attention dropout. Use train.flex_attention=true (training "
                "only; evaluation and the export keep the default attention)")
        if config.train.level_attention and config.train.flex_attention:
            raise ValueError("train.level_attention and train.flex_attention are two ways to run the same attention: "
                             "set one of them")
        dropout = OmegaConf.select(config, "model.dropout", default=0.0)
        if config.train.flex_attention and (not isinstance(dropout, (int, float)) or float(dropout) != 0.0):
            raise ValueError(
                f"train.flex_attention needs model.dropout 0 (it is {dropout!r}): upstream's FlexAttention path "
                f"applies no attention dropout, while the default path drops attention weights at model.dropout in "
                f"training, so the two would train different models. Set model.dropout=0 for both to compare them")
        codes_dir = OmegaConf.select(config, "data.codes_dir")
        if codes_dir is not None and (not isinstance(codes_dir, str) or not codes_dir):
            raise ValueError(f"data.codes_dir must be a directory path or null, got {codes_dir!r}")
        init_from = OmegaConf.select(config, "train.init_from")
        if init_from is not None and (not isinstance(init_from, str) or not init_from):
            raise ValueError(f"train.init_from must be a path or null, got {init_from!r}")
        init_weights = OmegaConf.select(config, "train.init_from_weights")
        if init_weights not in (None, "ema", "raw"):
            raise ValueError(f"train.init_from_weights must be ema, raw or null, got {init_weights!r}")
        if init_weights is not None and init_from is None:
            raise ValueError(f"train.init_from_weights {init_weights} needs train.init_from (a run, checkpoint or "
                             f"export to start from); without it the run starts from random weights")
        _validate_continuation(config)
        _number(config, "train.corruption.start", minimum=0, maximum=1)
        _number(config, "train.corruption.end", minimum=0, maximum=1)
        _number(config, "train.loss_alpha")
        # checked with the EMA off too: a typo should not wait for the day it is on
        from ncm_train.weight_ema import DEVICES as EMA_DEVICES

        for key in ("train.ema.enabled", "train.ema.warmup"):
            if not isinstance(OmegaConf.select(config, key), bool):
                raise ValueError(f"{key} must be true or false, got {OmegaConf.select(config, key)!r}")
        _number(config, "train.ema.decay", minimum=0)
        if float(config.train.ema.decay) >= 1:
            raise ValueError(f"train.ema.decay must be below 1, got {config.train.ema.decay!r}")
        _choice(config, "train.ema.device", EMA_DEVICES)


PACKED_KEYS = {"train": None, "valid": None, "buffer_parts": 8, "updates_per_part": 25, "verify": True}


def _validate_packed(config: DictConfig) -> None:
    """`data.packed` (tokenizer stage): the pass folders of the M3 packed output, or null for the .bin files. Fills
    in the defaults of its optional keys."""
    packed = OmegaConf.select(config, "data.packed")
    if packed is None:
        for key in ("data.train_bin", "data.valid_bin"):
            value = OmegaConf.select(config, key)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{key} must be a file path (or set data.packed for the M3 packed output), "
                                 f"got {value!r}")
        return
    if not isinstance(packed, DictConfig):
        raise ValueError(f"data.packed must be a mapping or null, got {packed!r}")
    unknown = [str(key) for key in packed if key not in PACKED_KEYS]
    if unknown:
        raise ValueError(f"Unknown keys in data.packed: {', '.join(unknown)}; known: {', '.join(PACKED_KEYS)}")
    for key, default in PACKED_KEYS.items():
        if key not in packed and default is not None:
            packed[key] = default
    for split in ("train", "valid"):
        dirs = packed.get(split)
        if not isinstance(dirs, ListConfig) or not dirs or not all(isinstance(d, str) and d for d in dirs):
            raise ValueError(f"data.packed.{split} must be a non-empty list of pass folders, got {dirs!r}")
    for key in ("data.train_bin", "data.valid_bin"):
        if OmegaConf.select(config, key) is not None:
            raise ValueError(f"{key} must be null with data.packed: the windows come from the packed passes")
    _number(config, "data.packed.buffer_parts", minimum=1, whole=True)
    _number(config, "data.packed.updates_per_part", minimum=1, whole=True)
    if not isinstance(packed.verify, bool):
        raise ValueError(f"data.packed.verify must be true or false, got {packed.verify!r}")


def _validate_continuation(config: DictConfig) -> None:
    """The continuation block. What needs the tokenizer (the window length) is checked when the trainer builds."""
    enabled = OmegaConf.select(config, "continuation.enabled")
    if not isinstance(enabled, bool):
        raise ValueError(f"continuation.enabled must be true or false, got {enabled!r}")
    _number(config, "continuation.min_successor_tokens", minimum=1, whole=True, optional=True)
    _number(config, "continuation.short_prompt_fraction", minimum=0, maximum=1)
    _number(config, "continuation.min_prompt_tokens", minimum=1, whole=True)
    _number(config, "continuation.short_prompt_line_end", minimum=0, maximum=1)
    short = float(config.continuation.short_prompt_fraction) > 0
    if not enabled:
        if OmegaConf.select(config, "data.pairs_dir") is not None:
            raise ValueError("data.pairs_dir needs continuation.enabled: true (its pairs are a prompt and a target)")
        if OmegaConf.select(config, "checkpoint.keep_best_kinds") is not None:
            raise ValueError("checkpoint.keep_best_kinds needs data.pairs_dir (its validation pairs have kinds)")
        if short:
            raise ValueError("continuation.short_prompt_fraction needs continuation.enabled: true (short prompts are "
                             "prompts of continuation pairs)")
        return
    if short and OmegaConf.select(config, "model.prefix_pad_token_id") is None:
        raise ValueError("continuation.short_prompt_fraction needs model.prefix_pad_token_id: short prompts are padded "
                         "with it, and generation masks the prompt positions holding it")
    if short and int(config.continuation.min_prompt_tokens) >= int(OmegaConf.select(config, "model.prefix_len")):
        raise ValueError(f"continuation.min_prompt_tokens ({config.continuation.min_prompt_tokens}) must be below "
                         f"model.prefix_len ({OmegaConf.select(config, 'model.prefix_len')}): a short prompt is "
                         f"shorter than the window")
    if config.data.window.mode != "story_start":
        raise ValueError(f"continuation needs data.window.mode story_start (pairs of windows of one story), got "
                         f"{config.data.window.mode!r}")
    if not OmegaConf.select(config, "model.predict_level0", default=False):
        raise ValueError("continuation needs model.predict_level0: true: the first level of the next window is "
                         "predicted from the prompt, not drawn from the unigram")
    _number(config, "model.prefix_len", minimum=1, whole=True)
    if config.train.flex_attention:
        raise ValueError("continuation does not support train.flex_attention yet; use train.level_attention")
    _validate_pairs_dir(config)


def _validate_pairs_dir(config: DictConfig) -> None:
    """`data.pairs_dir`: pairs from files, for a continuation model whose prompts are padded and masked."""
    pairs_dir = OmegaConf.select(config, "data.pairs_dir")
    if pairs_dir is None:
        if OmegaConf.select(config, "checkpoint.keep_best_kinds") is not None:
            raise ValueError("checkpoint.keep_best_kinds needs data.pairs_dir (its validation pairs have kinds)")
        return
    if not isinstance(pairs_dir, str) or not pairs_dir:
        raise ValueError(f"data.pairs_dir must be a directory path or null, got {pairs_dir!r}")
    if OmegaConf.select(config, "model.prefix_pad_token_id") is None:
        raise ValueError("data.pairs_dir needs model.prefix_pad_token_id: its prompts are padded with it and masked")
    if config.data.pad_token_id is None:
        raise ValueError("data.pairs_dir needs data.pad_token_id: its targets are padded with it after the end token")
    kinds = OmegaConf.select(config, "checkpoint.keep_best_kinds")
    if kinds is not None:
        from ncm_train.pairs import KINDS

        names = list(kinds) if isinstance(kinds, ListConfig) else None
        if not names or any(name not in KINDS for name in names):
            raise ValueError(f"checkpoint.keep_best_kinds must be a list of {', '.join(KINDS)} or null, got {kinds!r}")
    if float(config.continuation.short_prompt_fraction) > 0:
        raise ValueError("data.pairs_dir takes every pair from its files; continuation.short_prompt_fraction (short "
                         "prompts cut from the .bin files) must be 0")


def _unknown_keys(defaults: DictConfig, config: DictConfig, prefix: str = "") -> list[str]:
    """Keys of `config` the defaults do not know; `_UPSTREAM_BLOCKS` may hold anything."""
    unknown = []
    for key in config:
        path = f"{prefix}{key}"
        if key not in defaults.keys():  # `in` alone hides keys whose default is ???
            unknown.append(path)
            continue
        if path in _UPSTREAM_BLOCKS or OmegaConf.is_missing(defaults, key):
            continue
        default, value = defaults[key], config[key]
        if isinstance(default, DictConfig) and isinstance(value, DictConfig):
            unknown += _unknown_keys(default, value, prefix=f"{path}.")
    return unknown


def accumulation_steps(config: DictConfig, world_size: int = 1) -> int:
    """Micro-batches per update when `world_size` processes each take `train.batch_size` windows of every
    micro-batch (see ncm_train/distributed.py); a clear error when they do not divide the global batch."""
    from ncm_train.distributed import accumulation_steps as split

    return split(int(config.train.global_batch_size), int(config.train.batch_size), int(world_size))
