"""The training config of the ncm-repo (M3) generator: `stage: generator` with `model.arch: ncm-repo` (or a
`model_file` holding such a block). `config.finalize_config` dispatches here; M2 / M2.1 generator configs are not
touched.

The model block comes from `model_file` (configs/m3/model_m3*.yaml; a relative path is taken from the training
config's folder when `load_config` reads a file, else from the working directory), with the config's own `model`
keys on top (e.g. `model.positions=centres` on the command line), completed by `repo_model.complete_model_block`.
The batch is set per phase (`train.phases`); there is no `train.batch_size` / `train.global_batch_size`."""

from __future__ import annotations

import copy
import math
from pathlib import Path

from omegaconf import DictConfig, ListConfig, OmegaConf

REPO_ARCH = "ncm-repo"
ATTENTIONS = ("flex", "dense", "split")
CHECKPOINTING = ("off", "selective", "full")
DATA_SOURCES = ("packed", "pairs_v2")
# the generation block of an ncm-repo export, read by the runtime (`export._repo_generation`)
REPO_GENERATION_KEYS = ("temperature", "top_k", "top_p", "max_context", "slide_tokens")

_REPO_DEFAULTS = """
stage: ???
task: ???
seed: 42
device: auto            # auto = cuda, then mps, then cpu
run_dir: ???
upstream:
  path: null            # null = $NCM_UPSTREAM, else vendor/ncm beside the package or in the working directory
model_file: null        # a YAML file with the ncm-repo model block (configs/m3/model_m3*.yaml); `model` keys go on top
model: ???
tokenizer:
  path: ???             # the frozen 32k compressor, an exported tokenizer.pt
generation:             # written into the export, read by the ncm-repo runtime
  temperature: 1.0
  top_k: 0
  top_p: 1.0
  max_context: 8192
  slide_tokens: null
data:
  source: packed        # packed | pairs_v2 (the fine-tune on pairs v2: its loader is not built yet)
  train: ???            # packed pass folders, or folders holding <stream>/pass-N (a list)
  valid: ???            # the validation split's, the same way
  eos_token_id: 0
  loader_seed: null     # the part order and the shuffle of the training split; null = seed
  valid_seed: 0         # the part order of the fixed validation subset
  buffer_parts: 16      # items are shuffled among the items of this many parts (the manifests' loader rule: >= 4);
                        # about buffer_parts + 2 decompressed parts are held in host memory (32 MB each at 8k)
  allow_repeats: false  # false: refuse phases that ask for more sequences than the packed passes hold
  verify: true          # check every part file's SHA-256 against its manifest when it is read
train:
  max_steps: null       # null = the phases' steps; else must equal them
  phases: ???           # [{name, seq_len, steps, global_batch_size, batch_size, checkpointing, eval_sequences,
                        #   eval_batch_size}], in order (2k, then 8k); the last phase's steps may be `auto`: as many
                        #   as the packed training passes hold after the phases before it
  stop_at_phase_end: false  # true: end the session at the end of each phase but the last (the checkpoint is
                            # written); a resume continues with the next phase
  grad_clip: 1.0
  precision: auto       # auto | bf16 | fp16 | fp32 (autocast is used on CUDA only)
  compile: false
  compile_mode: default
  compile_cache_limit: 64
  compile_allow_cudagraph_accumulation: false
  time_limit_minutes: null
  deadline_unix: null
  init: upstream        # upstream | normal; the context embedding is set from the compressor afterwards
  init_from: null       # an ncm-repo run, checkpoint or export to start from (fresh starts only; the fine-tune)
  init_from_weights: null  # null = its weight EMA when it has one, else its raw weights; ema | raw
  prefetch_batches: true
  attention: flex       # flex (FlexAttention, CUDA) | dense (the reference; short sequences) | split (the fallback)
  split_chunk: 1024     # split attention: query rows per chunk
  split_kernel: auto    # split attention kernel: auto | cpu | cuda | math (ncm_train/repo_attention.py)
  loss_chunk_windows: 8 # heads and cross-entropy this many windows at a time (each chunk recomputed in backward)
  corruption:
    start: 0.8
    end: 0.2
  loss_alpha: 0.0
  ema:
    enabled: false
    decay: 0.999
    warmup: true
    device: cpu
  lr:
    peak: ???
    floor: ???
    warmup_steps: ???
    shape: wsd          # wsd | cosine | linear | constant
    decay_steps: null   # wsd: the updates of the final linear decay; null = the last phase's steps
  optimizer:
    betas: [0.9, 0.95]
    weight_decay: ???
    eps: 1.0e-8
    decay_1d: false     # the context embedding is never decayed
log:
  every_steps: 50
checkpoint:
  every_steps: 1000
  every_minutes: 30
  keep: 2
  keep_milestones: false
eval:
  every_steps: 1000     # 0 = no evaluation during training
bench:                  # `ncm-train m3-bench` (ncm_train/repo_benchmark.py)
  warmup_steps: 2
  steps: 5
  variants: []          # [{name, overrides: [key=value, ...]}]; none = the config as it is
"""

_PHASE_DEFAULTS = {"name": None, "checkpointing": "off", "eval_sequences": 256, "eval_batch_size": 1}
_PHASE_REQUIRED = ("seq_len", "steps", "global_batch_size", "batch_size")


def repo_defaults() -> DictConfig:
    return OmegaConf.create(_REPO_DEFAULTS)


def is_repo_config(config) -> bool:
    """A generator config of the ncm-repo architecture (`model.arch: ncm-repo` or a `model_file`)."""
    if config.get("stage") != "generator":
        return False
    return OmegaConf.select(config, "model.arch") == REPO_ARCH or bool(config.get("model_file"))


def is_repo_saved(saved: dict) -> bool:
    return (saved.get("model") or {}).get("arch") == REPO_ARCH


def resolve_model_file(config: DictConfig, base: Path | None = None) -> None:
    """Make a relative `model_file` absolute: from `base` (the training config's folder) when the file is there,
    else from the working directory."""
    name = config.get("model_file")
    if not name:
        return
    path = Path(str(name)).expanduser()
    if not path.is_absolute():
        path = base / path if base is not None and (base / path).is_file() else Path.cwd() / path
    config.model_file = str(path.resolve())


def finalize_repo_config(config: DictConfig) -> DictConfig:
    from ncm_train.config import _unknown_keys

    config = copy.deepcopy(config)
    if config.get("model_file"):
        path = Path(str(config.model_file)).expanduser()
        if not path.is_file():
            raise ValueError(f"model_file {path} does not exist")
        content = OmegaConf.load(path)
        if "model" not in content:
            raise ValueError(f"model_file {path} has no model block")
        given = config.get("model") if isinstance(config.get("model"), DictConfig) else OmegaConf.create({})
        config.model = OmegaConf.merge(content.model, given)
    defaults = repo_defaults()
    unknown = [key for key in _unknown_keys(defaults, config) if not key.startswith(("bench.variants",))]
    if unknown:
        raise ValueError(f"Unknown config keys for an ncm-repo generator: {', '.join(unknown)}")
    merged = OmegaConf.merge(defaults, config)
    if merged.train.phases == "???" or OmegaConf.is_missing(merged.train, "phases"):
        raise ValueError("Config is missing: train.phases")
    merged.train.phases = [_complete_phase(phase, index) for index, phase in enumerate(merged.train.phases)]
    _resolve_auto_steps(merged)
    total = sum(int(phase.steps) for phase in merged.train.phases)
    if merged.train.max_steps is None:
        merged.train.max_steps = total
    missing = sorted(OmegaConf.missing_keys(merged))
    if missing:
        raise ValueError(f"Config is missing: {', '.join(missing)}")
    from ncm_train.repo_model import complete_model_block

    merged.model = complete_model_block(merged.model)
    _validate_repo(merged, total)
    return merged


def _resolve_auto_steps(config: DictConfig) -> None:
    """`steps: auto` in the last phase: as many updates as the packed training passes hold after the phases before it
    (`repo_data.phase_capacity`, exactly as the loader reads them). Reads the manifests of `data.train`."""
    phases = config.train.phases
    autos = [index for index, phase in enumerate(phases) if phase.steps == "auto"]
    if not autos:
        return
    if autos != [len(phases) - 1]:
        raise ValueError("only the last phase's steps may be auto")
    for phase in phases[:-1]:
        if isinstance(phase.steps, bool) or not isinstance(phase.steps, int):
            raise ValueError(f"train.phases: steps must be whole numbers before an auto phase, got {phase.steps!r}")
    from ncm_train.repo_data import PackedSplit, phase_capacity

    train = config.data.train
    seed = int(config.seed) if config.data.loader_seed is None else int(config.data.loader_seed)
    split = PackedSplit([train] if isinstance(train, str) else list(train), seed,
                        buffer_parts=int(config.data.buffer_parts), verify=False)
    last = phases[-1]
    phases[-1].steps = 0
    items = phase_capacity(split, phases)
    steps = items // int(last.global_batch_size)
    if steps < 1:
        raise ValueError(f"train.phases.{len(phases) - 1}.steps auto: the packed training passes hold no full update "
                         f"after the phases before it")
    phases[-1].steps = steps


def _complete_phase(phase, index: int) -> DictConfig:
    if not isinstance(phase, DictConfig):
        raise ValueError(f"train.phases.{index} must be a mapping, got {phase!r}")
    unknown = sorted(set(phase.keys()) - set(_PHASE_REQUIRED) - set(_PHASE_DEFAULTS))
    if unknown:
        raise ValueError(f"train.phases.{index} does not take {', '.join(unknown)}")
    missing = [key for key in _PHASE_REQUIRED if key not in phase]
    if missing:
        raise ValueError(f"train.phases.{index} lacks {', '.join(missing)}")
    complete = OmegaConf.merge(OmegaConf.create(_PHASE_DEFAULTS), phase)
    if complete.checkpointing is False:  # YAML reads a bare `off` as false
        complete.checkpointing = "off"
    if complete.name is None:
        complete.name = f"{int(complete.seq_len) // 1024}k" if int(complete.seq_len) % 1024 == 0 \
            else str(complete.seq_len)
    return complete


def _validate_repo(config: DictConfig, total_steps: int) -> None:
    from ncm_train.config import COMPILE_MODES, CUDA_GRAPH_COMPILE_MODES, _choice, _number
    from ncm_train.distributed import launched_world_size
    from ncm_train.initialization import INIT_SCHEMES
    from ncm_train.runtime import PRECISIONS
    from ncm_train.schedule import REPO_SHAPES
    from ncm_train.weight_ema import DEVICES as EMA_DEVICES

    for key in ("data", "train", "train.lr", "train.optimizer", "train.corruption", "train.ema", "log", "checkpoint",
                "eval", "upstream", "tokenizer", "generation", "bench"):
        if not isinstance(OmegaConf.select(config, key), DictConfig):
            raise ValueError(f"{key} must be a mapping, got {OmegaConf.select(config, key)!r}")
    _number(config, "seed", minimum=0, whole=True)
    _choice(config, "data.source", DATA_SOURCES)
    for key in ("data.train", "data.valid"):
        value = OmegaConf.select(config, key)
        if isinstance(value, str):
            OmegaConf.update(config, key, [value])
        elif not isinstance(value, ListConfig) or not value or not all(isinstance(v, str) and v for v in value):
            raise ValueError(f"{key} must be a packed folder or a list of them, got {value!r}")
    _number(config, "data.eos_token_id", minimum=0, whole=True)
    _number(config, "data.loader_seed", minimum=0, whole=True, optional=True)
    _number(config, "data.valid_seed", minimum=0, whole=True)
    _number(config, "data.buffer_parts", minimum=1, whole=True)
    for key in ("data.verify", "data.allow_repeats", "train.stop_at_phase_end", "train.compile",
                "train.prefetch_batches",
                "train.compile_allow_cudagraph_accumulation", "train.ema.enabled", "train.ema.warmup",
                "checkpoint.keep_milestones"):
        if not isinstance(OmegaConf.select(config, key), bool):
            raise ValueError(f"{key} must be true or false, got {OmegaConf.select(config, key)!r}")
    phases = config.train.phases
    if not isinstance(phases, ListConfig) or not phases:
        raise ValueError("train.phases must be a non-empty list")
    world = launched_world_size()
    names = []
    for index, phase in enumerate(phases):
        prefix = f"train.phases.{index}"
        for key in ("seq_len", "steps", "global_batch_size", "batch_size", "eval_batch_size"):
            _number(config, f"{prefix}.{key}", minimum=1, whole=True)
        _number(config, f"{prefix}.eval_sequences", minimum=0, whole=True)
        _choice(config, f"{prefix}.checkpointing", CHECKPOINTING)
        if int(phase.global_batch_size) % (int(phase.batch_size) * world):
            raise ValueError(f"{prefix}.global_batch_size ({phase.global_batch_size}) must be a multiple of "
                             f"{prefix}.batch_size ({phase.batch_size}) x {world} process(es)")
        accumulation = int(phase.global_batch_size) // (int(phase.batch_size) * world)
        if (config.train.compile and config.train.compile_mode in CUDA_GRAPH_COMPILE_MODES and accumulation > 1
                and not config.train.compile_allow_cudagraph_accumulation):
            raise ValueError(f"train.compile_mode {config.train.compile_mode} records CUDA graphs; with {accumulation} "
                             f"micro-batches per update in {prefix} set train.compile_allow_cudagraph_accumulation "
                             f"after `ncm-train m3-bench --check-grads` on the GPU, or use another compile_mode")
        names.append(str(phase.name))
    if len(set(names)) != len(names):
        raise ValueError(f"train.phases need distinct names, got {names}")
    _number(config, "train.max_steps", minimum=1, whole=True)
    if int(config.train.max_steps) != total_steps:
        raise ValueError(f"train.max_steps ({config.train.max_steps}) must equal the phases' steps ({total_steps}); "
                         f"leave it out to take theirs")
    _number(config, "train.grad_clip", minimum=0)
    _choice(config, "train.precision", PRECISIONS)
    _choice(config, "train.compile_mode", COMPILE_MODES)
    _number(config, "train.compile_cache_limit", minimum=1, whole=True)
    _number(config, "train.time_limit_minutes", minimum=0, optional=True)
    _number(config, "train.deadline_unix", minimum=0, optional=True)
    _choice(config, "train.init", INIT_SCHEMES)
    init_from = OmegaConf.select(config, "train.init_from")
    if init_from is not None and (not isinstance(init_from, str) or not init_from):
        raise ValueError(f"train.init_from must be a path or null, got {init_from!r}")
    weights = OmegaConf.select(config, "train.init_from_weights")
    if weights not in (None, "ema", "raw"):
        raise ValueError(f"train.init_from_weights must be ema, raw or null, got {weights!r}")
    if weights is not None and init_from is None:
        raise ValueError("train.init_from_weights needs train.init_from")
    _choice(config, "train.attention", ATTENTIONS)
    _number(config, "train.split_chunk", minimum=1, whole=True)
    from ncm_train.repo_attention import KERNELS

    _choice(config, "train.split_kernel", KERNELS)
    _number(config, "train.loss_chunk_windows", minimum=1, whole=True)
    _number(config, "train.corruption.start", minimum=0, maximum=1)
    _number(config, "train.corruption.end", minimum=0, maximum=1)
    _number(config, "train.loss_alpha")
    _number(config, "train.ema.decay", minimum=0)
    if float(config.train.ema.decay) >= 1:
        raise ValueError(f"train.ema.decay must be below 1, got {config.train.ema.decay!r}")
    _choice(config, "train.ema.device", EMA_DEVICES)
    _number(config, "train.lr.peak", above=0)
    _number(config, "train.lr.floor", minimum=0)
    _number(config, "train.lr.warmup_steps", minimum=1, whole=True)
    _choice(config, "train.lr.shape", REPO_SHAPES)
    _number(config, "train.lr.decay_steps", minimum=0, whole=True, optional=True)
    _number(config, "train.optimizer.weight_decay", minimum=0)
    _number(config, "train.optimizer.eps", above=0)
    betas = OmegaConf.select(config, "train.optimizer.betas")
    if not isinstance(betas, ListConfig) or len(betas) != 2 or not all(0 <= float(b) < 1 for b in betas):
        raise ValueError(f"train.optimizer.betas must be two numbers in [0, 1), got {betas!r}")
    if not isinstance(config.train.optimizer.decay_1d, bool):
        raise ValueError("train.optimizer.decay_1d must be true or false")
    for key in ("log.every_steps", "checkpoint.every_steps", "checkpoint.keep", "eval.every_steps",
                "bench.warmup_steps"):
        _number(config, key, minimum=0, whole=True)
    _number(config, "bench.steps", minimum=1, whole=True)
    _number(config, "checkpoint.every_minutes", minimum=0)
    unknown = sorted(set(config.generation.keys()) - set(REPO_GENERATION_KEYS) - {"cfg_scale"})
    if unknown:
        raise ValueError(f"generation.{unknown[0]}: the ncm-repo runtime reads only {', '.join(REPO_GENERATION_KEYS)}")
    if float(config.generation.get("cfg_scale", 0.0) or 0.0) != 0.0:
        raise ValueError("generation.cfg_scale: the ncm-repo runtime has no classifier-free guidance; set it to 0")
    variants = config.bench.variants
    if not isinstance(variants, ListConfig):
        raise ValueError("bench.variants must be a list")
    for index, variant in enumerate(variants):
        if not isinstance(variant, DictConfig) or set(variant.keys()) - {"name", "overrides"} or "name" not in variant:
            raise ValueError(f"bench.variants.{index} must be {{name, overrides: [key=value, ...]}}")
    dropout = float(config.model.attention_dropout)
    if config.train.attention in ("flex", "split") and dropout > 0:
        raise ValueError(f"train.attention {config.train.attention} has no attention dropout: model.attention_dropout "
                         f"must be 0 (it is {dropout}); use train.attention dense")
    if not math.isfinite(float(config.train.lr.peak)):
        raise ValueError("train.lr.peak must be finite")
