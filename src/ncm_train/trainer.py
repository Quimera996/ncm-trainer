"""The training loop both stages share: schedule, accumulation, clipping, logging, checkpoints, resume."""

from __future__ import annotations

import contextlib
import json
import math
import os
import time
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from ncm_train import distributed
from ncm_train.checkpoint import (
    atomic_save,
    checkpoint_path,
    cpu_state,
    latest_checkpoint,
    list_checkpoints,
    load_checkpoint,
    prune_checkpoints,
    remove_stale_temporaries,
)
from ncm_train.config import COMPILE_KEYS, CUDA_GRAPH_COMPILE_MODES, SPEED_KEYS, accumulation_steps, with_defaults
from ncm_train.data import BatchPrefetcher, batch_to
from ncm_train.runtime import cudnn_benchmark_during, pick_precision, release_cached_memory, seed_step
from ncm_train.schedule import learning_rate
from ncm_train.upstream import upstream_record, use_upstream, warn_if_other_commit

CHECKPOINT_FORMAT = 1
# Not compared on resume: they bound one session and are expected to differ between sessions.
SESSION_KEYS = ("train.time_limit_minutes", "train.deadline_unix")


def wall_clock() -> float:
    """Seconds since 1970: what `train.deadline_unix` is compared with (a hook the tests replace)."""
    return time.time()


EVAL_LOG_NAME = "evals.jsonl"  # where `ncm-train evaluate --eval-log` writes on Modal; always checked for a step


class MetricsLog:
    """Appends one JSON object per line; every record is flushed so a crash loses nothing.

    The file holds one attempt per update: a fresh start moves an older file aside, a resume drops
    the records written after the checkpoint it continues from.

    A log that is not `enabled` (in every training process but the first) writes, moves and removes
    nothing; it still reads.
    """

    def __init__(self, path: Path, enabled: bool = True):
        self.path = Path(path)
        self.enabled = enabled
        if enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict) -> None:
        """Append one record as strict JSON: a value that is not finite is written as null."""
        if not self.enabled:
            return
        with open(self.path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(_strict(record), allow_nan=False) + "\n")

    def records(self) -> list[dict]:
        """Every record of the file (lines that are not a JSON object are left out)."""
        if not self.path.is_file():
            return []
        records = []
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                records.append(record)
        return records

    def rotate(self) -> Path | None:
        """Move an existing file to the first free `<name>.N`; it is kept, not deleted."""
        if not self.enabled or not self.path.is_file():
            return None
        number = 1
        while (aside := self.path.with_name(f"{self.path.name}.{number}")).exists():
            number += 1
        os.replace(self.path, aside)
        return aside

    def drop_after(self, step: int) -> tuple[int, int]:
        """Remove the records of updates after `step`, and lines that are not a JSON object (a torn
        last line after a full disk or a killed session). Returns how many of each were removed."""
        if not self.enabled or not self.path.is_file():
            return 0, 0
        lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
        kept, later, unreadable = [], 0, 0
        for line in lines:
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("not an object")
            except ValueError:
                unreadable += 1
                continue
            if record.get("step", 0) > step:
                later += 1
            else:
                kept.append(line)
        if later or unreadable:
            temporary = self.path.with_name(self.path.name + ".tmp")
            temporary.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
            os.replace(temporary, self.path)
        return later, unreadable


def _strict(value):
    """`value` with every non-finite float replaced by None, so it serialises as strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _strict(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict(item) for item in value]
    return value


def _changed_keys(old, new, prefix: str = "") -> list[tuple[str, object, object]]:
    """(key, old value, new value) of every config value that differs."""
    if isinstance(old, dict) and isinstance(new, dict):
        changed = []
        for key in sorted(set(old) | set(new)):
            changed += _changed_keys(old.get(key), new.get(key), f"{prefix}{key}.")
        return changed
    return [] if old == new else [(prefix.rstrip("."), old, new)]


def _broken_tensors(module: torch.nn.Module, state: dict) -> list[str]:
    """Names of the tensors of `state` that training has ruined: a NaN anywhere, or an infinity in a
    parameter. Buffers may hold infinities by design (upstream's attention mask is 0 / -inf)."""
    parameters = {name for name, _ in module.named_parameters()}
    return [
        name for name, tensor in state.items()
        if tensor.is_floating_point()
        and bool(torch.isnan(tensor).any() or (name in parameters and torch.isinf(tensor).any()))
    ]


def raise_recompile_limits(limit: int) -> None:
    """Raise dynamo's per-function and accumulated recompile limits to at least `limit` (never lower them).

    The limits are process-wide. With the default of 8, a function compiled once per shape it meets
    stops being compiled after the 8th and runs eager from then on: upstream's tokenizer quantizer calls
    its per-level helpers once per level (12 levels at TinyStories size). Upstream's generation code
    raises the same limits before it compiles (vendor/ncm/utils/generation.py)."""
    import torch._dynamo.config as dynamo_config

    # torch 2.15 names them recompile_limit / accumulated_recompile_limit; cache_size_limit is the old alias
    for new, old in (("recompile_limit", "cache_size_limit"),
                     ("accumulated_recompile_limit", "accumulated_cache_size_limit")):
        name = new if hasattr(dynamo_config, new) else old
        setattr(dynamo_config, name, max(int(getattr(dynamo_config, name)), int(limit)))


def compile_model(model: torch.nn.Module, config: DictConfig, dynamic: bool | None = None):
    """`torch.compile(model, mode=train.compile_mode)` after raising the recompile limits to
    `train.compile_cache_limit`.

    In the CUDA-graph modes every call starts a new CUDA-graph step
    (`torch.compiler.cudagraph_mark_step_begin`). A new step lets the CUDA graphs overwrite the outputs of
    the previous one. The trainer calls the compiled model once per micro-batch, runs that micro-batch's
    backward before the next call and turns every output into new tensors within its micro-batch (the
    loss, the logged sums), so each call is a step of its own. Without the mark, cudagraph trees guess the
    boundary (a new compiled call after a backward); the mark makes it explicit, also when graph breaks
    split one forward into several graphs. Evaluation calls the uncompiled model, so it never meets the
    CUDA graphs. Not verified: that a replay leaves the gradients of an earlier micro-batch of the same
    update intact (they may live in memory the graphs own), so the config refuses these modes with
    accumulation unless `train.compile_allow_cudagraph_accumulation`, which `ncm-train benchmark
    --check-grads` on the GPU is there to justify."""
    raise_recompile_limits(int(config.train.compile_cache_limit))
    mode = str(config.train.compile_mode)
    compiled = torch.compile(model, mode=mode, **({} if dynamic is None else {"dynamic": dynamic}))
    if mode not in CUDA_GRAPH_COMPILE_MODES:  # on CUDA; inductor records no CUDA graph elsewhere
        return compiled

    def forward(*args, **kwargs):
        torch.compiler.cudagraph_mark_step_begin()
        return compiled(*args, **kwargs)

    return forward


class Trainer:
    """Base class. A stage implements `build`, `micro_batch_loss`, `evaluate` and the state hooks."""

    stage: str = ""
    positions_name: str = "positions"
    # whether the next micro-batch may be prepared ahead from `host_batch` (`train.prefetch_batches`): `host_batch`
    # depends on nothing but its arguments; a stage that overrides `train_batch` leaves this False
    prefetches_windows: bool = False
    # whether the windows (and corruption draws) of an update are drawn for the whole update and cut into
    # micro-batches, so they do not change with train.batch_size (the generator with data.pairs_dir); else they are
    # drawn per micro-batch
    draws_per_update: bool = False
    # whether `forward_model` returns the input of the heads rather than the logits (the generator's chunked loss);
    # set when the training module is made, False inside `eager_reference`
    loss_from_hidden: bool = False
    # torch.compile's `dynamic` (None: torch's default, shapes made dynamic after a change of shape)
    compile_dynamic: bool | None = None

    def __init__(self, config: DictConfig, resume: bool = False, evaluate_only: bool = False):
        """`evaluate_only` builds the model for `evaluate_checkpoint`: no checkpoint is restored, no
        fresh start is made, nothing in the run directory is moved, removed or rewritten.

        Launched as several processes (torchrun, see ncm_train/distributed.py) each process trains on its
        share of every micro-batch; process 0 alone writes to the run directory."""
        self.config = config
        self.evaluate_only = evaluate_only
        if evaluate_only and distributed.launched_world_size() > 1:
            raise ValueError("evaluation runs in one process: start it without torchrun")
        use_upstream(config.upstream.path)
        self.upstream = upstream_record()  # the checkout and commit this session trains with
        # checked before a process group starts: every process stops with this error, none waits for another
        self.accumulation = self.initial_accumulation(distributed.planned_processes().world_size)
        self.processes, self.device = distributed.setup(str(config.device))
        if self.processes.enabled and self.processes.is_main and self.device.type == "cpu":
            print(f"[{self.stage}] {self.processes.world_size} CPU processes share one random stream: their dropout "
                  f"masks repeat each other (CPU processes are for tests; on CUDA each GPU draws its own)", flush=True)
        self.precision = pick_precision(config.train.precision, self.device)
        self.run_dir = Path(config.run_dir)
        self.checkpoint_dir = self.run_dir / "checkpoints"
        main = self.processes.is_main
        self.log = MetricsLog(self.run_dir / "metrics.jsonl", enabled=main)
        # eval records written beside a training session
        self.eval_log = MetricsLog(self.run_dir / EVAL_LOG_NAME, enabled=main)
        self.step = 0
        self.elapsed_seconds = 0.0  # training time of earlier sessions of this run
        self._session_start: float | None = None
        self.skipped_updates = 0  # optimizer steps the FP16 gradient scaler skipped in this session
        self._prefetcher: BatchPrefetcher | None = None  # set during `fit` when the stage prefetches

        # process 0's view of the run directory decides for all processes
        existing = distributed.broadcast_object(latest_checkpoint(self.checkpoint_dir), self.processes)
        if evaluate_only:
            if existing is None:
                raise FileNotFoundError(f"{self.checkpoint_dir} holds no checkpoint to evaluate")
        elif existing is not None and not resume:
            raise FileExistsError(
                f"{self.checkpoint_dir} already holds checkpoints. Pass --resume to continue that run, "
                f"or choose another run_dir."
            )
        elif main:
            remove_stale_temporaries(self.checkpoint_dir)
        torch.manual_seed(int(config.seed))  # weight initialisation
        self.model: torch.nn.Module
        self.positions_per_window: int
        self.build()
        self.optimizer = self._build_optimizer()
        self.scaler = torch.amp.GradScaler(
            "cuda" if self.device.type == "cuda" else "cpu", enabled=self.precision.needs_grad_scaler
        )
        if evaluate_only:
            self.forward_model = self.model
            return
        module = self.training_module()
        self.forward_model = compile_model(module, config, self.compile_dynamic) if config.train.compile else module
        if existing is not None:
            self._restore(existing)
        else:
            for log in (self.log, self.eval_log):
                aside = log.rotate()
                if aside is not None:
                    print(f"[{self.stage}] fresh start: the earlier {log.path.name} was moved to {aside}", flush=True)
            self.on_fresh_start()
        if self.processes.enabled:
            # every process starts from process 0's weights and buffers (a k-means initialisation on CUDA
            # need not be bit-identical between GPUs; after a resume they are equal already)
            distributed.broadcast_module(self.model)

    # --- what a stage provides -------------------------------------------------------------------

    def initial_accumulation(self, world_size: int) -> int:
        """Micro-batches per update (checked before the process group starts): `train.global_batch_size` over
        `train.batch_size` x processes. A stage whose batch changes during the run (the ncm-repo phases) checks every
        setting here and returns the first one's."""
        return accumulation_steps(self.config, world_size)

    def batch_plan(self, step: int) -> tuple[int, int]:
        """(physical batch per process, micro-batches) of update `step`: the config's, the same for every update."""
        del step
        return int(self.config.train.batch_size), self.accumulation

    def update_units(self, step: int) -> tuple[float, float]:
        """(windows, positions) one update trains, for the logged rates (`windows_per_s`, `<positions>_per_s`)."""
        del step
        windows = float(self.config.train.global_batch_size)
        return windows, windows * self.positions_per_window

    def checkpoint_due(self, step: int) -> bool:
        """A checkpoint the stage wants after update `step` (`self.step` already counts it) besides the config's."""
        del step
        return False

    def evaluation_due(self, step: int) -> bool:
        """An evaluation the stage wants after update `step` besides `eval.every_steps` (0 turns both off)."""
        del step
        return False

    def stop_session(self) -> str | None:
        """After the update's checkpoint and evaluation: a reason to end this session here (a checkpoint of this
        update was written when `checkpoint_due` said so), or None to go on."""
        return None

    def parameter_groups(self) -> list[dict]:
        """The optimizer's parameter groups, each with its `weight_decay`: all trainable parameters
        (`train.optimizer.decay_1d`), or matrices decayed and 1-D parameters not."""
        options = self.config.train.optimizer
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        if options.decay_1d:
            return [{"params": trainable, "weight_decay": float(options.weight_decay)}]
        return [
            {"params": [p for p in trainable if p.dim() >= 2], "weight_decay": float(options.weight_decay)},
            {"params": [p for p in trainable if p.dim() < 2], "weight_decay": 0.0},
        ]

    def build(self) -> None:
        """Create `self.model` (on `self.device`), `self.train_windows`, `self.valid_windows`,
        `self.positions_per_window`."""
        raise NotImplementedError

    def training_module(self) -> torch.nn.Module:
        """What the training forward runs (compiled with `train.compile`): the model, unless a stage runs it through
        a module of its own. `self.model` stays the model: evaluation, checkpoints and the export use it."""
        return self.model

    @contextlib.contextmanager
    def eager_reference(self):
        """For the block, the update as the model itself computes it, eagerly: `forward_model` is the model (not
        compiled, no stage options such as level attention or the chunked loss). `ncm-train benchmark
        --check-grads` compares the training forward with it."""
        saved = self.forward_model, self.loss_from_hidden
        self.forward_model, self.loss_from_hidden = self.model, False
        try:
            yield
        finally:
            self.forward_model, self.loss_from_hidden = saved

    def training_settings(self):
        """The process-wide settings of the training loop, for the block (`fit`, and the gradient check of
        `ncm-train benchmark`): `train.cudnn_benchmark` (tokenizer, CUDA), put back afterwards."""
        return cudnn_benchmark_during(bool(self.config.train.get("cudnn_benchmark", False)), self.device)

    def train_indices(self, step: int, micro: int, batch_size: int):
        """Indices of this process's windows of micro-batch `micro` of update `step`: with N processes its
        part of the `batch_size` x N windows one process with that batch draws (see ncm_train/distributed.py)."""
        world_size = self.processes.world_size
        indices = self.train_windows.sample_indices(int(self.config.seed), step, micro, batch_size * world_size)
        return distributed.process_rows(indices, self.processes)

    def host_batch(self, step: int, micro: int, batch_size: int):
        """The token windows of micro-batch `micro` of update `step` (this process's part of them when there
        are several), in host memory. Depends on nothing but its arguments (the window sampling is
        stateless), so it may run ahead of the update that uses it."""
        if self.processes.enabled:
            windows = self.train_windows.get(self.train_indices(step, micro, batch_size))
        else:
            windows = self.train_windows.sample(int(self.config.seed), step, micro, batch_size)
        return torch.from_numpy(windows)

    def train_batch(self, step: int, micro: int, batch_size: int):
        """The input of micro-batch `micro` of update `step` on the device: what `host_batch` gives (the token
        windows of this process's part of the micro-batch; the generator adds its corruption draws). During `fit`
        with `prefetch_batches` it was prepared while the previous micro-batch ran (`BatchPrefetcher`), and the
        micro-batch after this one starts now."""
        if self._prefetcher is not None:
            return self._prefetcher.take(step, micro, batch_size)
        return batch_to(self.host_batch(step, micro, batch_size), self.device)

    def micro_batch_loss(self, tokens: torch.Tensor, step: int, micro: int) -> tuple[torch.Tensor, dict]:
        """Loss of one physical batch (what `train_batch` returned) and the scalar tensors to log with it."""
        raise NotImplementedError

    def evaluate(self) -> dict:
        raise NotImplementedError

    def on_fresh_start(self) -> None:
        """Runs once, before the first update of a run that is not resumed."""

    def extra_state(self) -> dict:
        return {}

    def load_extra_state(self, state: dict) -> None:
        del state

    def after_update(self) -> None:
        """Runs once per update, after the optimizer step and before the update is logged, saved or
        evaluated (every process calls it; `self.step` already counts the update)."""

    def synchronize_state(self) -> None:
        """With several processes, before a checkpoint: make state that each process keeps for its own
        part of the batch the same in all of them (every process calls it)."""

    # --- optimizer ---------------------------------------------------------------------------------

    def _group_weight_decays(self) -> list[float]:
        """Weight decay of each parameter group, as `parameter_groups` made them (the config's values)."""
        return list(self._weight_decays)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        groups = self.parameter_groups()
        self._weight_decays = [float(group.pop("weight_decay")) for group in groups]
        optimizer = torch.optim.AdamW(groups, lr=float(self.config.train.lr.peak))
        self._apply_optimizer_config(optimizer)
        return optimizer

    def _apply_optimizer_config(self, optimizer: torch.optim.Optimizer) -> None:
        """Write the config's weight decay, betas and eps into the parameter groups, and choose the
        fused implementation by the device in use.

        Also called after a resume: `load_state_dict` restores what the checkpoint saved, but the
        config is the source of truth for the hyperparameters, and a checkpoint written on MPS or
        CPU must not switch the fused implementation off on CUDA.
        """
        options = self.config.train.optimizer
        for group, weight_decay in zip(optimizer.param_groups, self._group_weight_decays(), strict=True):
            group["weight_decay"] = weight_decay
            group["betas"] = (float(options.betas[0]), float(options.betas[1]))
            group["eps"] = float(options.eps)
            group["fused"] = self._use_fused()

    def _use_fused(self) -> bool:
        """The fused AdamW implementation is used on CUDA."""
        return self.device.type == "cuda"

    def _load_optimizer_state(self, state: dict) -> None:
        """Load a checkpoint's optimizer state for the device and implementation in use now.

        torch places each parameter's `step` counter by the `fused` flag of the *saved* group: on the
        parameter's device when it was fused, left where it was (the CPU) otherwise. A checkpoint
        written without the fused implementation and resumed with it would leave CPU counters next
        to GPU parameters, which fused AdamW rejects. So the saved groups get the current flag before
        loading, and the counters are put where the implementation in use keeps them: on the
        parameter's device when fused, on the CPU otherwise.
        """
        fused = self._use_fused()
        for group in state["param_groups"]:
            group["fused"] = fused
        self.optimizer.load_state_dict(state)
        self._apply_optimizer_config(self.optimizer)  # not the hyperparameters saved with the state
        for group in self.optimizer.param_groups:
            for parameter in group["params"]:
                slot = self.optimizer.state.get(parameter)
                if slot and torch.is_tensor(slot.get("step")):
                    slot["step"] = slot["step"].to(device=parameter.device if fused else "cpu", dtype=torch.float32)

    def _learning_rate(self, step: int) -> float:
        lr = self.config.train.lr
        return learning_rate(
            step,
            peak=float(lr.peak),
            floor=float(lr.floor),
            warmup_steps=int(lr.warmup_steps),
            max_steps=int(self.config.train.max_steps),
            shape=str(lr.shape),
        )

    def _elapsed(self) -> float:
        running = 0.0 if self._session_start is None else time.perf_counter() - self._session_start
        return self.elapsed_seconds + running

    # --- checkpoints -------------------------------------------------------------------------------

    def save_checkpoint(self) -> Path:
        """Write the checkpoint of the current update and prune older ones.

        Refuses, before anything is written or pruned, when a weight is not finite or a buffer holds
        a NaN: such a file would become the newest checkpoint and could push a good one out.

        With several processes every process calls it: their state is made the same
        (`synchronize_state`) and checked (it is the same everywhere, so all refuse together), process 0
        writes, and the others wait until it has.
        """
        if self.processes.enabled:
            self.synchronize_state()
        broken = _broken_tensors(self.model, self.model.state_dict())
        if broken:
            shown = ", ".join(broken[:5]) + (f" and {len(broken) - 5} more" if len(broken) > 5 else "")
            raise FloatingPointError(
                f"Refusing to checkpoint update {self.step}: non-finite values in {shown}. "
                f"No file was written and no older checkpoint was removed."
            )
        path = checkpoint_path(self.checkpoint_dir, self.step)
        if self.processes.is_main:
            self._write_checkpoint(path)
        distributed.barrier(self.processes)
        return path

    def _write_checkpoint(self, path: Path) -> None:
        state = cpu_state(self.model)
        atomic_save(
            {
                "format": CHECKPOINT_FORMAT,
                "stage": self.stage,
                "step": self.step,
                "world_size": self.processes.world_size,
                "model": state,
                "optimizer": self.optimizer.state_dict(),
                "scaler": self.scaler.state_dict(),
                "config": OmegaConf.to_container(self.config, resolve=True),
                "elapsed_seconds": self._elapsed(),
                "upstream": self.upstream,
                "extra": self.extra_state(),
            },
            path,
        )
        milestones = OmegaConf.select(self.config, "checkpoint.keep_milestones", default=False)
        prune_checkpoints(self.checkpoint_dir, int(self.config.checkpoint.keep),
                          int(self.config.checkpoint.every_steps) if milestones else 0)

    def _restore(self, path: Path) -> None:
        checkpoint = load_checkpoint(path)
        if checkpoint.get("format") != CHECKPOINT_FORMAT or checkpoint.get("stage") != self.stage:
            raise ValueError(f"{path} is not a {self.stage} checkpoint of format {CHECKPOINT_FORMAT}")
        # keys the checkpoint's code did not have yet count as their default, which is how that code behaved
        changed = _changed_keys(with_defaults(checkpoint["config"], self.stage),
                                OmegaConf.to_container(self.config, resolve=True))
        # the session bounds are expected to differ; a new physical batch gets its own warning below; how
        # the model is compiled and the other speed settings are no part of what is trained
        changed = [item for item in changed
                   if item[0] not in (*SESSION_KEYS, *COMPILE_KEYS, *SPEED_KEYS, "train.batch_size")]
        if changed:
            print("[resume] warning: the config differs from the checkpoint's; the config is used:", flush=True)
            for key, old, new in changed:
                print(f"[resume]   {key}: {old!r} -> {new!r}", flush=True)
        old_batch = (checkpoint["config"].get("train") or {}).get("batch_size")
        old_processes = int(checkpoint.get("world_size", 1))
        batch, processes = self.batch_plan(int(checkpoint["step"]))[0], self.processes.world_size
        if "batch_size" not in self.config.train:  # the batch is set per phase (ncm-repo): only the processes
            old_batch = None
        if old_batch is not None and old_batch * old_processes != batch * processes and self.draws_per_update:
            print(f"[resume] train.batch_size {old_batch} x {old_processes} process(es) -> {batch} x {processes}: the "
                  f"global batch, the schedule and the windows of every update stay the same (drawn per update and "
                  f"split into micro-batches); dropout masks differ, so the run is not bit-identical", flush=True)
        elif old_batch is not None and old_batch * old_processes != batch * processes:
            # the micro-batch is train.batch_size x processes windows (ncm_train/distributed.py)
            change = (f"train.batch_size {old_batch} -> {batch}" if old_processes == processes == 1 else
                      f"micro-batch of {old_batch * old_processes} windows (train.batch_size {old_batch} x "
                      f"{old_processes} process(es)) -> {batch * processes} ({batch} x {processes})")
            kept = f"batch {old_batch}" if old_processes == processes == 1 else \
                f"a micro-batch of {old_batch * old_processes}"
            print(
                f"[resume] warning: {change}. The global batch and the schedule stay the same, but windows are "
                f"drawn per micro-batch"
                f"{' and the codebook EMA runs once per forward' if self.stage == 'tokenizer' else ''}, so the "
                f"run will not be identical to one that kept {kept}.",
                flush=True,
            )
        elif old_processes != processes:
            print(f"[resume] {old_processes} process(es) -> {processes}, the same micro-batch of {batch * processes} "
                  f"windows: the same windows and micro-batches; with dropout on, the dropout masks and dead-code "
                  f"restart draws differ", flush=True)
        saved_groups = len(checkpoint["optimizer"]["param_groups"])
        if saved_groups != len(self.optimizer.param_groups):
            raise ValueError(
                f"{path} has {saved_groups} optimizer parameter group(s), this config makes "
                f"{len(self.optimizer.param_groups)}: train.optimizer.decay_1d cannot change on resume"
            )
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self._load_optimizer_state(checkpoint["optimizer"])
        if self.scaler.is_enabled() and checkpoint["scaler"]:
            self.scaler.load_state_dict(checkpoint["scaler"])
        self.step = int(checkpoint["step"])
        self.elapsed_seconds = float(checkpoint["elapsed_seconds"])
        self.load_extra_state(checkpoint["extra"])
        warn_if_other_commit(checkpoint.get("upstream"), f"the checkpoint {path.name}")
        for log in (self.log, self.eval_log):
            later, unreadable = log.drop_after(self.step)
            if later:
                print(f"[resume] dropped {later} record(s) of {log.path.name} written after update {self.step}",
                      flush=True)
            if unreadable:
                print(f"[resume] dropped {unreadable} line(s) of {log.path.name} that are not valid JSON", flush=True)
        self.log.write({"event": "resume", "step": self.step, "checkpoint": str(path)})
        print(f"[resume] continuing from {path} at step {self.step}", flush=True)

    # --- the loop ----------------------------------------------------------------------------------

    def fit(self) -> dict:
        """Train until `max_steps` or the time limit. Returns a short summary of the run.

        With `train.prefetch_batches` (in a stage that `prefetches_windows`) a `BatchPrefetcher` prepares each
        micro-batch's windows while the one before it runs; it is stopped when training stops, also on an
        error. `train.cudnn_benchmark` (tokenizer, CUDA) is switched on for the training loop only and put back
        when it ends."""
        if self.prefetches_windows and self.config.train.get("prefetch_batches", False):
            self._prefetcher = BatchPrefetcher(self.host_batch, self.device, self.accumulation,
                                               int(self.config.train.max_steps), self.batch_plan)
        try:
            with self.training_settings():
                return self._fit()
        finally:
            if self._prefetcher is not None:
                self._prefetcher.close()
                self._prefetcher = None

    def _fit(self) -> dict:
        config = self.config
        max_steps = int(config.train.max_steps)
        seed = int(config.seed)
        log_every = int(config.log.every_steps)
        eval_every = int(config.eval.every_steps)
        save_every = int(config.checkpoint.every_steps)
        save_seconds = float(config.checkpoint.every_minutes) * 60.0
        clip = float(config.train.grad_clip)
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        processes = self.processes
        timed = save_seconds > 0 or self.config.train.time_limit_minutes is not None \
            or self.config.train.get("deadline_unix") is not None

        split = f" x {processes.world_size} processes" if processes.enabled else ""
        batch_size, accumulation = self.batch_plan(self.step)
        print(
            f"[{self.stage}] device {self.device}, precision {self.precision.name}, "
            f"batch {batch_size}{split} x {accumulation} = {batch_size * processes.world_size * accumulation}, "
            f"steps {self.step} -> {max_steps}, {len(self.train_windows):,} training windows",
            flush=True,
        )
        self._session_start = last_save = interval_start = time.perf_counter()
        interval_steps, clipped_updates, sums = 0, 0, {}
        interval_windows = interval_positions = 0.0
        stop_reason = None
        first_loss = last_loss = None
        stopped_by_time_limit = False
        self.model.train()

        while self.step < max_steps:
            step = self.step
            lr = self._learning_rate(step)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            seed_step(seed, step)
            distributed.seed_process_device(seed, step, processes, self.device)
            self.optimizer.zero_grad(set_to_none=True)
            micro_losses = []
            batch_size, accumulation = self.batch_plan(step)
            for micro in range(accumulation):
                loss, parts = self.micro_batch_loss(self.train_batch(step, micro, batch_size), step, micro)
                self.scaler.scale(loss / accumulation).backward()
                micro_losses.append(loss.detach().float())
                for name, value in {"loss": loss, **parts}.items():
                    sums[name] = sums.get(name, 0.0) + value.detach().float() / accumulation
            if processes.enabled:
                # the mean gradient over the processes, once per update: the single process's gradient
                distributed.all_reduce_gradients(trainable, processes.world_size)
                # the micro-batch losses of the whole batch: every process judges the same numbers
                micro_losses = list(distributed.mean_over_processes(
                    {"losses": torch.stack(micro_losses)}, processes.world_size)["losses"])
            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, clip if clip > 0 else float("inf")).detach().float()
            skipped = self._check_update_is_finite(step, micro_losses, grad_norm)
            if not skipped:
                sums["grad_norm"] = sums.get("grad_norm", 0.0) + grad_norm
                clipped_updates += 1
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.step += 1
            self.after_update()
            interval_steps += 1
            units = self.update_units(step)
            interval_windows += units[0]
            interval_positions += units[1]
            done = self.step == max_steps

            if log_every > 0 and (self.step == 1 or self.step % log_every == 0 or done):
                # the gradient norm is averaged over the updates that have one (not those the scaler skipped)
                gradient = sums.pop("grad_norm", None)
                if processes.enabled:  # the logged numbers of the whole batch (the gradient norm, popped above,
                    sums = distributed.mean_over_processes(sums, processes.world_size)  # is the same everywhere)
                means = {name: (total / interval_steps).tolist() for name, total in sums.items()}
                means["grad_norm"] = None if gradient is None else float(gradient / clipped_updates)
                seconds = time.perf_counter() - interval_start
                windows_per_s = interval_windows / seconds
                record = {
                    "event": "train",
                    "step": self.step,
                    **means,
                    "lr": lr,
                    "steps_per_s": interval_steps / seconds,
                    "windows_per_s": windows_per_s,
                    f"{self.positions_name}_per_s": interval_positions / seconds,
                    "elapsed_s": self._elapsed(),
                    "skipped_updates": self.skipped_updates,
                }
                self.log.write(record)
                print(self._console_line(record, max_steps), flush=True)
                first_loss = means["loss"] if first_loss is None else first_loss
                last_loss = means["loss"]
                interval_start, interval_steps, clipped_updates, sums = time.perf_counter(), 0, 0, {}
                interval_windows = interval_positions = 0.0
            elif log_every <= 0:
                interval_steps, clipped_updates, sums = 0, 0, {}  # logging is off: keep nothing
                interval_windows = interval_positions = 0.0

            # Save before evaluating: an evaluation that fails (out of memory, say) must not cost
            # the checkpoint that is due on this update.
            now = time.perf_counter()
            left = self._time_left()
            over_time = left is not None and left <= 0
            due_by_time = save_seconds > 0 and now - last_save >= save_seconds
            if processes.enabled and timed:  # process 0's clock decides for all
                over_time, due_by_time = distributed.broadcast_flags([over_time, due_by_time], self.device)
            due = (save_every > 0 and self.step % save_every == 0) or due_by_time or self.checkpoint_due(self.step)
            if due or done or over_time:
                path = self.save_checkpoint()
                print(f"[{self.stage}] checkpoint {path}", flush=True)
                last_save = time.perf_counter()
                interval_start += last_save - now

            if eval_every > 0 and (self.step % eval_every == 0 or done or self.evaluation_due(self.step)):
                pause = time.perf_counter()
                if processes.is_main:  # on the whole validation set, as one process; the others wait
                    self.evaluate_and_log()
                distributed.barrier(processes)
                self.model.train()
                interval_start += time.perf_counter() - pause

            stop_reason = None if done else self.stop_session()
            if stop_reason is not None:
                print(f"[{self.stage}] {stop_reason}", flush=True)
                break

            if over_time and not done:
                stopped_by_time_limit = True
                print(f"[{self.stage}] time limit reached at step {self.step} (checkpoint written); "
                      f"resume with --resume", flush=True)
                break

        self.elapsed_seconds, self._session_start = self._elapsed(), None
        return {
            "stage": self.stage,
            "step": self.step,
            "finished": self.step >= max_steps,
            "stopped_by_time_limit": stopped_by_time_limit,
            **({"stopped": stop_reason} if stop_reason is not None else {}),
            "first_logged_loss": first_loss,
            "last_logged_loss": last_loss,
        }

    # --- time and evaluation -------------------------------------------------------------------------

    def _time_left(self) -> float | None:
        """Seconds until `train.time_limit_minutes` (from the session's start) or `train.deadline_unix`
        (wall clock), whichever comes first; None when neither is set."""
        left = []
        if self.config.train.time_limit_minutes is not None:
            used = time.perf_counter() - self._session_start
            left.append(float(self.config.train.time_limit_minutes) * 60.0 - used)
        if self.config.train.get("deadline_unix") is not None:
            left.append(float(self.config.train.deadline_unix) - wall_clock())
        return min(left) if left else None

    def evaluate_checkpoint(self, step: int | None = None, eval_log: str | None = None) -> dict:
        """Evaluate a saved checkpoint of this run (the newest, or the one of `step`) with the config's
        `eval` settings, append its `eval` record to metrics.jsonl (or to `eval_log`, a file name in the
        run directory: a training session may be writing metrics.jsonl meanwhile; Modal uses evals.jsonl)
        and return {step, metrics}. Refuses, before evaluating, when metrics.jsonl, evals.jsonl or
        `eval_log` already has an `eval` record for that step."""
        if eval_log and (Path(eval_log).name != eval_log or not eval_log.endswith(".jsonl")
                         or eval_log == self.log.path.name):
            raise ValueError(f"the eval log must be a .jsonl file name in the run directory other than "
                             f"{self.log.path.name}, got {eval_log!r}")
        names = dict.fromkeys([EVAL_LOG_NAME, *([eval_log] if eval_log else [])])
        logs = [self.log, *(MetricsLog(self.run_dir / name) for name in names)]
        target = logs[-1] if eval_log else self.log
        found = dict(list_checkpoints(self.checkpoint_dir))
        step = max(found) if step is None else int(step)
        if step not in found:
            raise FileNotFoundError(f"No checkpoint of step {step} in {self.checkpoint_dir}; there are: "
                                    f"{', '.join(map(str, sorted(found))) or 'none'}")
        for log in logs:
            if any(r.get("event") == "eval" and r.get("step") == step for r in log.records()):
                raise FileExistsError(f"{log.path} already has an eval record for step {step}; "
                                      f"nothing was evaluated or written")
        checkpoint = load_checkpoint(found[step])
        if checkpoint.get("format") != CHECKPOINT_FORMAT or checkpoint.get("stage") != self.stage:
            raise ValueError(f"{found[step]} is not a {self.stage} checkpoint of format {CHECKPOINT_FORMAT}")
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.load_extra_state(checkpoint["extra"])
        warn_if_other_commit(checkpoint.get("upstream"), f"the checkpoint {found[step].name}")
        self.step = step
        print(f"[{self.stage}] evaluating {found[step]}", flush=True)
        return {"step": step, **self.evaluate_and_log(target)}

    def evaluate_and_log(self, log: MetricsLog | None = None) -> dict:
        """Evaluate the current weights, log an `eval` record for the current update (in metrics.jsonl
        unless `log`), print it."""
        started = time.perf_counter()
        release_cached_memory(self.device)
        metrics = self.evaluate()
        release_cached_memory(self.device)
        seconds = time.perf_counter() - started
        (log or self.log).write({"event": "eval", "step": self.step, **metrics, "seconds": seconds})
        print(f"[{self.stage}] eval @ {self.step}: {self._eval_line(metrics)}", flush=True)
        return metrics

    def _check_update_is_finite(self, step: int, micro_losses: list[torch.Tensor], grad_norm: torch.Tensor) -> bool:
        """Stop the run before the optimizer step when the update is not finite.

        A NaN or infinite loss or gradient norm would be written into the weights by the optimizer
        step. Raising here means the step is never taken and nothing is saved, so every checkpoint
        on disk is from a finite update. One exception: with the FP16 gradient scaler an overflowing
        gradient is the signal the scaler works with (it skips the optimizer step itself and lowers
        its scale), so a non-finite gradient norm with finite losses is left to it. Returns True in
        that case.
        """
        losses = torch.stack(micro_losses)
        if bool(torch.isfinite(losses).all() & torch.isfinite(grad_norm)):  # one device sync per update
            return False
        bad_losses = [
            f"loss of micro-batch {index} ({float(value)})"
            for index, value in enumerate(losses) if not math.isfinite(float(value))
        ]
        if not bad_losses and self.scaler.is_enabled():
            self.skipped_updates += 1
            print(
                f"[{self.stage}] update {step + 1}: gradient norm {float(grad_norm)}, "
                f"optimizer step skipped by the gradient scaler ({self.skipped_updates} so far)",
                flush=True,
            )
            return True
        what = bad_losses + ([] if math.isfinite(float(grad_norm)) else [f"gradient norm ({float(grad_norm)})"])
        raise FloatingPointError(
            f"Update {step + 1} of the {self.stage} run is not finite: {', '.join(what)}. Stopped before the "
            f"optimizer step; no checkpoint was written or removed, so the newest one (update {step} or "
            f"earlier) is good. A resume with the same settings replays the same updates and stops here "
            f"again: change a setting first (learning rate, precision or seed)."
        )

    def _console_line(self, record: dict, max_steps: int) -> str:
        skip = {"event", "step", "loss", "lr", "steps_per_s", "windows_per_s", "elapsed_s", "grad_norm"}
        per_s = f"{self.positions_name}_per_s"
        parts = " ".join(
            f"{k} {v:.4f}" for k, v in record.items() if k not in skip and k != per_s and isinstance(v, float)
        )
        return (
            f"[{self.stage}] step {record['step']:>7}/{max_steps} | loss {record['loss']:.4f}"
            + (f" ({parts})" if parts else "")
            + f" | lr {record['lr']:.2e} | grad "
            + ("n/a" if record["grad_norm"] is None else f"{record['grad_norm']:.2f}")
            + f" | {record['steps_per_s']:.2f} steps/s | {record['windows_per_s']:.0f} windows/s"
            + f" | {record[per_s] / 1000:.1f}k {self.positions_name}/s"
        )

    @staticmethod
    def _eval_line(metrics: dict) -> str:
        return " ".join(f"{k} {v:.4f}" for k, v in metrics.items() if isinstance(v, float))
