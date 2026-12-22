"""Pure planning for the Modal jobs in `modal_app.py`: prices, speeds, the cost guard, time limits,
the commands a job runs, the paths it may touch, the call records and how a call's state is read, and
the order in which `train` checks, deploys and spawns (`start_training`, with the Modal side passed in).

Nothing here imports `modal` or torch, so the tests run it without a Modal account.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import posixpath
import re
import shlex
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

# --- the deployed app --------------------------------------------------------------------------------
# Jobs run on a deployed app, started with .spawn(): a job does not depend on the process that started
# it. The name is not `ncm-train`: the jobs started before (one-off `modal run` apps) carry that name,
# and a deployed app of the same name would mix with them in `modal app list` and `modal app stop`.
APP_NAME = "ncm-jobs"
CLI = "uv run --group cloud python cloud/modal_app.py"  # the local commands, from the repo root

# --- prices ------------------------------------------------------------------------------------------
# ESTIMATES, to be checked against https://modal.com/pricing before trusting them. Read from that page
# on 2026-12-13 (USD per second): H100 0.001192, A100 80 GB 0.000747, L40S 0.000553, T4 0.000150;
# CPU 0.0000131 per physical core, memory 0.00000222 per GiB. A job is also billed for the CPU and
# memory it reserves (JOB_CPU_CORES, JOB_MEMORY_GIB below), so that is added to every GPU's rate.
GPU_USD_PER_HOUR = {
    "H100": 4.29,       # estimate, check modal.com/pricing (the user's bill showed about 3.5-4.0 per hour)
    "A100-80GB": 2.69,  # estimate, check modal.com/pricing
    "L40S": 1.99,       # estimate, check modal.com/pricing
    "T4": 0.54,         # estimate, check modal.com/pricing
}
CPU_USD_PER_CORE_HOUR = 0.0472    # estimate, check modal.com/pricing
MEMORY_USD_PER_GIB_HOUR = 0.0080  # estimate, check modal.com/pricing
JOB_CPU_CORES = 4                 # what a training job reserves (modal_app.py uses these values)
JOB_MEMORY_GIB = 16

# Machine settings (configs/machines/<name>.yaml) applied for each GPU.
GPU_MACHINE = {"H100": "h100", "A100-80GB": "a100-80gb", "L40S": "l40s", "T4": "t4"}


@dataclass(frozen=True)
class Speed:
    windows_per_s: float
    batch_size: int
    compile: bool
    measured: str  # where and when it was measured, or "" for a guess


# Training speed with the machine settings of each GPU (windows per second, 40-update runs).
SPEEDS = {
    ("H100", "tokenizer"): Speed(3677, 512, False, "Modal H100, 2026-12-13"),
    ("H100", "generator"): Speed(433, 64, True, "Modal H100, 2026-12-13"),
    ("T4", "tokenizer"): Speed(243, 64, False, "Kaggle T4, 2026-12-13"),
    ("T4", "generator"): Speed(19, 16, False, "Kaggle T4, 2026-12-13"),
    # not measured: guesses from the H100's numbers (A100 about 0.4x, L40S about 0.3x, no compile)
    ("A100-80GB", "tokenizer"): Speed(1500, 256, False, ""),
    ("A100-80GB", "generator"): Speed(100, 32, False, ""),
    ("L40S", "tokenizer"): Speed(1100, 256, False, ""),
    ("L40S", "generator"): Speed(75, 32, False, ""),
}

MAX_JOB_HOURS = 24.0           # Modal's maximum timeout for one function call
# Modal training jobs save a checkpoint at least every 5 minutes (`checkpoint.every_minutes=5`; the
# config's every_steps still applies, `keep` prunes only the timed saves and every milestone at a multiple
# of every_steps stays: storage grows with the run, see the estimate's Storage line), and ncm-runs is
# committed after every save. A save plus the volume commit measured about 5-7 s for the 88M generator:
# about 2 % of the run time, against at most 5 minutes of GPU time lost when a job is cancelled or killed.
CHECKPOINT_EVERY_MINUTES = 5
SAVE_SECONDS = 7.0             # one checkpoint save plus the commit of ncm-runs (the upper measured value)
CHECKPOINT_GB = {"generator": 1.07, "tokenizer": 0.36}  # one checkpoint of the TinyStories configs (measured)
# A generator run with a weight EMA (`train.ema.enabled`) also stores the averaged parameters: 1,420 MB against
# 1,065 MB (measured on a Mac, 2026-12-16). Its save is assumed to take longer in proportion to the file
# (SAVE_SECONDS x 1.42 / 1.07 = 9.3 s): not measured on Modal. Its evaluation scores both weights: two passes.
CHECKPOINT_GB_WITH_EMA = {"generator": 1.42}
EMA_EVALUATION_PASSES = 2
STORAGE_USD_PER_GIB_MONTH = 0.09  # ncm-runs, estimate, check modal.com/pricing
START_ALLOWANCE_MINUTES = 5.0  # container start, data, model build, first-level unigram, compile
EVAL_SPEEDUP = 3.0             # evaluation runs forward only: assumed this much faster than training
ALL_VALIDATION_WINDOWS = 30000  # assumed when eval.max_windows is 0 (TinyStories has 27,631 stories)


class GuardError(Exception):
    """The cost guard refuses to start a job."""


def weight_ema_enabled(loaded: Any) -> bool:
    """Whether a loaded config trains with a weight EMA (`train.ema.enabled`; a config without the block: no)."""
    train = loaded.get("train") if hasattr(loaded, "get") else None
    ema = train.get("ema") if train is not None and hasattr(train, "get") else None
    return bool(ema.get("enabled", False)) if ema is not None and hasattr(ema, "get") else False


def checkpoint_gb(stage: str, weight_ema: bool = False) -> float:
    """Size of one checkpoint of `stage` on ncm-runs, about; larger for a generator with a weight EMA."""
    plain = CHECKPOINT_GB.get(stage, 1.0)
    return CHECKPOINT_GB_WITH_EMA.get(stage, plain) if weight_ema else plain


def save_seconds(stage: str, weight_ema: bool = False) -> float:
    """One checkpoint save plus the volume commit: SAVE_SECONDS, scaled with the file for a run with a weight
    EMA (the scaling is an assumption, see CHECKPOINT_GB_WITH_EMA)."""
    return SAVE_SECONDS * checkpoint_gb(stage, weight_ema) / CHECKPOINT_GB.get(stage, 1.0)


def evaluation_passes(weight_ema: bool) -> int:
    """Passes over the validation windows of one evaluation: one, or with a weight EMA one per kind of weights."""
    return EMA_EVALUATION_PASSES if weight_ema else 1


def hourly_rate(gpu: str) -> float:
    """Estimated USD per hour of a job on `gpu`: the GPU plus the CPU and memory it reserves."""
    if gpu not in GPU_USD_PER_HOUR:
        raise GuardError(f"Unknown GPU {gpu!r}; choose one of {', '.join(GPU_USD_PER_HOUR)}")
    return GPU_USD_PER_HOUR[gpu] + JOB_CPU_CORES * CPU_USD_PER_CORE_HOUR + JOB_MEMORY_GIB * MEMORY_USD_PER_GIB_HOUR


def check_go(max_hours: float | None, yes: bool) -> float:
    """Refuse a GPU job unless `--max-hours` (above 0, at most 24) and `--yes` are both given.
    Returns the max hours."""
    if max_hours is None or max_hours <= 0:
        raise GuardError("Refusing to start: pass --max-hours (the job is stopped after that long; "
                         "it bounds the cost).")
    if max_hours > MAX_JOB_HOURS:
        raise GuardError(f"Refusing to start: --max-hours {max_hours:g} is above Modal's per-job maximum of "
                         f"{MAX_JOB_HOURS:g} h. Run the job several times instead (each run resumes).")
    if not yes:
        raise GuardError("Not started: read the estimate above, then run the same command with --yes.")
    return float(max_hours)


def timeout_seconds(max_hours: float) -> int:
    """Modal's `timeout` for a job of `max_hours`, capped at 24 h."""
    return int(min(max_hours, MAX_JOB_HOURS) * 3600)


def margin_minutes(timeout_s: float, update_s: float) -> float:
    """Time kept free between the trainer's deadline and Modal's timeout. The trainer checks the deadline
    after each update and then saves, so the margin covers one update (the one running when the deadline
    passes), the final checkpoint save and the commit of ncm-runs. Modal training jobs do not evaluate
    (eval.every_steps=0), so no evaluation needs room in it. 10 minutes, or 5 % of the job up to 30
    minutes, plus one update."""
    return max(10.0, min(30.0, 0.05 * timeout_s / 60.0)) + update_s / 60.0


def _room_needed(update_s: float) -> float:
    """Seconds a job must have between its start and its deadline: the start-up allowance and one update."""
    return START_ALLOWANCE_MINUTES * 60.0 + update_s


def minimum_max_hours(update_s: float) -> float:
    """The smallest --max-hours (to 0.01 h) whose deadline leaves room for start-up and one update."""
    hours = 0.01
    while hours < MAX_JOB_HOURS:
        timeout_s = timeout_seconds(hours)
        if timeout_s - margin_minutes(timeout_s, update_s) * 60.0 >= _room_needed(update_s):
            return hours
        hours = round(hours + 0.01, 2)
    return MAX_JOB_HOURS


def deadline_unix(job_start_unix: float, timeout_s: float, update_s: float, now_unix: float,
                  user_deadline: float | None = None) -> float:
    """`train.deadline_unix` for a job that started at `job_start_unix` (wall clock, seconds since 1970)
    and is killed `timeout_s` later: the timeout less the margin. The trainer compares it with the wall
    clock, so start-up time (imports, data, model build, unigram) counts against it as well. A deadline
    the user set is checked against `now_unix` (see `check_user_deadline`) and kept when it is earlier.
    Refuses when less than the start-up allowance plus one update is left after `now_unix`."""
    check_user_deadline(user_deadline, now_unix, timeout_s, update_s)
    deadline = job_start_unix + timeout_s - margin_minutes(timeout_s, update_s) * 60.0
    if deadline - now_unix < _room_needed(update_s):
        raise GuardError(
            f"Too little time: a job of {timeout_s / 3600:g} h leaves {(deadline - now_unix) / 60:.1f} minutes "
            f"before its deadline (after the margin of {margin_minutes(timeout_s, update_s):.1f} minutes for "
            f"the last update, the final checkpoint and the volume commit); start-up and one update need "
            f"{_room_needed(update_s) / 60:.1f}. Use --max-hours {minimum_max_hours(update_s):g} or more."
        )
    if user_deadline is not None:
        deadline = min(deadline, float(user_deadline))
    return float(math.floor(deadline))


@dataclass(frozen=True)
class Estimate:
    gpu: str
    stage: str
    start_step: int
    max_steps: int
    global_batch_size: int
    speed: Speed
    rate: float
    max_hours: float
    total_hours: float  # all remaining updates and evaluations, plus a start-up per job
    job_hours: float    # this job: the total, or the max hours when the run needs more than one job
    jobs: int           # jobs of `max_hours` the remaining updates need
    save_hours: float = 0.0     # of the total: the timed checkpoint saves (CHECKPOINT_EVERY_MINUTES)
    checkpoint_minutes: float = 0.0
    milestones: int = 0         # milestone checkpoints (multiples of every_steps) the remaining updates write
    milestone_every: int = 0
    checkpoint_keep: int = 0    # the other checkpoints that stay (checkpoint.keep)
    weight_ema: bool = False    # train.ema.enabled: larger checkpoints, slower saves, two passes per evaluation

    @property
    def storage_gb(self) -> float:
        """What the run's checkpoints written from here take on ncm-runs at the end, about."""
        return (self.milestones + self.checkpoint_keep) * checkpoint_gb(self.stage, self.weight_ema)

    @property
    def save_seconds(self) -> float:
        return save_seconds(self.stage, self.weight_ema)

    @property
    def remaining(self) -> int:
        return max(0, self.max_steps - self.start_step)

    @property
    def expected_cost(self) -> float:
        return self.job_hours * self.rate

    @property
    def max_cost(self) -> float:
        return self.max_hours * self.rate


def checkpoint_saves(train_s: float, checkpoint_minutes: float, jobs: int = 1) -> int:
    """Checkpoint saves of `train_s` seconds of training that saves every `checkpoint_minutes`, split into
    `jobs` jobs: one per interval plus the final save of every job (it stops on time or at the end with a
    save). None counted when the interval is 0."""
    if checkpoint_minutes <= 0 or train_s <= 0:
        return 0
    return int(train_s // (checkpoint_minutes * 60.0)) + max(0, int(jobs))


def estimate(gpu: str, stage: str, start_step: int, max_steps: int, global_batch_size: int, max_hours: float,
             eval_every: int = 0, eval_windows: int = 0, checkpoint_minutes: float = 0.0, milestone_every: int = 0,
             checkpoint_keep: int = 0, weight_ema: bool = False) -> Estimate:
    """Expected duration and cost of training `stage` from `start_step` to `max_steps` on `gpu`, with the
    evaluations of `eval_every` (Modal training jobs pass 0: they do not evaluate) and a checkpoint save
    of SAVE_SECONDS every `checkpoint_minutes` (Modal training jobs pass CHECKPOINT_EVERY_MINUTES).
    `weight_ema` (the config's `train.ema.enabled`): the checkpoints hold the average as well, so they are
    larger (`checkpoint_gb`) and a save is assumed to take longer in proportion (`save_seconds`), and every
    evaluation scores both weights (two passes). The EMA update itself is not counted: its time on a GPU is
    not measured (about 10 ms per update on a Mac CPU)."""
    speed = SPEEDS.get((gpu, stage))
    if speed is None:
        raise GuardError(f"No speed known for {stage} on {gpu}")
    remaining = max(0, max_steps - start_step)
    train_s = remaining * global_batch_size / speed.windows_per_s
    evaluations = 0
    if eval_every > 0 and remaining > 0:
        evaluations += max_steps // eval_every - start_step // eval_every
        evaluations += 0 if max_steps % eval_every == 0 else 1  # the run also evaluates at its last update
    windows = eval_windows if eval_windows > 0 else ALL_VALIDATION_WINDOWS
    one_save_s = save_seconds(stage, weight_ema)
    timed_s = checkpoint_saves(train_s, checkpoint_minutes, jobs=0) * one_save_s
    evaluation_s = evaluations * evaluation_passes(weight_ema) * windows / (EVAL_SPEEDUP * speed.windows_per_s)
    work_hours = (train_s + timed_s + evaluation_s) / 3600.0
    timeout_s = timeout_seconds(max_hours)
    update_s = global_batch_size / speed.windows_per_s
    # work one job gets done: its timeout less the margin and its own start-up (the deadline is wall clock)
    usable_hours = max(1.0 / 60.0, (timeout_s / 60.0 - margin_minutes(timeout_s, update_s)
                                    - START_ALLOWANCE_MINUTES) / 60.0)
    jobs = max(1, math.ceil(work_hours / usable_hours))
    save_s = checkpoint_saves(train_s, checkpoint_minutes, jobs) * one_save_s  # and one final save per job
    work_hours += (save_s - timed_s) / 3600.0
    start_hours = START_ALLOWANCE_MINUTES / 60.0
    return Estimate(gpu, stage, start_step, max_steps, global_batch_size, speed, hourly_rate(gpu), max_hours,
                    work_hours + jobs * start_hours, min(work_hours + start_hours, max_hours), jobs,
                    save_s / 3600.0, checkpoint_minutes,
                    max_steps // milestone_every - start_step // milestone_every if milestone_every > 0 else 0,
                    milestone_every, checkpoint_keep, weight_ema)


def format_estimate(est: Estimate, batch_size: int | None = None, compile_on: bool | None = None,
                    max_hours_given: bool = True) -> str:
    """What the guard prints before a GPU job starts."""
    speed = est.speed
    source = f"measured: {speed.measured}" if speed.measured else "GUESS, not measured on this GPU"
    lines = [
        f"GPU:               {est.gpu}",
        f"Stage:             {est.stage}, updates {est.start_step} -> {est.max_steps} "
        f"({est.remaining:,} remaining) at global batch {est.global_batch_size:,}",
        f"Speed assumed:     {speed.windows_per_s:,.0f} windows/s at batch {speed.batch_size}"
        f"{' with compile' if speed.compile else ''} ({source})",
    ]
    if (batch_size is not None and batch_size != speed.batch_size) or (
            compile_on is not None and bool(compile_on) != speed.compile):
        lines.append(f"                   note: this run uses batch {batch_size} "
                     f"{'with' if compile_on else 'without'} compile; the speed may differ")
    lines += [
        f"Rate assumed:      ${est.rate:.2f}/h (GPU ${GPU_USD_PER_HOUR[est.gpu]:.2f} + CPU and memory; "
        f"estimates, check modal.com/pricing)",
        f"Expected:          {est.total_hours:.2f} h for the remaining work "
        f"(incl. evaluations, checkpoint saves and {START_ALLOWANCE_MINUTES:g} min start-up per job)",
        f"This job:          expected {est.job_hours:.2f} h, ${est.expected_cost:.2f}",
        f"Maximum:           {est.max_hours:g} h (Modal timeout), ${est.max_cost:.2f}" if max_hours_given else
        f"Maximum:           not set: --max-hours is missing (24 h would cost up to ${est.max_cost:.2f})",
    ]
    if est.checkpoint_minutes > 0:
        lines.insert(-2, f"Checkpoints:       every {est.checkpoint_minutes:g} min (and the config's every_steps), "
                         f"~{est.save_seconds:.3g} s each with the volume commit: {est.save_hours * 60:.1f} min "
                         f"included above; a cancel or a crash loses at most {est.checkpoint_minutes:g} min")
    if est.milestone_every > 0:
        gb = est.storage_gb
        lines.insert(-2, f"Storage:           {est.milestones} new milestone checkpoint(s) (every "
                         f"{est.milestone_every} updates, all kept) plus the newest {est.checkpoint_keep} other(s): "
                         f"about {gb:.1f} GB on ncm-runs, about ${gb / 1.0737 * STORAGE_USD_PER_GIB_MONTH:.2f} a "
                         f"month until removed")
    if est.weight_ema:
        lines.insert(-2, f"Weight EMA:        train.ema.enabled: {checkpoint_gb(est.stage, True):.2f} GB per "
                         f"checkpoint instead of {checkpoint_gb(est.stage):.2f} (counted above; the longer save "
                         f"is assumed from the size, not measured); the EMA update is not counted")
    if est.jobs > 1:
        lines.append(f"NOTE: the remaining updates need about {est.jobs} jobs of {est.max_hours:g} h. This job "
                     f"stops on time with a checkpoint; `status` then prints the command that continues it.")
    return "\n".join(lines)


# --- paths and commands ------------------------------------------------------------------------------

REPO_IN_CONTAINER = "/root/ncm-trainer"


def volume_path(path: str, top: str | tuple[str, ...], what: str) -> str:
    """Check that `path` is relative, has no `..` and lies under `top` (runs/ or artifacts/: the two
    directories that live on the ncm-runs volume). Returns it normalised."""
    tops = (top,) if isinstance(top, str) else top
    normal = posixpath.normpath(str(path).replace("\\", "/"))
    if posixpath.isabs(normal) or normal.split("/")[0] == ".." or normal.split("/")[0] not in tops \
            or "/" not in normal:
        raise GuardError(f"{what} must be a relative path under {' or '.join(t + '/' for t in tops)} "
                         f"(those live on the ncm-runs volume), got {path!r}")
    return normal


def config_path(path: str) -> str:
    """A training config must be a file under configs/ (that directory is copied into the container)."""
    normal = posixpath.normpath(str(path).replace("\\", "/"))
    if posixpath.isabs(normal) or not normal.startswith("configs/") or not normal.endswith((".yaml", ".yml")):
        raise GuardError(f"--config must be a YAML file under configs/ (given relative to the repo root), got {path!r}")
    return normal


def parse_overrides(text: str | None) -> list[str]:
    """`--overrides "a=1 b=2"` as a list. Every item must be key=value. Backslashes are refused: POSIX
    splitting would drop them silently (a Windows path such as data\\x.pt would become datax.pt)."""
    if "\\" in (text or ""):
        raise GuardError("--overrides must not contain backslashes; write paths with forward slashes "
                         "(data/tinystories/x.pt)")
    items = shlex.split(text or "")
    flags = [item for item in items if item.startswith("-")]
    if flags:
        raise GuardError(f"--overrides takes key=value items, not options: {', '.join(flags)} "
                         f"(--config, --machine and the other options are arguments of train itself)")
    bad = [item for item in items if "=" not in item or item.startswith("=")]
    if bad:
        raise GuardError(f"--overrides takes key=value items, got {', '.join(bad)}")
    return items


_MACHINE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_MACHINE_HELP = "--machine must be a machine name or a YAML file under configs/machines/"


def machine_arg(machine: str) -> str | None:
    """`--machine`: "" (the GPU's own settings, returned as ""), `none` (no settings, returned as None), a
    name from configs/machines, or a YAML file under configs/machines/: only configs/ is in the container,
    so anything else is refused here, before a job starts."""
    if machine == "none":
        return None
    if not machine:
        return ""
    if "/" not in machine and "\\" not in machine and machine.endswith((".yaml", ".yml")):
        machine = posixpath.splitext(machine)[0]  # `h100.yaml`: the machine named h100 (only configs/ is there)
    if "/" in machine or "\\" in machine or machine.endswith((".yaml", ".yml")):
        normal = posixpath.normpath(machine.replace("\\", "/"))
        if normal.startswith("configs/machines/") and normal.endswith((".yaml", ".yml")) and "/" not in \
                normal.removeprefix("configs/machines/"):
            return normal
    elif _MACHINE_NAME.match(machine):
        return machine
    raise GuardError(f"{_MACHINE_HELP}, got {machine!r}")


def download_plan(files: list[str], source: str, target: str, skip_checkpoints: bool) -> list[tuple[str, str]]:
    """(volume path, local path relative to the repo) of every file to download from `source` into
    `target`; a run's checkpoints are left out."""
    pairs = []
    for path in files:
        relative = posixpath.relpath(path.lstrip("/"), source)
        if relative.startswith(".."):
            continue
        if skip_checkpoints and "checkpoints" in relative.split("/")[:-1]:
            continue
        pairs.append((path, posixpath.join(target, relative)))
    return pairs


def refuse_existing(existing: list[str], overwrite: bool) -> None:
    """A download does not replace local files unless --overwrite is given."""
    if existing and not overwrite:
        shown = ", ".join(existing[:3]) + (f" and {len(existing) - 3} more" if len(existing) > 3 else "")
        raise GuardError(f"Refusing to overwrite {len(existing)} local file(s): {shown}. "
                         f"Pass --overwrite, or choose another --dest under runs/ or artifacts/.")


_CHECKPOINT = re.compile(r"^step_(\d+)\.pt$")


def latest_step(file_names: list[str]) -> int | None:
    """The newest update number among checkpoint file names (step_XXXXXXXX.pt), or None."""
    steps = checkpoint_steps(file_names)
    return steps[-1] if steps else None


def check_train_overrides(overrides: list[str]) -> None:
    """Modal training jobs do not evaluate and save every CHECKPOINT_EVERY_MINUTES: an override of
    eval.every_steps or checkpoint.every_minutes is refused (the job would replace it)."""
    keys = {item.partition("=")[0].strip() for item in overrides}
    if "eval.every_steps" in keys:
        raise GuardError("Modal training jobs do not evaluate during training (eval.every_steps=0 is set); "
                         "drop the eval.every_steps override and score checkpoints with the evaluate command: "
                         f"{CLI} evaluate --config ... --gpu ... --max-hours ...")
    if "checkpoint.keep_milestones" in keys:
        raise GuardError("Modal training jobs keep every milestone checkpoint (checkpoint.keep_milestones=true is "
                         "set); drop that override")
    if "checkpoint.every_minutes" in keys:
        raise GuardError(f"Modal training jobs save a checkpoint every {CHECKPOINT_EVERY_MINUTES} minutes "
                         f"(checkpoint.every_minutes={CHECKPOINT_EVERY_MINUTES} is set); drop that override")


EVAL_LOG = "evals.jsonl"  # where Modal evaluation jobs write their eval records (a training job may be
                          # appending to metrics.jsonl at the same time); both files are checked for a step


def evaluate_command(python: str, config: str, overrides: list[str], machine: str | None,
                     step: int | None) -> list[str]:
    """The `ncm-train evaluate` command an evaluation job runs (newest checkpoint when `step` is None); its
    eval record goes to EVAL_LOG in the run directory."""
    command = [python, "-m", "ncm_train.cli", "evaluate", "--config", config, "--eval-log", EVAL_LOG]
    if machine:
        command += ["--machine", machine]
    if step is not None:
        command += ["--step", str(int(step))]
    return command + list(overrides)


EXPORT_WEIGHTS = ("", "raw", "ema")  # --weights of the export command; "" leaves the choice to ncm-train export


def export_command(python: str, out: str, tokenizer_run: str = "", generator_run: str = "",
                   overwrite_tokenizer: bool = False, weights: str = "") -> list[str]:
    """The `ncm-train export` command an export job runs. `weights` (`raw` or `ema`) is passed on as
    `--weights`: which weights of a generator run trained with `train.ema.enabled` to export; without it
    `ncm-train export` takes the EMA when the checkpoint holds one, else the raw weights. Refused here,
    before a job is started, when it is neither or comes without a generator run."""
    weights = weights or ""
    if weights not in EXPORT_WEIGHTS:
        raise GuardError(f"--weights must be raw or ema, got {weights!r}")
    if weights and not generator_run:
        raise GuardError("--weights chooses the weights of a generator run: give it with --generator-run")
    command = [python, "-m", "ncm_train.cli", "export", "--out", out]
    command += ["--tokenizer-run", tokenizer_run] if tokenizer_run else []
    command += ["--generator-run", generator_run] if generator_run else []
    command += ["--weights", weights] if weights else []
    command += ["--overwrite-tokenizer"] if overwrite_tokenizer else []
    return command


def checkpoint_steps(file_names: list[str]) -> list[int]:
    """The update numbers of the checkpoint files among `file_names`, oldest first."""
    return sorted(int(m.group(1)) for name in file_names if (m := _CHECKPOINT.match(posixpath.basename(name))))


def pick_evaluation_step(steps: list[int], step: int | None, evaluated: set[int] | dict[int, str],
                         milestone_every: int = 0) -> int:
    """The checkpoint an evaluation job scores: `step`, or the newest. Refused when there is no such
    checkpoint, or when the run already has an eval record for it (`evaluated`: the steps, or step -> the
    file that has it; one record per step: a second evaluation is refused rather than replacing the
    first). With `milestone_every` (a training job of the run is running and prunes its timed
    checkpoints within minutes) only milestones, multiples of it, are scored: the newest by default."""
    if not steps:
        raise GuardError("The run has no checkpoint on ncm-runs to evaluate")
    if milestone_every > 0:
        milestones = [found for found in steps if found % milestone_every == 0]
        if step is not None and int(step) in steps and int(step) % milestone_every != 0:
            raise GuardError(f"Update {int(step)} is a timed checkpoint and a training job of the run is running: it "
                             f"may be pruned before the evaluation reads it. Choose a milestone (a multiple of "
                             f"{milestone_every}): {', '.join(map(str, milestones)) or 'none yet'}")
        if step is None:
            if not milestones:
                raise GuardError(f"A training job of the run is running and the run has no milestone checkpoint "
                                 f"(a multiple of {milestone_every}) yet; its timed ones are pruned within minutes")
            step = milestones[-1]
    chosen = steps[-1] if step is None else int(step)
    if chosen not in steps:
        raise GuardError(f"No checkpoint of update {chosen}; there are: {', '.join(map(str, steps))}")
    if chosen in evaluated:
        where = evaluated[chosen] if isinstance(evaluated, dict) else "metrics.jsonl"
        raise GuardError(f"Update {chosen} already has an eval record in the run's {where}; not started")
    return chosen


def evaluated_files(texts: dict[str, str]) -> dict[int, str]:
    """Step -> the file (of name -> text) that already has an eval record for it."""
    found = {}
    for name, text in texts.items():
        for step in evaluated_steps(text):
            found.setdefault(step, name)
    return found


def evaluated_steps(metrics_text: str) -> set[int]:
    """Updates that already have an `eval` record in a metrics.jsonl text."""
    import json

    steps = set()
    for line in metrics_text.splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and record.get("event") == "eval" and isinstance(record.get("step"), int):
            steps.add(record["step"])
    return steps


@dataclass(frozen=True)
class EvalEstimate:
    gpu: str
    stage: str
    step: int
    windows: int
    speed: Speed
    rate: float
    max_hours: float
    hours: float  # start-up plus the evaluation
    passes: int = 1  # passes over the windows: 2 when the run has a weight EMA (raw and averaged weights)

    @property
    def expected_cost(self) -> float:
        return min(self.hours, self.max_hours) * self.rate

    @property
    def max_cost(self) -> float:
        return self.max_hours * self.rate


def estimate_evaluation(gpu: str, stage: str, step: int, eval_windows: int, max_hours: float,
                        weight_ema: bool = False) -> EvalEstimate:
    """Expected duration and cost of one evaluation job: start-up plus `eval_windows` (0 = all) at the
    measured training speed times EVAL_SPEEDUP (forward only). With `weight_ema` (the config's
    `train.ema.enabled`) the windows are scored twice: the raw and the averaged weights."""
    speed = SPEEDS.get((gpu, stage))
    if speed is None:
        raise GuardError(f"No speed known for {stage} on {gpu}")
    windows = eval_windows if eval_windows > 0 else ALL_VALIDATION_WINDOWS
    passes = evaluation_passes(weight_ema)
    hours = passes * windows / (EVAL_SPEEDUP * speed.windows_per_s) / 3600.0 + START_ALLOWANCE_MINUTES / 60.0
    return EvalEstimate(gpu, stage, step, windows, speed, hourly_rate(gpu), max_hours, hours, passes)


def format_evaluation_estimate(est: EvalEstimate, max_hours_given: bool = True) -> str:
    """What the guard prints before an evaluation job starts."""
    source = f"measured: {est.speed.measured}" if est.speed.measured else "GUESS, not measured on this GPU"
    assumed = " (eval.max_windows 0 = all: assumed)" if est.windows == ALL_VALIDATION_WINDOWS else ""
    twice = (f", {est.passes} passes (train.ema.enabled: the raw and the averaged weights; a checkpoint "
             f"without an EMA takes one)") if est.passes > 1 else ""
    lines = [
        f"GPU:               {est.gpu}",
        f"Evaluation:        {est.stage}, checkpoint of update {est.step}, {est.windows:,} windows{assumed}{twice}",
        f"Speed assumed:     {EVAL_SPEEDUP:g} x the training speed of {est.speed.windows_per_s:,.0f} windows/s "
        f"({source})",
        f"Rate assumed:      ${est.rate:.2f}/h (estimates, check modal.com/pricing)",
        f"This job:          expected {est.hours:.2f} h (incl. {START_ALLOWANCE_MINUTES:g} min start-up), "
        f"${est.expected_cost:.2f}",
        f"Maximum:           {est.max_hours:g} h (Modal timeout), ${est.max_cost:.2f}" if max_hours_given else
        f"Maximum:           not set: --max-hours is missing (24 h would cost up to ${est.max_cost:.2f})",
    ]
    if est.passes == 1 and est.stage in CHECKPOINT_GB_WITH_EMA:
        # priced as one pass (the config has train.ema.enabled off), but the job follows the checkpoint
        start_hours = START_ALLOWANCE_MINUTES / 60.0
        both = start_hours + EMA_EVALUATION_PASSES * (est.hours - start_hours)
        cost = min(both, est.max_hours) * est.rate
        lines.insert(-1, f"With a weight EMA: a checkpoint that holds one is scored twice (raw and EMA weights), "
                         f"whatever the config says: expected {both:.2f} h, ${cost:.2f}; set --max-hours for that")
    return "\n".join(lines)


def check_user_deadline(user_deadline: float | None, now_unix: float, timeout_s: float, update_s: float) -> None:
    """Refuse a `train.deadline_unix` override that is in the past or less than the margin ahead: every
    job would train one update and stop."""
    if user_deadline is None:
        return
    margin_s = margin_minutes(timeout_s, update_s) * 60.0
    if float(user_deadline) - now_unix < margin_s:
        ahead = float(user_deadline) - now_unix
        when = f"{-ahead / 60:.0f} minutes in the past" if ahead < 0 else f"only {ahead / 60:.1f} minutes ahead"
        raise GuardError(f"Refusing to start: train.deadline_unix={user_deadline:.0f} is {when}; it must be at "
                         f"least the margin of {margin_s / 60:.1f} minutes ahead. Drop it (the job sets its own).")


def train_command(python: str, stage: str, config: str, overrides: list[str], machine: str | None,
                  resume: bool, deadline: float) -> list[str]:
    """The `ncm-train` command a training job runs. `--resume` is added when the run directory holds a
    checkpoint. `eval.every_steps=0`: Modal training jobs do not evaluate (the `evaluate` command scores
    checkpoints). `checkpoint.every_minutes`: they save every CHECKPOINT_EVERY_MINUTES, and
    `checkpoint.keep_milestones=true` keeps every checkpoint at a multiple of the config's
    `checkpoint.every_steps` (`checkpoint.keep` prunes only the timed ones). The deadline comes
    last and replaces one in the overrides (the job folds that one into `deadline` first). A
    `train.time_limit_minutes` in the overrides is passed on as it is."""
    command = [python, "-m", "ncm_train.cli", stage, "--config", config]
    if machine:
        command += ["--machine", machine]
    if resume:
        command.append("--resume")
    other = [item for item in overrides if item.partition("=")[0].strip() != "train.deadline_unix"]
    return command + other + ["eval.every_steps=0", f"checkpoint.every_minutes={CHECKPOINT_EVERY_MINUTES}",
                              "checkpoint.keep_milestones=true", f"train.deadline_unix={deadline:.0f}"]


def continue_command(cli: str, stage: str, config: str, gpu: str, max_hours: float, machine: str,
                     overrides: list[str]) -> tuple[str, bool]:
    """The command that continues a run: the same `train` arguments (`cli` is the local command, CLI),
    with --yes, and without a `train.deadline_unix` override (it was for this job only). It spawns a new
    job on the deployed app like the first one. Every argument is quoted for a POSIX shell, so
    `shlex.split` gives back exactly these arguments. Returns the command and whether a deadline was left
    out."""
    kept = [item for item in overrides if item.partition("=")[0].strip() != "train.deadline_unix"]
    head = shlex.split(cli)
    arguments = ["train", "--stage", stage, "--config", config, "--gpu", gpu, "--max-hours", f"{max_hours:g}"]
    if machine:
        arguments += ["--machine", machine]
    if kept:
        arguments += ["--overrides", " ".join(shlex.quote(item) for item in kept)]
    command = " ".join(shlex.quote(part) for part in [*head, *arguments, "--yes"])
    return command, len(kept) != len(overrides)


def outcome(start_step: int, summary: dict | None, exit_code: int) -> str:
    """A few words for how a training job ended."""
    if exit_code != 0 or summary is None:
        return "failed"
    if summary.get("finished") and summary.get("step") == start_step:
        return "already finished"
    if summary.get("finished"):
        return "finished"
    if summary.get("stopped_by_time_limit"):
        return "stopped on time"
    return "stopped"


def last_summary(lines: list[str]) -> dict | None:
    """The JSON summary `ncm-train` prints as its last line, if any."""
    import json

    for line in reversed(lines):
        line = line.strip()
        if line.startswith("{") and '"finished"' in line:
            try:
                return json.loads(line)
            except ValueError:
                return None
    return None


# --- data --------------------------------------------------------------------------------------------
# What fetch_data puts into the ncm-tinystories volume, under tinystories/: volume file name ->
# (Hugging Face repo, repo type, file in the repo, size in bytes).
TINYSTORIES_FILES = {
    "train_bpe_8192.bin": ("hazyresearch/ncm-datasets", "dataset", "tinystories/train_bpe_8192.bin", 1085433672),
    "valid_bpe_8192.bin": ("hazyresearch/ncm-datasets", "dataset", "tinystories/valid_bpe_8192.bin", 10961964),
    "train_bpe_8192_offsets.npy": ("hazyresearch/ncm-datasets", "dataset", "tinystories/train_bpe_8192_offsets.npy",
                                   21741736),
    "bpe_vocab_8192.pickle": ("hazyresearch/ncm-datasets", "dataset", "tinystories/bpe_vocab_8192.pickle", 95122),
    "bpe_merges_8192.pickle": ("hazyresearch/ncm-datasets", "dataset", "tinystories/bpe_merges_8192.pickle", 108277),
    "official_tokenizer.pt": ("hazyresearch/ncm-checkpoints", "model", "tinystories/tokenizer.pt", 221863115),
}


def files_to_fetch(present: dict[str, int]) -> list[str]:
    """Names of the files that are missing or have another size than expected."""
    return [name for name, (*_, size) in TINYSTORIES_FILES.items() if present.get(name) != size]


# --- calls: records, states, the launch --------------------------------------------------------------
# THE RULE: a job can never outlive its timeout, which runs from its container's start. So a run is busy
# while one of its launches (a pending record or a call record) is before its deadline and Modal has not
# positively reported that call as ended. A job writes <call id>.started.json (its container's start) and
# commits it first thing; from then on its deadline is that start + its timeout + END_SLACK_MINUTES, and
# after it the launch is over and not polled. Before that file exists the deadline is the spawn +
# QUEUE_ALLOWANCE_HOURS + the timeout + END_SLACK_MINUTES; past it the call is still asked once: it stays
# busy while Modal says it is waiting, and is over when Modal says it ended or gives no answer. A pending
# launch without a call id cannot be asked: it is over at its deadline (the longest deploy added).
#
# Records on ncm-runs, next to the run (<run>/modal-calls/):
# - pending-<host>-<pid>-<ms>.json, written before the deploy and the spawn: host, process, start time and
#   a deadline that covers the longest deploy, the wait for a GPU and the job's timeout. The call id is
#   written into it as soon as the spawn returns. It is deleted only when the launch provably stopped
#   before the spawn request (deploy failed, refused); after an interrupted or failed spawn it stays and
#   keeps the run busy until its deadline.
# - <call id>.json, written right after: call id, function, start time, GPU, max hours, timeout,
#   deadline, the arguments and the command that continues the run.
# - <call id>.started.json, written and committed by the job when its container starts.
# - <call id>.result.json, written by the job when it ends by itself (training and evaluation jobs).
# A training job also names its log logs/train-<time>-<call id>.log, so `status` and `logs` find both.

CALLS_DIR = "modal-calls"
DEPLOY_ALLOWANCE_MINUTES = 60  # the longest a deploy may take before the spawn (an image rebuild included)
QUEUE_ALLOWANCE_HOURS = 6.0    # the longest a spawned call is assumed to wait for a GPU before it starts
END_SLACK_MINUTES = 15         # after Modal's timeout: the job's last commit and Modal stopping the container
RUNNING, FINISHED, STOPPED, FAILED, CANCELLED, TIMED_OUT, UNKNOWN, STARTING, OVER = (
    "running", "finished", "stopped", "failed", "cancelled", "timed out", "unknown", "starting", "over")
# What polling a call (FunctionCall.get(timeout=0)) gave: not ready yet, a returned value, Modal's timeout,
# a result Modal no longer keeps, an exception the call ended with, or no answer (an error of the request
# itself: network, login, Modal's API, an unknown id). Only the middle four say that the call has ended.
POLL_PENDING, POLL_RETURNED, POLL_TIMEOUT, POLL_EXPIRED, POLL_ERROR, POLL_NO_ANSWER = (
    "pending", "returned", "modal timeout", "expired", "error", "no answer")
_CALL_ID = re.compile(r"^fc-[A-Za-z0-9]+$")
_PENDING_ID = re.compile(r"^pending-[A-Za-z0-9._-]+$")


def check_call_id(call_id: str) -> str:
    if not _CALL_ID.match(call_id or ""):
        raise GuardError(f"--call-id must look like fc-..., got {call_id!r}")
    return call_id


def check_call_id_quietly(call_id: str) -> bool:
    return bool(_CALL_ID.match(call_id or ""))


def record_path(target: str, call_id: str) -> str:
    return f"{target}/{CALLS_DIR}/{call_id}.json"


def result_path(target: str, call_id: str) -> str:
    return f"{target}/{CALLS_DIR}/{call_id}.result.json"


def record_call_ids(file_names: list[str]) -> list[str]:
    """The call ids of the records among file names of a run's modal-calls/ (results left out)."""
    ids = []
    for name in file_names:
        base = posixpath.basename(name)
        if base.endswith(".json") and not base.endswith(".result.json") and _CALL_ID.match(base[:-5]):
            ids.append(base[:-5])
    return sorted(set(ids))


def train_log_path(run_dir: str, started_unix: float, call_id: str | None) -> str:
    """Where a training job writes its console output: one log per job, named by its call id."""
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(started_unix))
    return f"{run_dir}/logs/train-{stamp}{'-' + call_id if call_id else ''}.log"


def log_of_call(file_names: list[str], call_id: str) -> str | None:
    """The log file of a call among a run's files, if any."""
    found = sorted(name for name in file_names if posixpath.basename(name).endswith(f"-{call_id}.log"))
    return found[-1] if found else None


def newest_train_log(file_names: list[str]) -> str | None:
    """The newest training log among a run's files (logs/train-<time>[-<call id>].log)."""
    logs = [name for name in file_names if re.match(r"^train-\d{8}-\d{6}.*\.log$", posixpath.basename(name))]
    return max(logs, key=posixpath.basename) if logs else None


def tail_entries(lines: int) -> int:
    """How many log entries to fetch for the last `lines` lines: an entry is a chunk of output, one line or
    several or part of one."""
    return min(5000, max(200, 5 * int(lines)))


def last_lines(chunks: list[str], lines: int) -> str:
    """The last `lines` lines of the text the output chunks make, ending with a newline ("" when empty)."""
    text = "".join(chunks)
    if not text:
        return ""
    kept = text.splitlines(keepends=True)[-max(1, int(lines)):]
    joined = "".join(kept)
    return joined if joined.endswith("\n") else joined + "\n"


def call_record(call_id: str, function: str, target: str, started_unix: float, gpu: str | None,
                max_hours: float | None, timeout_s: int | None, **details: Any) -> dict:
    """The record of one spawned call (JSON), with its deadline (THE RULE)."""
    return {"call_id": call_id, "function": function, "app": APP_NAME, "target": target,
            "started_unix": round(float(started_unix), 3), "started_utc": _utc(started_unix),
            "gpu": gpu, "max_hours": max_hours, "timeout_s": timeout_s,
            "deadline_unix": round(call_deadline(started_unix, timeout_s), 3), **details}


def newest_first(records: list[dict]) -> list[dict]:
    return sorted(records, key=lambda record: float(record.get("started_unix", 0)), reverse=True)


def _utc(unix: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(unix))


def call_deadline(spawned_unix: float, timeout_s: int | None, job_started_unix: float | None = None) -> float:
    """A spawned call's deadline: its container's start (`job_started_unix`, from <call id>.started.json) +
    its timeout + END_SLACK_MINUTES; before that start is known, the spawn + QUEUE_ALLOWANCE_HOURS + the
    timeout + END_SLACK_MINUTES."""
    timeout = float(timeout_s) if timeout_s else MAX_JOB_HOURS * 3600.0
    if job_started_unix is not None:
        return float(job_started_unix) + timeout + END_SLACK_MINUTES * 60.0
    return float(spawned_unix) + QUEUE_ALLOWANCE_HOURS * 3600.0 + timeout + END_SLACK_MINUTES * 60.0


def pending_deadline(started_unix: float, timeout_s: int | None) -> float:
    """The deadline of a launch that wrote its pending record at `started_unix`: the longest deploy, then
    the deadline of a call spawned then."""
    return call_deadline(float(started_unix) + DEPLOY_ALLOWANCE_MINUTES * 60.0, timeout_s)


def launch_deadline(record: dict) -> float:
    """A record's deadline. A call's comes from its job's start once known (`job_started_unix`, filled in
    from <call id>.started.json); a pending record (with or without a call id) counts from before its
    deploy."""
    started, timeout = float(record.get("started_unix", 0)), record.get("timeout_s")
    if "pending_id" in record:
        started += DEPLOY_ALLOWANCE_MINUTES * 60.0
    return call_deadline(started, timeout, record.get("job_started_unix"))


def pending_id(host: str, pid: int, now: float) -> str:
    """The id of a pending launch: this machine, this process, the time in milliseconds."""
    safe = re.sub(r"[^A-Za-z0-9.-]+", "-", host or "host").strip("-.") or "host"
    return f"pending-{safe[:40]}-{int(pid)}-{int(now * 1000)}"


def pending_path(target: str, pending: str) -> str:
    return f"{target}/{CALLS_DIR}/{pending}.json"


def pending_ids(file_names: list[str]) -> list[str]:
    """The pending launches among file names of a run's modal-calls/."""
    ids = []
    for name in file_names:
        base = posixpath.basename(name)
        if base.endswith(".json") and _PENDING_ID.match(base[:-5]):
            ids.append(base[:-5])
    return sorted(set(ids))


def pending_record(pending: str, function: str, target: str, now: float, host: str, pid: int,
                   timeout_s: int | None) -> dict:
    """What a launch writes before it deploys and spawns; `call_id` is filled in after the spawn."""
    return {"pending_id": pending, "call_id": None, "function": function, "app": APP_NAME, "target": target,
            "host": host, "pid": int(pid), "started_unix": round(float(now), 3), "started_utc": _utc(now),
            "timeout_s": timeout_s, "deadline_unix": round(pending_deadline(now, timeout_s), 3)}


def record_id(record: dict) -> str:
    return record.get("call_id") or record.get("pending_id") or "?"


@dataclass(frozen=True)
class CallState:
    state: str    # RUNNING, FINISHED, STOPPED, FAILED, CANCELLED, TIMED_OUT, UNKNOWN, STARTING or OVER
    detail: str   # a few words: the run's outcome, the error, ...
    result: Any = None
    ended: bool = True  # positively ended (or past its deadline); False: it may be running

    @property
    def running(self) -> bool:
        return not self.ended


def is_busy(record: dict, state: CallState, now: float) -> bool:
    """THE RULE, as `state_of_launch` applied it: not positively ended and not over."""
    return not state.ended


def describe_result(value: Any) -> CallState:
    """The state of a call that returned `value`: a training job's dict (with its outcome), an
    evaluation's dict, an exit code (export, check) or a text (fetch_data)."""
    if isinstance(value, dict) and "outcome" in value:
        words = (f"{value['outcome']} at update {value.get('step')} of {value.get('max_steps')} "
                 f"(this job started at {value.get('start_step')})")
        state = {"failed": FAILED, "stopped on time": STOPPED, "stopped": STOPPED}.get(value["outcome"], FINISHED)
        return CallState(state, words, value)
    if isinstance(value, dict) and "exit_code" in value:
        ok = value["exit_code"] == 0 and value.get("result", True) is not None
        step = (value.get("result") or {}).get("step") if isinstance(value.get("result"), dict) else None
        words = f"evaluated update {step}" if ok and step is not None else f"exit code {value['exit_code']}"
        return CallState(FINISHED if ok else FAILED, words, value)
    if isinstance(value, int) and not isinstance(value, bool):
        return CallState(FINISHED if value == 0 else FAILED, f"exit code {value}", value)
    text = str(value).strip().splitlines()
    return CallState(FINISHED, text[0] if text else "returned", value)


def classify_call(poll: str, value: Any = None, *, message: str = "", graph_status: str | None = None,
                  cancel_requested: bool = False) -> CallState:
    """A call's state from what polling it gave (POLL_*). An exception the call ended with is a
    cancellation when this machine asked for one (the record says so), Modal's call graph says TERMINATED
    or it is Modal's InputCancellation, else a failure. Not ready and no answer: not ended."""
    first = message.strip().splitlines()[0][:300] if message.strip() else "no message"
    if poll == POLL_PENDING:
        return CallState(RUNNING, "cancel requested, not ended yet" if cancel_requested else
                         "running (or waiting for its GPU)", ended=False)
    if poll == POLL_NO_ANSWER:
        return CallState(UNKNOWN, f"Modal gave no answer ({first}); it may be running", ended=False)
    if poll == POLL_RETURNED:
        return describe_result(value)
    if poll == POLL_TIMEOUT:
        return CallState(TIMED_OUT, "Modal's timeout ended it; checkpoints committed before that are kept")
    if poll == POLL_EXPIRED:
        return CallState(UNKNOWN, "ended; Modal no longer keeps its result")
    if poll == POLL_ERROR:
        if cancel_requested or graph_status == "TERMINATED" or message.startswith("InputCancellation"):
            return CallState(CANCELLED, "cancelled; the newest committed checkpoint is what remains")
        return CallState(FAILED, f"error: {first}")
    raise ValueError(f"unknown poll kind {poll!r}")


def started_path(target: str, call_id: str) -> str:
    return f"{target}/{CALLS_DIR}/{call_id}.started.json"


def state_of_launch(record: dict, now: float, result: Any = None,
                    poll: Callable[[str, bool], CallState] | None = None) -> CallState:
    """The state of one launch of a run (THE RULE). A result file (`result`, None when there is none) says
    it ended. A pending launch without a call id is STARTING until its deadline, then OVER. A call before
    its deadline is asked (`poll(call_id, cancel requested)`). Past its deadline: OVER without asking when
    its job's start is known; otherwise it is asked once more and stays busy only while Modal says it is
    still waiting (no answer, or an end: over or ended)."""
    if result is not None:
        return describe_result(result)
    deadline = launch_deadline(record)
    if not record.get("call_id"):
        if now >= deadline:
            return CallState(OVER, f"its deadline passed {_minutes(now - deadline)} ago: ended by now (not polled)")
        return CallState(STARTING, f"a launch on {record.get('host')} (process {record.get('pid')}) "
                                   f"{_minutes(now - float(record.get('started_unix', now)))} ago: deploying and "
                                   f"spawning, or it stopped during the spawn", ended=False)
    if now < deadline:
        return poll(record["call_id"], "cancelled_unix" in record)
    if record.get("job_started_unix") is not None:
        return CallState(OVER, f"its timeout ended {_minutes(now - deadline)} ago at the latest (not polled)")
    state = poll(record["call_id"], "cancelled_unix" in record)
    if not state.ended and state.state == UNKNOWN:
        return CallState(OVER, f"never seen to start in {QUEUE_ALLOWANCE_HOURS:g} h and Modal gives no answer: "
                               f"counted as over")
    if not state.ended:
        return CallState(state.state, f"still waiting for its GPU after {QUEUE_ALLOWANCE_HOURS:g} h, as Modal "
                                      f"says ({state.detail})", state.result, ended=False)
    return state


def _launch_order(record: dict) -> tuple[float, str]:
    return float(record.get("started_unix", 0)), str(record.get("pending_id", ""))


def _until(deadline: float, now: float) -> str:
    if deadline > now:
        return (f"it counts as running until {_utc(deadline)} ({_minutes(deadline - now)} from now) unless Modal "
                f"reports it ended")
    return "it counts as running while Modal says it is waiting"


def refuse_if_running(target: str, calls: list[tuple[dict, CallState]], now: float,
                      functions: tuple[str, ...] = ("train_job",), own: dict | None = None) -> None:
    """Refuse while the run is busy with a launch of `functions` (THE RULE). `own` is this launch's pending
    record: it is left out, and so are pending launches without a call id that began after it (they
    refuse themselves when they check), so of two launches at once exactly one goes on."""
    def counts(record: dict) -> bool:
        if record.get("function") not in functions:
            return False
        if own is None or "pending_id" not in record or record.get("call_id"):
            return True
        return record.get("pending_id") != own.get("pending_id") and _launch_order(record) < _launch_order(own)

    busy = [(record, state) for record, state in calls if counts(record) and is_busy(record, state, now)]
    if not busy:
        return
    record, state = sorted(busy, key=lambda item: launch_deadline(item[0]))[-1]
    deadline = launch_deadline(record)
    quoted = shlex.quote(target)
    until = _until(deadline, now)
    head = (f"Not started: {record_id(record)} ({record.get('function')}, started {record.get('started_utc')}) on "
            f"ncm-runs:{target}: {state.detail}; {until}. Two jobs on one run directory would write the same "
            f"files.\n  follow it:  {CLI} status --run-dir {quoted}")
    if record.get("call_id"):
        raise GuardError(head + f"\n  stop it:    {CLI} cancel --call-id {record['call_id']} --run-dir {quoted}")
    raise GuardError(head + f"\n  It has no call id yet. If that launch was interrupted during its spawn, a job may "
                            f"run without a record: look for a running {APP_NAME} call with `modal app list` and "
                            f"the dashboard, and stop it there.")


def pick_call_to_cancel(target: str, calls: list[tuple[dict | None, str, CallState]], now: float) -> str:
    """The call `cancel --run-dir` stops: the busy training call, else the busy evaluation. Refused when
    none is busy, or when more than one of the chosen kind is: then --call-id says which."""
    busy = [(record, call_id) for record, call_id, state in calls
            if record and _CALL_ID.match(call_id) and is_busy(record, state, now)]
    chosen = [item for item in busy if item[0].get("function") == "train_job"] or busy
    if not chosen:
        raise GuardError(f"No running recorded call for ncm-runs:{target}")
    if len(chosen) > 1:
        listed = "\n".join(f"  {call_id}  {record.get('function')}, started {record.get('started_utc')}"
                           for record, call_id in chosen)
        raise GuardError(f"More than one call of ncm-runs:{target} may be running; cancel one with --call-id:\n"
                         + listed)
    return chosen[0][1]


def follow_text(call_id: str, target: str | None) -> str:
    """The commands that follow a spawned call, from any terminal."""
    where = f"--run-dir {shlex.quote(target)}" if target else f"--call-id {call_id}"
    return "\n".join([
        "This machine can now close the terminal, sleep or shut down: the job does not depend on it.",
        f"  state:   {CLI} status {where}",
        f"  log:     {CLI} logs --call-id {call_id} --follow    (Ctrl-C stops following, not the job)",
        f"  cancel:  {CLI} cancel --call-id {call_id}{' --run-dir ' + shlex.quote(target) if target else ''}",
    ])


def _minutes(seconds: float) -> str:
    return f"{seconds / 60:.1f} min" if seconds < 5400 else f"{seconds / 3600:.1f} h"


def call_line(record: dict | None, call_id: str, state: CallState, now: float) -> str:
    """One line per call for `status`."""
    head = call_id
    if record:
        head += f"  {record.get('function', '?')}"
        if record.get("gpu"):
            head += f"  {record['gpu']}, max {record.get('max_hours'):g} h"
        head += f", started {record.get('started_utc')}"
    text = f"{head}: {state.state.upper()}, {state.detail}"
    if record and is_busy(record, state, now):
        started = float(record.get("started_unix", now))
        deadline = launch_deadline(record)
        text += (f"; for {_minutes(now - started)}, counts as running until {_utc(deadline)} at the latest"
                 if deadline > now else f"; for {_minutes(now - started)}")
    return text


def status_report(target: str | None, calls: list[tuple[dict | None, str, CallState]], newest_step: int | None,
                  now: float) -> str:
    """What `status` prints: the run's newest checkpoint, its calls and pending launches (newest first) and
    what to do next. The log and cancel hints follow the newest busy call; whether the run is finished or
    should be continued follows the newest training call (an evaluation after it does not hide that)."""
    lines = []
    if target:
        found = f"newest checkpoint at update {newest_step}" if newest_step is not None else "no checkpoint yet"
        lines.append(f"ncm-runs:{target}: {found}")
    if not calls:
        lines.append(f"No recorded call (records are in {target}/{CALLS_DIR}/)." if target else "No call.")
        return "\n".join(lines)
    for record, call_id, state in calls:
        lines.append(call_line(record, call_id, state, now))

    def busy(record, state):
        return (is_busy(record, state, now) if record else not state.ended)

    run_dir = f" --run-dir {shlex.quote(target)}" if target else ""
    running = [call_id for record, call_id, state in calls if busy(record, state) and _CALL_ID.match(call_id)]
    if running:
        lines += [f"  log:     {CLI} logs --call-id {running[0]} --follow",
                  f"  cancel:  {CLI} cancel --call-id {running[0]}{run_dir}"]
    trains = [(record, state) for record, call_id, state in calls
              if record and record.get("function") == "train_job" and _CALL_ID.match(call_id)]
    if not trains:
        return "\n".join(lines)
    record, state = trains[0]
    if busy(record, state):
        pass
    elif record.get("continue_command") and state.state == FAILED:
        lines.append(f"The training call failed; read its log first ({CLI} logs --call-id {record_id(record)}). "
                     f"Its committed checkpoints resume with:\n  " + record["continue_command"])
    elif record.get("continue_command") and state.state in (STOPPED, TIMED_OUT, CANCELLED, UNKNOWN, OVER):
        note = " (train.deadline_unix is left out: it applied to that job only)" if record.get("deadline_dropped") \
            else ""
        lines.append(f"The run may not be finished. Continue it from the newest checkpoint{note}:\n  "
                     + record["continue_command"])
    elif state.state == FINISHED and not running:
        lines.append("Nothing is left running. Next: evaluate, export, check, download "
                     "(docs/dev-notes.md, 'Running on Modal').")
    return "\n".join(lines)


# --- the deployed code --------------------------------------------------------------------------------

def code_tag(files: dict[str, bytes]) -> str:
    """A short fingerprint of the code a deployment carries (path -> content of every file that goes into
    the image or its mounts): the deployment's tag, compared before every spawn."""
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.encode() + b"\0" + str(len(files[path])).encode() + b"\0" + files[path])
    return "code-" + digest.hexdigest()[:12]


def newest_tag(history: list[dict]) -> str | None:
    """The tag of the newest version in `modal app history --json` rows (keys `version` and `tag`; the
    column titles `Version` and `Tag` are read too), or None."""
    def field_of(row: dict, name: str):
        return row.get(name, row.get(name.title()))

    def version(row: dict) -> int:
        try:
            return int(str(field_of(row, "version") or "v0").lstrip("v"))
        except ValueError:
            return 0

    if not history:
        return None
    return field_of(max(history, key=version), "tag") or None


# --- the launch ---------------------------------------------------------------------------------------

class LaunchOps(Protocol):
    """What `start_training` and `launch` need from Modal and this machine (fakes in the tests)."""

    def load(self, config: str, overrides: list[str], machine: str | None) -> Any: ...
    def checkpoint_files(self, run_dir: str) -> list[str]: ...
    def calls(self, target: str) -> list[tuple[dict, CallState]]: ...
    def ensure_deployed(self) -> None: ...
    def app_url(self) -> str: ...
    def spawn(self, function: str, args: list, gpu: str | None, timeout_s: int | None) -> str: ...
    def write_record(self, path: str, record: dict) -> None: ...
    def remove_record(self, path: str) -> None: ...


@dataclass
class Launched:
    call_id: str
    record: dict | None = None
    lines: list[str] = field(default_factory=list)


def launch(ops: LaunchOps, say: Callable[[str], None], function: str, args: list, *, gpu: str | None,
           timeout_s: int | None, max_hours: float | None, target: str | None, details: dict,
           clock: Callable[[], float] = time.time, host: str | None = None, pid: int | None = None) -> Launched:
    """Deploy when needed, spawn `function` on the deployed app, write its records next to `target` (when
    given), print the call id and the commands that follow it. Called only after the guard let it go.

    With a `target`: the pending record is written first (nothing starts when it cannot be); after the
    deploy the run is checked again (THE RULE, `function`'s launches only); the pending record is deleted
    only when the launch stops there, before the spawn request. Once the spawn request is sent the pending
    record stays, and the call id is written into it as soon as the spawn returns, before anything else."""
    pending = pending_file = None
    if target:
        host = host if host is not None else socket.gethostname()
        pid = pid if pid is not None else os.getpid()
        now = clock()
        name = pending_id(host, pid, now)
        pending = pending_record(name, function, target, now, host, pid, timeout_s)
        pending_file = pending_path(target, name)
        try:
            ops.write_record(pending_file, pending)
        except Exception as error:
            raise GuardError(f"Not started: the pending record could not be written to ncm-runs ({error}); "
                             f"nothing was deployed or spawned.") from error
    try:
        ops.ensure_deployed()
        if target:  # again, right before the spawn: another launch may have begun while this one deployed
            refuse_if_running(target, ops.calls(target), clock(), functions=(function,), own=pending)
    except BaseException:  # stopped before the spawn request: no job can exist for this launch
        if pending_file:
            try:
                ops.remove_record(pending_file)
            except Exception as error:
                say(f"WARNING: the pending record ncm-runs:{pending_file} could not be removed ({error}); it "
                    f"keeps the run busy until {_utc(pending['deadline_unix'])}.")
        raise
    try:
        call_id = ops.spawn(function, args, gpu, timeout_s)
    except BaseException:  # the request may have reached Modal: the pending record stays
        if pending_file:
            say(f"The spawn did not return. A job may have started all the same: the pending record "
                f"ncm-runs:{pending_file} keeps the run busy until {_utc(pending['deadline_unix'])}; "
                f"look for a running {APP_NAME} call with `modal app list` and the dashboard.")
        raise
    if pending_file:  # first thing after the spawn: the call id, so the launch can be followed and cancelled
        try:
            ops.write_record(pending_file, {**pending, "call_id": call_id})
        except Exception as error:
            say(f"WARNING: the call id {call_id} could not be written into ncm-runs:{pending_file} ({error}).")
    started = clock()
    record = None
    if target:
        record = call_record(call_id, function, target, started, gpu, max_hours, timeout_s, **details)
        try:
            ops.write_record(record_path(target, call_id), record)
        except Exception as error:  # the job runs anyway; it can still be followed by its call id
            say(f"WARNING: the record could not be written ({error}); the job runs anyway. Keep the call id "
                f"{call_id}: status, logs and cancel take --call-id.")
            record = None
    say(f"Started {function} as call {call_id} on the deployed app {APP_NAME}"
        f"{' (' + gpu + ', Modal timeout ' + format(timeout_s / 3600, 'g') + ' h)' if gpu and timeout_s else ''}.\n"
        f"  call: https://modal.com/id/{call_id}\n"
        f"  app:  {ops.app_url()}")
    if record:
        say(f"Record: ncm-runs:{record_path(target, call_id)} (the run counts as busy until "
            f"{_utc(record['deadline_unix'])} unless the job is seen to end before)")
    say(follow_text(call_id, target))
    return Launched(call_id, record)


def start_training(ops: LaunchOps, say: Callable[[str], None], *, stage: str, config: str, gpu: str,
                   max_hours: float, yes: bool, overrides: str, machine: str,
                   clock: Callable[[], float] = time.time, host: str | None = None,
                   pid: int | None = None) -> Launched | None:
    """`train`: check the arguments and the config, read the run's newest checkpoint, refuse while a call
    of the run may be running (THE RULE), print the estimate and apply the cost guard; only then `launch`:
    pending record, deploy (when the code changed), check again, spawn, call id, record. Returns None when
    nothing was started because the run is finished; raises GuardError when refused."""
    if stage not in ("tokenizer", "generator"):
        raise GuardError(f"--stage must be tokenizer or generator, got {stage!r}")
    if gpu not in GPU_USD_PER_HOUR:
        raise GuardError(f"--gpu must be one of {', '.join(GPU_USD_PER_HOUR)}")
    config = config_path(config)
    items = parse_overrides(overrides)
    check_train_overrides(items)
    chosen = machine_arg(machine)
    machine_name = GPU_MACHINE[gpu] if chosen == "" else chosen
    loaded = ops.load(config, items, machine_name)
    if loaded.stage != stage:
        raise GuardError(f"{config} is a {loaded.stage} config, not a {stage} config")
    run_dir = volume_path(loaded.run_dir, "runs", "run_dir")
    max_steps = int(loaded.train.max_steps)
    found = latest_step(ops.checkpoint_files(run_dir))
    start_step = found or 0
    say(f"Run directory: ncm-runs:{run_dir} "
        f"({'newest checkpoint at update ' + str(found) if found is not None else 'no checkpoint: fresh start'})")
    refuse_if_running(run_dir, ops.calls(run_dir), clock(), functions=("train_job",))
    if start_step >= max_steps:
        say(f"Already finished: the newest checkpoint is at update {start_step} of {max_steps}. "
            f"Nothing started, nothing billed.")
        return None

    same_command, dropped = continue_command(CLI, stage, config, gpu, max_hours, machine, items)
    global_batch = int(loaded.train.global_batch_size)
    est = estimate(gpu, stage, start_step, max_steps, global_batch,
                   max_hours if max_hours > 0 else MAX_JOB_HOURS, eval_every=0,  # Modal training jobs do not evaluate
                   checkpoint_minutes=CHECKPOINT_EVERY_MINUTES, milestone_every=int(loaded.checkpoint.every_steps),
                   checkpoint_keep=int(loaded.checkpoint.keep), weight_ema=weight_ema_enabled(loaded))
    say("\n" + format_estimate(est, int(loaded.train.batch_size), bool(loaded.train.compile),
                               max_hours_given=max_hours > 0))
    say("Evaluations:       none during training (eval.every_steps=0); score checkpoints with the evaluate "
        "command\n")
    hours = check_go(max_hours, yes)
    timeout_s = timeout_seconds(hours)
    update_s = global_batch / est.speed.windows_per_s
    now = clock()  # enough time for start-up and an update, and a user deadline far enough ahead?
    deadline_unix(now, timeout_s, update_s, now, loaded.train.deadline_unix)
    return launch(ops, say, "train_job", [stage, config, items, machine_name, gpu, timeout_s, same_command],
                  gpu=gpu, timeout_s=timeout_s, max_hours=hours, target=run_dir, clock=clock,
                  host=host, pid=pid,
                  details={"stage": stage, "config": config, "overrides": items, "machine": machine,
                           "continue_command": same_command, "deadline_dropped": dropped})


def result_text(value: Any) -> str:
    """The JSON a training job writes as <call id>.result.json."""
    return json.dumps(value, indent=1, sort_keys=True, default=str)
