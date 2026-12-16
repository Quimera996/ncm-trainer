"""Data-parallel training on several processes of one machine, launched by `torchrun`.

    torchrun --standalone --nproc_per_node=2 -m ncm_train.cli tokenizer --config ...

torchrun sets WORLD_SIZE, RANK and LOCAL_RANK; without them (or with WORLD_SIZE=1) training is the one
process it always was and nothing here runs. With them, every process trains the same model on its
own share of every micro-batch, and the update is the one a single process would make with the whole
micro-batch:

- the windows: with `train.batch_size` b per process and N processes, micro-batch m of update s is the
  b x N windows a single process with batch b x N draws for (seed, s, m); process r takes rows
  r*b .. (r+1)*b - 1 of them (`process_rows`). The micro-batches per update are
  global_batch_size / (b x N) (`accumulation_steps`);
- the gradients: summed over the processes once per update, after the last micro-batch's backward,
  and divided by N (`all_reduce_gradients`). Every micro-batch loss is a mean over its windows (the
  tokenizer's cross-entropy over the positions counted in all processes), so the mean over processes
  is the loss of the whole micro-batch, and the averaged gradient is the single process's gradient;
- the tokenizer's codebooks: upstream's quantizer (and the lean one) sum the EMA counts and sums over
  the processes in every training forward, so every process applies the statistics of the whole
  micro-batch with the same decay (see `tokenizer_trainer.micro_batch_ema_decay`); dead-code restarts
  draw their source rows from the whole micro-batch (`use_distributed_restart`);
- random numbers: every process seeds torch's generators from (seed, update) as a single process
  does, so the draws that must be shared (nested dropout's decision and level on the CPU generator,
  the corruption of the generator's conditioning from its own generator) are the same everywhere. On
  CUDA the GPU generator of process r > 0 is seeded apart (`seed_process_device`), so dropout masks
  differ between processes; the dead-code restart rows come from process 0.

Process 0 alone writes checkpoints, logs and console output and evaluates; the others wait for it.
"""

from __future__ import annotations

import os
import sys
import types
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist

from ncm_train.data import derived_seed
from ncm_train.runtime import pick_device

# How long a process waits for the others at a collective: process 0 evaluates and saves while the
# others wait at a barrier, and a full evaluation of the generator on a T4 takes minutes.
PROCESS_GROUP_TIMEOUT = timedelta(minutes=60)
GRADIENT_BUCKET_BYTES = 64 << 20  # one all-reduce per this many bytes of gradients
STREAM_TORCH_DEVICE = 5  # seeds of the GPU generator of processes 1.. (0..3: data.STREAM_*, 4: k-means)


@dataclass(frozen=True)
class Processes:
    """Where this process stands: its rank, how many processes train together, its GPU index."""

    rank: int = 0
    world_size: int = 1
    local_rank: int = 0

    @property
    def enabled(self) -> bool:
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0


SINGLE = Processes()


def _environment_number(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"the environment variable {name} must be a whole number, got {value!r}") from None


def launched_world_size() -> int:
    """WORLD_SIZE as a launcher set it; 1 when it is not set."""
    return _environment_number("WORLD_SIZE", 1)


def launch_environment() -> Processes:
    """The processes torchrun (or any launcher setting WORLD_SIZE, RANK, LOCAL_RANK) started; one
    process when WORLD_SIZE is not set or 1 (a stray RANK or LOCAL_RANK is then ignored). Several
    processes must all run on this machine (LOCAL_WORLD_SIZE, when set, equals WORLD_SIZE)."""
    world_size = launched_world_size()
    if world_size == 1:
        return SINGLE
    local_world_size = _environment_number("LOCAL_WORLD_SIZE", world_size)
    if local_world_size != world_size:
        raise ValueError(f"training runs on the GPUs of one machine only: LOCAL_WORLD_SIZE={local_world_size} "
                         f"processes here, WORLD_SIZE={world_size} in all. Start every process on one machine "
                         f"(torchrun --standalone --nproc_per_node=N)")
    rank = _environment_number("RANK", 0)
    local_rank = _environment_number("LOCAL_RANK", rank)
    if world_size < 1 or not 0 <= rank < world_size or local_rank < 0:
        raise ValueError(f"inconsistent launch environment: WORLD_SIZE={world_size}, RANK={rank}, "
                         f"LOCAL_RANK={local_rank}")
    return Processes(rank=rank, world_size=world_size, local_rank=local_rank)


def process_device(name: str, processes: Processes) -> torch.device:
    """The device of this process: `device` as for one process, and with several processes the GPU of
    its local rank (`auto` and `cuda`) or the CPU. MPS has no backend for several processes."""
    if not processes.enabled:
        return pick_device(name)
    device = torch.device("cuda" if name == "auto" and torch.cuda.is_available() else
                          "cpu" if name == "auto" else name)
    if device.type == "cuda":
        count = torch.cuda.device_count()
        if processes.local_rank >= count:
            raise ValueError(f"process {processes.rank} has local rank {processes.local_rank}, but only {count} "
                             f"CUDA device(s) are visible: start at most {count} processes per machine")
        if device.index is not None and device.index != processes.local_rank:
            raise ValueError(f"device {name} with several processes: each process takes the GPU of its local rank; "
                             f"set device to auto or cuda")
        return torch.device("cuda", processes.local_rank)
    if device.type != "cpu":
        raise ValueError(f"training on several processes needs CUDA (NCCL) or the CPU (gloo), not {device.type}")
    return device


def planned_processes() -> Processes:
    """The processes of this training: those of a process group the caller started, else those the launch
    environment names. Nothing is started."""
    if dist.is_available() and dist.is_initialized():
        return Processes(rank=dist.get_rank(), world_size=dist.get_world_size(),
                         local_rank=_environment_number("LOCAL_RANK", dist.get_rank()))
    return launch_environment()


def setup(device_name: str) -> tuple[Processes, torch.device]:
    """This process's place and device. With several processes the process group is started here (NCCL on
    CUDA, gloo on the CPU) unless the caller started it already, and the process's GPU becomes the current
    one. One process: (SINGLE, the device `pick_device` picks); nothing is started."""
    processes = planned_processes()
    if not processes.enabled:
        return SINGLE, pick_device(device_name)
    device = process_device(device_name, processes)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", rank=processes.rank,
                                world_size=processes.world_size, timeout=PROCESS_GROUP_TIMEOUT,
                                **({"device_id": device} if device.type == "cuda" else {}))
    return processes, device


def shutdown() -> None:
    """End the process group, when there is one."""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def quiet_other_processes(processes: Processes) -> None:
    """Send the standard output of every process but the first to nowhere: one console, not N copies.
    Errors (standard error, tracebacks) still show."""
    if processes.enabled and not processes.is_main:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 - for the life of the process


def accumulation_steps(global_batch: int, batch_size: int, world_size: int) -> int:
    """Micro-batches per update when `world_size` processes each take `batch_size` windows per micro-batch."""
    per_micro_batch = batch_size * world_size
    if global_batch % per_micro_batch != 0:
        raise ValueError(
            f"train.global_batch_size ({global_batch}) must be a multiple of train.batch_size ({batch_size}) x "
            f"{world_size} processes = {per_micro_batch}: every process takes train.batch_size windows of every "
            f"micro-batch"
        )
    return global_batch // per_micro_batch


def process_rows(indices: np.ndarray, processes: Processes) -> np.ndarray:
    """This process's share of a micro-batch's window indices: the r-th of N equal consecutive parts."""
    if not processes.enabled:
        return indices
    share = len(indices) // processes.world_size
    return indices[processes.rank * share : (processes.rank + 1) * share]


def seed_process_device(seed: int, step: int, processes: Processes, device: torch.device) -> None:
    """After `runtime.seed_step`: give the GPU generator of process r > 0 seeds of its own, so its dropout
    masks are not process 0's. The CPU generator stays as seeded: the draws every process must share
    (nested dropout's decision and level) are made there. On the CPU every draw shares one generator, so
    there processes keep the same seeds and repeat each other's dropout masks (CPU runs are for tests)."""
    if processes.enabled and processes.rank > 0 and device.type == "cuda":
        state = derived_seed(seed, STREAM_TORCH_DEVICE, step, processes.rank).generate_state(1, dtype=np.uint64)[0]
        torch.cuda.manual_seed(int(state % (2**63 - 1)))


def broadcast_module(module: torch.nn.Module) -> None:
    """Give every process process 0's parameters and buffers (after a fresh start's initialisation, which
    on CUDA need not be bit-identical between GPUs, or a resume)."""
    with torch.no_grad():
        for tensor in [*module.parameters(), *module.buffers()]:
            dist.broadcast(tensor.data, src=0)


def all_reduce_gradients(parameters: list[torch.nn.Parameter], world_size: int,
                         bucket_bytes: int = GRADIENT_BUCKET_BYTES) -> None:
    """Replace every gradient by its mean over the processes: summed in buckets of flattened gradients,
    divided by `world_size`.

    A parameter that has a gradient in some process but not in another gets zeros there first (a process
    whose part of the batch did not use it); one without a gradient anywhere keeps None, as it would in a
    single process (AdamW leaves it alone)."""
    if not parameters:
        return
    device = parameters[0].device
    has_gradient = torch.tensor([p.grad is not None for p in parameters], dtype=torch.int32, device=device)
    dist.all_reduce(has_gradient, op=dist.ReduceOp.MAX)
    gradients = []
    for parameter, flag in zip(parameters, has_gradient.tolist(), strict=True):
        if flag and parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        if flag:
            gradients.append(parameter.grad)
    buckets: list[list[torch.Tensor]] = []
    size = 0
    for gradient in gradients:
        nbytes = gradient.numel() * gradient.element_size()
        if (not buckets or size + nbytes > bucket_bytes or buckets[-1][0].dtype != gradient.dtype
                or buckets[-1][0].device != gradient.device):
            buckets.append([])
            size = 0
        buckets[-1].append(gradient)
        size += nbytes
    for bucket in buckets:
        flat = torch.cat([g.reshape(-1) for g in bucket])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(world_size)
        offset = 0
        for gradient in bucket:
            gradient.copy_(flat[offset : offset + gradient.numel()].view_as(gradient))
            offset += gradient.numel()


def mean_over_processes(values: dict[str, torch.Tensor], world_size: int) -> dict[str, torch.Tensor]:
    """The mean over the processes of every tensor of `values` (one all-reduce for all of them)."""
    if not values:
        return values
    names = sorted(values)
    parts = [torch.as_tensor(values[name]).float().reshape(-1) for name in names]
    flat = torch.cat(parts)
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat.div_(world_size)
    result, offset = {}, 0
    for name, part in zip(names, parts, strict=True):
        result[name] = flat[offset : offset + part.numel()].view(torch.as_tensor(values[name]).shape)
        offset += part.numel()
    return result


def broadcast_flags(flags: list[bool], device: torch.device) -> list[bool]:
    """Process 0's values of `flags`, in every process (decisions taken on process 0's clock)."""
    tensor = torch.tensor([int(flag) for flag in flags], dtype=torch.int32, device=device)
    dist.broadcast(tensor, src=0)
    return [bool(value) for value in tensor.tolist()]


def broadcast_object(value, processes: Processes):
    """Process 0's `value` (anything picklable), in every process."""
    if not processes.enabled:
        return value
    holder = [value]
    dist.broadcast_object_list(holder, src=0)
    return holder[0]


def barrier(processes: Processes) -> None:
    if processes.enabled:
        dist.barrier()


@torch.no_grad()
def distributed_restart_dead_codes(self, flat_input, ema_cs, ema_w, emb_i):
    """Upstream's `_restart_dead_codes` for a micro-batch split over the processes.

    Upstream replaces every dead code (EMA count below `restart_threshold`) by an input row drawn with
    `torch.randint(0, rows)` from the level's inputs. Here the rows are those of the whole micro-batch:
    the processes hold equal consecutive parts of it, in rank order, as one process holds it whole. The
    draw is process 0's (`randint(0, rows of the whole micro-batch)`, the call a single process makes), the
    row comes from the process that holds it, and every process gets it by a sum in which the others add
    zeros. The dead codes are the same in every process: their EMA counts are (summed statistics)."""
    dead = ema_cs < self.restart_threshold
    n_dead = int(dead.sum().item())
    if n_dead == 0 or flat_input.shape[0] == 0:
        return
    rank, world_size = dist.get_rank(), dist.get_world_size()
    rows = flat_input.shape[0]
    source = torch.randint(0, rows * world_size, (n_dead,), device=flat_input.device)
    dist.broadcast(source, src=0)
    local = source - rank * rows
    mine = (local >= 0) & (local < rows)
    new_vecs = torch.zeros(n_dead, flat_input.shape[1], dtype=emb_i.weight.dtype, device=flat_input.device)
    new_vecs[mine] = flat_input[local[mine]].to(emb_i.weight.dtype)
    dist.all_reduce(new_vecs, op=dist.ReduceOp.SUM)
    emb_i.weight.data[dead] = new_vecs
    ema_w[dead] = new_vecs
    ema_cs[dead] = self.restart_threshold


def use_distributed_restart(vq: torch.nn.Module) -> None:
    """Make this quantizer instance restart dead codes from the whole micro-batch
    (`distributed_restart_dead_codes`); upstream's class is not touched. Both upstream's forward and the
    lean one call `self._restart_dead_codes`."""
    vq._restart_dead_codes = types.MethodType(distributed_restart_dead_codes, vq)


@torch.no_grad()
def synchronize_codebook_hits(vq: torch.nn.Module) -> None:
    """Make every process's `codebook_hit_<level>` flags the union over the processes: the codes chosen
    anywhere in the micro-batches so far, as a single process records them."""
    for level in range(len(vq.levels)):
        hits = getattr(vq, f"codebook_hit_{level}")
        merged = hits.to(torch.int32)
        dist.all_reduce(merged, op=dist.ReduceOp.MAX)
        hits.copy_(merged.to(hits.dtype))
