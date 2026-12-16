"""Device, precision and random-number handling shared by both trainers."""

from __future__ import annotations

import contextlib
import functools
from dataclasses import dataclass

import numpy as np
import torch

from ncm_train.data import STREAM_TORCH, derived_seed

PRECISIONS = ("auto", "bf16", "fp16", "fp32")


def pick_device(name: str = "auto") -> torch.device:
    """`auto` takes CUDA, then MPS, then CPU. Anything else is passed to torch as is."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _native_bf16() -> bool:
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:  # older torch without the keyword
        return bool(torch.cuda.is_bf16_supported())


@dataclass(frozen=True)
class Precision:
    """Mixed precision for the forward pass. Autocast runs on CUDA only; MPS and CPU train in FP32."""

    name: str
    device_type: str
    dtype: torch.dtype | None

    @property
    def enabled(self) -> bool:
        return self.dtype is not None

    @property
    def needs_grad_scaler(self) -> bool:
        return self.dtype is torch.float16

    def autocast(self):
        if not self.enabled:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device_type, dtype=self.dtype)


def pick_precision(name: str, device: torch.device) -> Precision:
    """`auto`: BF16 on a GPU that has it natively, FP16 on other CUDA GPUs (e.g. T4), FP32 elsewhere."""
    if name not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {name!r}")
    if device.type != "cuda" or name == "fp32":
        return Precision("fp32", device.type, None)
    if name == "auto":
        name = "bf16" if _native_bf16() else "fp16"
    return Precision(name, device.type, torch.bfloat16 if name == "bf16" else torch.float16)


def no_autocast(device_type: str):
    """A block that runs in FP32 even inside an autocast block (autocast is only ever on for CUDA)."""
    if device_type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", enabled=False)


def without_autocast(module: torch.nn.Module, device_type: str) -> None:
    """Make `module` always run in FP32, even when called inside an autocast block.

    Wraps the instance's `forward`; the upstream class is not touched.
    """
    forward = module.forward

    @functools.wraps(forward)
    def fp32_forward(*args, **kwargs):
        with no_autocast(device_type):
            return forward(*[a.float() if torch.is_tensor(a) and a.is_floating_point() else a for a in args],
                           **kwargs)

    module.forward = fp32_forward


def use_cudnn_benchmark(enabled: bool, device: torch.device) -> None:
    """`train.cudnn_benchmark`: on CUDA, let cuDNN time its algorithms for each new convolution shape and keep
    the fastest (`torch.backends.cudnn.benchmark`, process-wide). The algorithms compute the same convolution
    in the same precision, in another order of operations; which one wins can differ from run to run, so CUDA
    runs are not bitwise repeatable with it. Off (false) or off CUDA nothing is changed."""
    if enabled and device.type == "cuda":
        torch.backends.cudnn.benchmark = True


@contextlib.contextmanager
def cudnn_benchmark_during(enabled: bool, device: torch.device):
    """`use_cudnn_benchmark` for the block (the training loop), then `torch.backends.cudnn.benchmark` put back as it
    was: a model built only to evaluate, and whatever runs after training in the same process, keep their own."""
    before = torch.backends.cudnn.benchmark
    use_cudnn_benchmark(enabled, device)
    try:
        yield
    finally:
        torch.backends.cudnn.benchmark = before


def seed_step(seed: int, step: int) -> None:
    """Seed torch's global generators (CPU, CUDA, MPS) for update `step`.

    Dropout, nested dropout and dead-code restarts draw from the global generators. Seeding them from
    (seed, step) before every update makes the random numbers of an update depend on nothing but its
    number, so a resumed run draws exactly what the uninterrupted run would have drawn.
    """
    state = derived_seed(seed, STREAM_TORCH, step).generate_state(1, dtype=np.uint64)[0]
    torch.manual_seed(int(state % (2**63 - 1)))


def cpu_generator(seed: int, stream: int, *counters: int) -> torch.Generator:
    state = derived_seed(seed, stream, *counters).generate_state(1, dtype=np.uint64)[0]
    return torch.Generator().manual_seed(int(state % (2**63 - 1)))


def release_cached_memory(device: torch.device) -> None:
    """Hand the allocator's cached blocks back, so evaluation does not stack on top of training's peak."""
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
