"""Training checkpoints: written atomically, loaded with `weights_only=True`."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import torch

_NAME = re.compile(r"^step_(\d+)\.pt$")
TEMPORARY_SUFFIX = ".tmp"


def atomic_save(payload: dict, path: Path) -> None:
    """Write `payload` to `path` so that a crash never leaves a half-written file behind.

    The file is written under a temporary name in the same directory and then renamed over the
    target, which is atomic on POSIX and on Windows.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + TEMPORARY_SUFFIX)
    try:
        with open(temporary, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)  # a failed write leaves nothing behind
        raise


def remove_stale_temporaries(directory: Path) -> list[Path]:
    """Delete `*.pt.tmp` files a killed process left in `directory`; returns what was removed."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    stale = sorted(directory.glob(f"*.pt{TEMPORARY_SUFFIX}"))
    for path in stale:
        path.unlink(missing_ok=True)
    return stale


def checkpoint_path(directory: Path, step: int) -> Path:
    return Path(directory) / f"step_{step:08d}.pt"


def list_checkpoints(directory: Path) -> list[tuple[int, Path]]:
    """(step, path) of every checkpoint in `directory`, oldest first."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    found = [(int(m.group(1)), p) for p in directory.iterdir() if (m := _NAME.match(p.name))]
    return sorted(found)


def latest_checkpoint(directory: Path) -> Path | None:
    found = list_checkpoints(directory)
    return found[-1][1] if found else None


def prune_checkpoints(directory: Path, keep: int, milestone_every: int = 0) -> None:
    """Delete all but the newest `keep` checkpoints (keep <= 0 keeps everything). With `milestone_every`
    above 0, the checkpoints at a multiple of it (the milestones) are never deleted and not counted:
    `keep` applies to the other ones (timed saves, the save at a time limit)."""
    if keep <= 0:
        return
    found = list_checkpoints(directory)
    if milestone_every > 0:
        found = [(step, path) for step, path in found if step % milestone_every != 0]
    for _, path in found[:-keep]:
        path.unlink(missing_ok=True)


def load_checkpoint(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def state_fingerprint(state: dict) -> str:
    """A hash of a state dict's tensors, to tell whether two tokenizers are the same weights."""
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def cpu_state(module: torch.nn.Module) -> dict:
    """The module's state dict as detached CPU tensors."""
    return {name: tensor.detach().cpu().clone() for name, tensor in module.state_dict().items()}
