"""Learning-rate schedule: linear warmup to the peak, then a decay to the floor."""

from __future__ import annotations

import math

SHAPES = ("cosine", "linear", "constant")


def learning_rate(step: int, *, peak: float, floor: float, warmup_steps: int, max_steps: int,
                  shape: str = "cosine") -> float:
    """Learning rate of update number `step` (0-based).

    Warmup rises linearly and reaches `peak` on update `warmup_steps - 1`. After it, `shape` decides how
    the rate falls to `floor`, which it reaches on the last update (`constant` stays at the peak).
    """
    if shape not in SHAPES:
        raise ValueError(f"lr.shape must be one of {SHAPES}, got {shape!r}")
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    if shape == "constant":
        return peak
    span = max(max_steps - 1 - warmup_steps, 1)
    progress = min(max((step - warmup_steps) / span, 0.0), 1.0)
    if shape == "linear":
        return peak + (floor - peak) * progress
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


# The ncm-repo (M3) trainer's shapes: warmup-stable-decay first, the others as above.
REPO_SHAPES = ("wsd", *SHAPES)


def wsd_learning_rate(step: int, *, peak: float, floor: float, warmup_steps: int, max_steps: int,
                      decay_steps: int) -> float:
    """Warmup-stable-decay (design section 6): linear warmup to `peak` (reached on update `warmup_steps - 1`), flat at
    the peak, then a straight line to `floor` over the last `decay_steps` updates (`floor` on the last update). The
    decay starts at update max(warmup_steps, max_steps - decay_steps); `decay_steps` 0 keeps the peak to the end."""
    if decay_steps < 0:
        raise ValueError(f"decay_steps must be at least 0, got {decay_steps}")
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    start = max(warmup_steps, max_steps - decay_steps)
    if decay_steps == 0 or step < start:
        return peak
    span = max(max_steps - 1 - start, 1)
    progress = min(max((step - start) / span, 0.0), 1.0)
    return peak + (floor - peak) * progress
