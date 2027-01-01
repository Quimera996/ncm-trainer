"""The split attention's CUDA kernel (`repo_attention`, kernel `cuda`: torch's mem-efficient attention ops) against
its `math` kernel on the same GPU: outputs and dq, dk, dv, FP32 and BF16, on M3's attention shape (24 heads x head
dim 64) and 12 x 128, a batch of two rows on M3's levels and window (row 0 pretraining, row 1 pairs: padding, absent
windows), chunks of 1,024 (one window per code chunk) and 4,096 (several). One JSON line per case; exits 1 when a
gradient is not finite or a relative error (max |cuda - math| / max |math|, per tensor) is above 1e-3 in FP32 or
3e-2 in BF16. Under a minute.

    uv run python scripts/m3_gpu_test/split_check.py
    uv run python scripts/m3_gpu_test/split_check.py --device cpu     # dry run: the cpu kernel instead of cuda

On the GPU run it once under memcheck first (no caching allocator, so a read past a tensor is caught), then rerun the
bench and the gradient check of m3-2k-b1-split and m3-8k-b1-split-full:

    PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck .venv/bin/python \\
        scripts/m3_gpu_test/split_check.py --windows 4
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch

from ncm_train.repo_attention import SplitPlan, split_attention
from ncm_train.repo_layout import ABSENT, PAD_DOC, build_layout

LEVELS = [1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128]   # configs/m3/compressor_m3.yaml
WINDOW = 128
SHAPES = ((24, 64), (12, 128))                               # configs/m3/model_m3.yaml: 24 heads, head 64
CHUNKS = (1024, 4096)
LIMITS = {torch.float32: 1e-3, torch.bfloat16: 3e-2}


def check_layout(windows: int, seed: int = 0):
    """Row 0: packed pretraining (random document boundaries, ctx_end = WINDOW * j). Row 1: pairs (documents, padding
    at the end, about a third of the windows absent, ctx_end anywhere inside a document)."""
    rng = np.random.default_rng(seed)
    raw_length = windows * WINDOW
    raw_doc = torch.full((2, raw_length), PAD_DOC, dtype=torch.long)
    ctx_end = torch.full((2, windows), ABSENT, dtype=torch.long)
    starts = rng.random(raw_length) < 1.0 / 300
    starts[0] = False
    raw_doc[0] = torch.as_tensor(np.cumsum(starts))
    ctx_end[0] = torch.arange(windows) * WINDOW
    used = int(raw_length * 0.8)
    cuts = [0, *sorted(rng.choice(np.arange(1, used), size=3, replace=False).tolist()), used]
    for doc, (start, end) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
        raw_doc[1, start:end] = doc
    present = rng.random(windows) < 2 / 3
    present[0] = True
    ctx_end[1, torch.as_tensor(present)] = torch.as_tensor(rng.integers(0, used, int(present.sum())))
    return build_layout(raw_doc, ctx_end, LEVELS, WINDOW)


def run_case(layout, heads: int, dim: int, dtype: torch.dtype, chunk: int, kernel: str, device: torch.device):
    plan = SplitPlan.from_layout(layout, chunk)
    generator = torch.Generator(device=device).manual_seed(heads * dim + chunk)
    shape = (layout.batch, heads, layout.length, dim)
    q, k, v = (torch.randn(shape, generator=generator, device=device, dtype=dtype).requires_grad_(True)
               for _ in range(3))
    weights = torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
    results = {}
    for name in ("math", kernel):
        for tensor in (q, k, v):
            tensor.grad = None
        out = split_attention(q, k, v, plan, name)
        (out.float() * weights).sum().backward()
        results[name] = [out.detach().float()] + [tensor.grad.float() for tensor in (q, k, v)]
    if device.type == "cuda":
        torch.cuda.synchronize()
    errors = {}
    for label, got, want in zip(("out", "dq", "dk", "dv"), results[kernel], results["math"], strict=True):
        errors[label] = ((got - want).abs().max() / want.abs().max().clamp(min=1e-6)).item()
    finite = all(bool(torch.isfinite(tensor).all()) for tensor in results[kernel])
    return errors, finite


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda", help="cuda (default) or cpu (dry run: the cpu kernel)")
    parser.add_argument("--windows", type=int, default=16, help="windows per row (16: a 2k sequence)")
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    kernel = "cuda" if device.type == "cuda" else "cpu"
    layout = check_layout(args.windows).to(device)
    failed = 0
    for heads, dim in SHAPES:
        for dtype, limit in LIMITS.items():
            for chunk in CHUNKS:
                errors, finite = run_case(layout, heads, dim, dtype, chunk, kernel, device)
                ok = finite and max(errors.values()) <= limit
                failed += not ok
                print(json.dumps({"kernel": kernel, "heads": heads, "dim": dim, "dtype": str(dtype).split(".")[-1],
                                  "chunk": chunk, "rel": {key: float(f"{value:.3g}") for key, value in errors.items()},
                                  "limit": limit, "finite": finite, "ok": ok}), flush=True)
    print("split check: " + ("ok" if not failed else f"FAILED ({failed} cases)"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
