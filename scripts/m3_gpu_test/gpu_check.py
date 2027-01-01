"""The host before the bench: versions, the GPU, a BF16 matmul rate, and a compiled FlexAttention forward + backward
against SDPA (the kernel the ncm-repo trainer needs on sm_120). Writes one JSON file; exits 1 when CUDA is there but
FlexAttention fails (the bench then needs `train.attention=split`), 0 otherwise. Without CUDA (the dry run) the GPU
parts are recorded as skipped.

    uv run python scripts/m3_gpu_test/gpu_check.py --out results/env.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time

import torch


def _nvidia_smi() -> str | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def matmul_tflops(device: torch.device, size: int = 8192, reps: int = 20) -> float:
    a = torch.randn(size, size, device=device, dtype=torch.bfloat16)
    b = torch.randn(size, size, device=device, dtype=torch.bfloat16)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(reps):
        a @ b
    torch.cuda.synchronize(device)
    return 2 * size**3 * reps / (time.perf_counter() - start) / 1e12


def flex_check(device: torch.device, length: int = 4096, heads: int = 8, dim: int = 64) -> dict:
    """Compiled FlexAttention (causal block mask), forward and backward, against SDPA's causal attention."""
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    torch.manual_seed(0)
    q, k, v = (torch.randn(1, heads, length, dim, device=device, dtype=torch.bfloat16, requires_grad=True)
               for _ in range(3))
    mask = create_block_mask(lambda b, h, qi, ki: qi >= ki, 1, 1, length, length, device=device)
    compiled = torch.compile(flex_attention, dynamic=False)
    start = time.perf_counter()
    out = compiled(q, k, v, block_mask=mask)
    out.float().sum().backward()
    torch.cuda.synchronize(device)
    compile_s = time.perf_counter() - start
    flex_grads = [t.grad.float().clone() for t in (q, k, v)]
    for t in (q, k, v):
        t.grad = None
    reference = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    reference.float().sum().backward()
    forward_err = float((out.float() - reference.float()).abs().max())
    grad_err = max(float((g - t.grad.float()).abs().max() / t.grad.float().abs().max().clamp(min=1e-6))
                   for g, t in zip(flex_grads, (q, k, v), strict=True))
    start = time.perf_counter()
    for _ in range(10):
        compiled(q, k, v, block_mask=mask).float().sum().backward()
    torch.cuda.synchronize(device)
    return {"ok": forward_err < 5e-2 and grad_err < 5e-2, "compile_s": compile_s, "forward_max_abs_err": forward_err,
            "grad_max_rel_err": grad_err, "fwd_bwd_ms": 100 * (time.perf_counter() - start)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    record: dict = {"python": platform.python_version(), "torch": torch.__version__,
                    "torch_cuda": torch.version.cuda, "platform": platform.platform(),
                    "cpus": os.cpu_count(), "nvidia_smi": _nvidia_smi(),
                    "disk_free_gb": shutil.disk_usage(".").free / 1e9}
    try:
        record["ram_gb"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        pass
    status = 0
    if not torch.cuda.is_available():
        record["cuda"] = "skipped: no CUDA device"
    else:
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(device)
        record.update(gpu=props.name, capability=f"sm_{props.major}{props.minor}", vram_gb=props.total_memory / 1e9,
                      arch_list=torch.cuda.get_arch_list())
        try:
            record["bf16_matmul_tflops"] = matmul_tflops(device)
        except RuntimeError as error:
            record["bf16_matmul_tflops"] = f"failed: {error}"[:500]
        try:
            record["flex"] = flex_check(device)
        except Exception as error:  # noqa: BLE001 - any failure is the finding
            record["flex"] = {"ok": False, "error": f"{type(error).__name__}: {error}"[:2000]}
        if not record["flex"].get("ok"):
            status = 1
    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    print(json.dumps(record, indent=2), flush=True)
    sys.exit(status)


if __name__ == "__main__":
    main()
