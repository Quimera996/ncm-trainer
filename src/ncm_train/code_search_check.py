"""`train.fast_code_search` against the FP32 path on real windows through a real tokenizer.

`compare_code_search` encodes windows with a tokenizer and walks its quantizer's levels the way the
quantizer does (the level input, the nearest codes, the quantized residual subtracted; every level takes
the FP32 path's codes onwards, so both paths see the same inputs at every level). At every level it finds
the codes with both paths and counts, per level:

- rows: rows searched; differ: rows whose code differs between the paths;
- ties: of those, rows where the two codes' distances (in float64, from the FP32 inputs) are within the
  sum of the FP32 path's error bounds of the two (`fp32_path_error`) of each other: a tie to FP32
  rounding, which either path may break either way. Every differing row should be a tie; `differ - ties`
  is the number that is not;
- uncertain: rows the low-precision bound could not settle (they take the FP32 path's own distances);
  full_levels: level searches with more uncertain rows than `fast_search_spare_rows`, out of the FP16
  range, or with a codebook too small to shortlist, which take the FP32 path for every row (the counts
  and the codes come from one search, `fast_search_decision`);
- with `repeats`: the time of each path per level (device synchronised around `repeats` runs) and its peak
  memory above what was allocated before (CUDA only).

`scripts/check_fast_code_search.py` runs it on the TinyStories validation windows (see docs/dev-notes.md).
"""

from __future__ import annotations

import time

import torch

from ncm_train.lean_quant import (
    FastSearch,
    fast_nearest_codes,
    fast_search_decision,
    fp32_path_error,
    nearest_codes,
)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _timed(function, device: torch.device, repeats: int) -> tuple[float, float | None]:
    """Seconds per call over `repeats` calls, and the peak memory in bytes above the memory before (CUDA)."""
    _synchronize(device)
    before = None
    if device.type == "cuda":
        before = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for _ in range(repeats):
        function()
    _synchronize(device)
    seconds = (time.perf_counter() - started) / repeats
    peak = torch.cuda.max_memory_allocated(device) - before if before is not None else None
    return seconds, peak


@torch.no_grad()
def compare_code_search(vqvae: torch.nn.Module, batches, options: FastSearch | None = None,
                        repeats: int = 0) -> dict:
    """Compare the two code searches over `batches` (token windows, int64 tensors on the model's device).
    Returns {"levels": [per level counts and times], "total": the counts summed, the times summed over levels
    and averaged over batches}."""
    options = options or FastSearch()
    vq = vqvae.vq
    device = next(vqvae.parameters()).device
    last = len(vq.levels) - 1
    levels = [{"level": level, "length": int(length), "rows": 0, "differ": 0, "ties": 0, "uncertain": 0,
               "full_levels": 0, "searches": 0, "fp32_ms": 0.0, "fast_ms": 0.0, "fp32_peak_mb": None,
               "fast_peak_mb": None} for level, length in enumerate(vq.levels)]
    batches_seen = 0
    for tokens in batches:
        batches_seen += 1
        z = vqvae.encode_z(tokens).float()
        rest = z.clone()
        for level, length in enumerate(vq.levels):
            level_input = rest if level == last else vq._down_for_quant(rest, level, length)
            flat = level_input.reshape(-1, z.shape[-1]).contiguous()
            codebook = vq.embeddings[level].weight.float()
            exact = nearest_codes(flat, codebook)
            fast, count, full = fast_search_decision(flat, codebook, options)
            row = levels[level]
            row["rows"] += flat.shape[0]
            row["searches"] += 1
            row["uncertain"] += count
            row["full_levels"] += int(full)
            differ = torch.nonzero(exact != fast).squeeze(1)
            if differ.numel():
                # the tie arithmetic in float64 on the CPU (MPS has no float64)
                x, cpu_codebook = flat[differ].cpu(), codebook.cpu()
                fast_codes, exact_codes = fast[differ].cpu(), exact[differ].cpu()
                gap = ((x.double() - cpu_codebook[fast_codes].double()).square().sum(1)
                       - (x.double() - cpu_codebook[exact_codes].double()).square().sum(1)).abs()
                squared_codes = torch.sum(cpu_codebook**2, dim=1)
                squared_rows = torch.sum(x**2, dim=1)
                allowed = (fp32_path_error(squared_rows, squared_codes[fast_codes], flat.shape[1], options)
                           + fp32_path_error(squared_rows, squared_codes[exact_codes], flat.shape[1], options))
                allowed = allowed.double()
                row["differ"] += int(differ.numel())
                row["ties"] += int((gap <= allowed).sum())
            if repeats:
                seconds, peak = _timed(lambda: nearest_codes(flat, codebook), device, repeats)  # noqa: B023
                row["fp32_ms"] += 1000 * seconds
                if peak is not None:
                    row["fp32_peak_mb"] = max(row["fp32_peak_mb"] or 0.0, peak / 1e6)
                seconds, peak = _timed(lambda: fast_nearest_codes(flat, codebook, options), device, repeats)  # noqa: B023
                row["fast_ms"] += 1000 * seconds
                if peak is not None:
                    row["fast_peak_mb"] = max(row["fast_peak_mb"] or 0.0, peak / 1e6)
            quantized = vq.embeddings[level](exact).view(z.shape[0], length, -1)
            if level != last:
                quantized = vq._up_to_full(quantized, level, z.shape[1])
            rest = rest - vq._apply_quant_resi(quantized, level)
    for row in levels:
        row["fp32_ms"] /= max(batches_seen, 1)
        row["fast_ms"] /= max(batches_seen, 1)
    total = {key: sum(row[key] for row in levels) for key in ("rows", "differ", "ties", "uncertain", "full_levels",
                                                                "searches", "fp32_ms", "fast_ms")}
    peaks = {key: max((row[key] for row in levels if row[key] is not None), default=None)
             for key in ("fp32_peak_mb", "fast_peak_mb")}
    return {"levels": levels, "total": {**total, **peaks}, "batches": batches_seen,
            "dtype": str(options.dtype).replace("torch.", ""), "candidates": options.candidates,
            "repeats": repeats}


def format_comparison(result: dict) -> str:
    def number(value, digits=2):
        return "-" if value is None else f"{value:,.{digits}f}"

    lines = [f"fast code search ({result['dtype']}, {result['candidates']} candidates) vs FP32 path, "
             f"{result['batches']} batch(es)",
             f"{'level':>5}  {'length':>6}  {'rows':>10}  {'differ':>7}  {'ties':>5}  {'not ties':>8}  "
             f"{'uncertain %':>11}  {'full lvls':>9}  {'fp32 ms':>8}  {'fast ms':>8}  {'fp32 MB':>8}  {'fast MB':>8}"]
    for row in [*result["levels"], {**result["total"], "level": "all", "length": ""}]:
        uncertain = 100.0 * row["uncertain"] / max(row["rows"], 1)
        lines.append(f"{row['level']:>5}  {row['length']:>6}  {row['rows']:>10,}  {row['differ']:>7,}  "
                     f"{row['ties']:>5,}  "
                     f"{row['differ'] - row['ties']:>8,}  {uncertain:>11.4f}  {row['full_levels']:>9,}  "
                     f"{number(row['fp32_ms']):>8}  {number(row['fast_ms']):>8}  "
                     f"{number(row.get('fp32_peak_mb'), 0):>8}  {number(row.get('fast_peak_mb'), 0):>8}")
    total = result["total"]
    verdict = "OK" if total["differ"] == total["ties"] else "NOT OK"
    lines.append(f"{verdict}: {total['differ']:,} of {total['rows']:,} codes differ, {total['ties']:,} of them FP32 "
                 f"rounding ties. ms: per level and batch (sum over levels: one forward's searches); MB: peak "
                 f"memory of one search above what was allocated before (CUDA).")
    return "\n".join(lines)
