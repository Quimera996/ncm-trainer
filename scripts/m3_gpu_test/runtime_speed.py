"""Inference speed of the ncm-repo runtime (`ncm_train.repo_runtime.RepoGenerator`): windows/s with the KV cache, for
prompts of given lengths at given batch sizes (design section 7, "First GPU test", item 3).

The model is built from a model file on a compressor export with fresh weights (speed does not depend on them), in
FP32 weights with BF16 autocast on CUDA, as `RepoRuntime` runs an export. Per (prompt length, batch): random prompt
rows (distinct, so the batch is not folded into one row), one prefill, then `--windows` windows, each: 12 level passes,
the decoder, and the append of its 128 tokens (no stop at EOS: every row writes every window). A prompt at the full
capacity (8,064 tokens at 8k) slides: every append drops `slide_tokens` (1,024) and rebuilds the cache, so over 16
windows the rebuild cost is in the mean, as in long generation. A 2k prompt writing 16 windows never slides.

One JSON line per case: prefill_s, window_ms (mean per window step, all rows), windows_per_s (rows x windows / s),
tokens_per_s, slides, peak memory; a case that runs out of memory gets its error and the next runs.

    uv run python scripts/m3_gpu_test/runtime_speed.py --model-file configs/m3/model_m3.yaml \\
        --tokenizer exports/compressor-untrained/tokenizer.pt --out results/runtime.jsonl
"""

from __future__ import annotations

import argparse
import contextlib
import json
import resource
import sys
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

from ncm_train.generator_trainer import load_frozen_tokenizer
from ncm_train.repo_model import build_repo_model, init_repo_model
from ncm_train.repo_runtime import DEFAULT_MAX_CONTEXT, RepoGenerator
from ncm_train.runtime import pick_device

SAMPLING = {"temperature": 1.0, "top_k": 0, "top_p": 1.0}


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak(device: torch.device) -> dict:
    if device.type == "cuda":
        return {"peak_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9}
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"peak_rss_gb": rss / (1e9 if sys.platform == "darwin" else 1e6)}


def measure(generator: RepoGenerator, prompt: int, batch: int, windows: int, vocab: int, seed: int) -> dict:
    """One case (module docstring)."""
    device = generator.device
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    tokens = torch.randint(2, vocab, (batch, prompt), device=device)
    _sync(device)
    start = time.perf_counter()
    state = generator.prefill(tokens)
    _sync(device)
    prefill_s = time.perf_counter() - start
    slides, times = 0, []
    for number in range(windows):
        _sync(device)
        start = time.perf_counter()
        written = generator.tokens_of(generator.write_window(state, SAMPLING).latent)
        if number + 1 < windows:
            dropped = state.dropped
            state = generator.append(state, written)
            slides += int(state.dropped > dropped)
        _sync(device)
        times.append(time.perf_counter() - start)
    state.release()
    total = sum(times)
    return {"prompt_tokens": prompt, "batch": batch, "windows": windows, "prefill_s": prefill_s,
            "window_ms": 1000 * total / windows, "first_window_ms": 1000 * times[0],
            "windows_per_s": batch * windows / total, "tokens_per_s": batch * windows * generator.window / total,
            "slides": slides, "final_stream": int(state.tokens.shape[1]), **_peak(device)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-file", required=True, help="a model file (configs/m3/model_m3.yaml)")
    parser.add_argument("--tokenizer", required=True, help="the compressor's tokenizer.pt (an untrained one will do)")
    parser.add_argument("--prompts", default="2048,8064", help="prompt lengths, comma-separated (8,064 = full)")
    parser.add_argument("--batches", default="1,16", help="batch sizes, comma-separated")
    parser.add_argument("--windows", type=int, default=16, help="windows written per case")
    parser.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT)
    parser.add_argument("--slide-tokens", type=int, help="default: the runtime's (1,024)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp32"], help="bf16 on CUDA only")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="append one JSON line per case")
    args = parser.parse_args(argv)
    device = pick_device(args.device)
    vqvae, tokenizer_config, _ = load_frozen_tokenizer(args.tokenizer, device)
    model_block = OmegaConf.load(args.model_file).model
    torch.manual_seed(args.seed)
    model = build_repo_model(vqvae, model_block)
    init_repo_model(model, "normal")
    model.to(device).eval()
    autocast = None
    precision = "bf16" if args.precision == "bf16" and device.type == "cuda" else "fp32"
    if precision == "bf16":
        autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731
    generator = RepoGenerator(model, args.max_context, args.slide_tokens, autocast=autocast)
    vocab = int(tokenizer_config["vqvae"]["in_vocab_size"])
    name = Path(args.model_file).stem
    for prompt in [int(x) for x in args.prompts.split(",")]:
        for batch in [int(x) for x in args.batches.split(",")]:
            base = {"model": name, "layers": int(model_block.n_layer), "width": int(model_block.n_embd),
                    "device": str(device), "precision": precision, "max_context": generator.max_context,
                    "slide_tokens": generator.slide_tokens, "prompt_tokens": prompt, "batch": batch}
            try:
                if prompt > generator.capacity:
                    raise ValueError(f"prompt {prompt} > capacity {generator.capacity}")
                record = {**base, **measure(generator, prompt, batch, args.windows, vocab, args.seed)}
            except (torch.OutOfMemoryError, RuntimeError, ValueError) as error:
                kind = "out of memory" if "out of memory" in str(error).lower() else type(error).__name__
                record = {**base, "error": f"{kind}: {error}"[:500]}
            with contextlib.suppress(Exception):
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            if "error" in record:
                line = f"[runtime] {name} prompt {prompt} batch {batch}: {record['error'][:120]}"
            else:
                memory = record.get("peak_allocated_gb", record.get("peak_rss_gb"))
                line = (f"[runtime] {name} prompt {prompt} batch {batch}: {record['windows_per_s']:.2f} windows/s "
                        f"({record['window_ms']:.0f} ms per window step, prefill {record['prefill_s']:.2f} s, "
                        f"{record['slides']} slides), mem {memory:.2f} GB")
            print(line, flush=True)
            if args.out:
                with open(args.out, "a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
