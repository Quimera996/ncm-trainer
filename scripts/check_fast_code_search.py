"""Check `train.fast_code_search` on real windows: the codes it picks against the FP32 path's, and the time of each.

    uv run python scripts/check_fast_code_search.py \
        --tokenizer data/tinystories/official_tokenizer.pt --valid data/tinystories/valid_bpe_8192.bin \
        --windows 2048 --batch-size 256 --repeats 5 --out fast_code_search.json

Windows: one per story of the validation stream, from its first token, short stories padded (the tokenizer
recipe's `story_start` + `pad`), the first `--windows` of them, in batches of `--batch-size` (256 is the
training batch on the RTX 4070). The table: per level the rows searched, the codes that differ, how many
of those are FP32 rounding ties, the share of rows the bound could not settle, the level searches that
fell back to FP32 entirely, and with `--repeats` the milliseconds and peak MB of each path (see
src/ncm_train/code_search_check.py). Exits with status 1 when a differing code is not a rounding tie.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from ncm_train.code_search_check import compare_code_search, format_comparison
from ncm_train.data import TokenWindows, WindowSpec, open_tokens, story_offsets_from_eos
from ncm_train.generator_trainer import load_frozen_tokenizer
from ncm_train.lean_quant import FastSearch, fp32_matmul_may_use_tf32
from ncm_train.runtime import pick_device
from ncm_train.upstream import use_upstream


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", default="data/tinystories/official_tokenizer.pt")
    parser.add_argument("--valid", default="data/tinystories/valid_bpe_8192.bin")
    parser.add_argument("--eos-token-id", type=int, default=0)
    parser.add_argument("--pad-token-id", type=int, default=1)
    parser.add_argument("--windows", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=5, help="timed runs of each search per level (0: no timing)")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--upstream", default=None, help="the upstream checkout (default: as the trainer finds it)")
    parser.add_argument("--out", default=None, help="also write the result as JSON")
    args = parser.parse_args(argv)

    use_upstream(args.upstream)
    device = pick_device(args.device)
    options = FastSearch(dtype=getattr(torch, args.dtype), tf32_matmul=fp32_matmul_may_use_tf32())
    vqvae, _, _ = load_frozen_tokenizer(args.tokenizer, device)
    tokens = open_tokens(args.valid, "uint16")
    spec = WindowSpec(length=int(vqvae.context_length), mode="story_start", short_stories="pad",
                      pad_token_id=args.pad_token_id)
    windows = TokenWindows(tokens, spec, story_offsets_from_eos(tokens, args.eos_token_id))
    indices = windows.evaluation_indices(args.windows)
    batches = (torch.from_numpy(windows.get(indices[start : start + args.batch_size])).to(device)
               for start in range(0, len(indices), args.batch_size))
    result = compare_code_search(vqvae, batches, options, repeats=args.repeats)
    result.update({"device": str(device), "tokenizer": args.tokenizer, "windows": len(indices),
                   "batch_size": args.batch_size, "torch": torch.__version__})
    print(format_comparison(result), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0 if result["total"]["differ"] == result["total"]["ties"] else 1


if __name__ == "__main__":
    sys.exit(main())
