# ncm-trainer guide

Full results, options, hardware and what differs from the paper. Start with the [README](../README.md).

## Results

Validation split. Gen. PPL: upstream `evaluate.py`, GPT-2 large, 5 seeds x 256 samples. "Official" is
a released checkpoint, same evaluation: the HEAD release (30,000 updates, EMA) for checks 1-3, the 15k
release for check 4.

| Check | Trained | Metric | Ours | Official | Paper |
| --- | --- | --- | --- | --- | --- |
| 1 | Generator on the **official** compressor, 10,000 x 1,024 | loss at update 10,000 | 2.21 | - | - |
| 1 | | Gen. PPL | 18.85 +- 0.41 | 15.10 +- 0.38 | - |
| 2 | **Our** compressor, 30,000 x 4,096 | reconstruction, all 26,341 windows | 99.9810 % | 99.9952 % | 99.98 % |
| 2 | | codebook use, mean over levels | 94.45 % | 97.20 % | 90.12 % |
| 3 | **Our** generator on **our** compressor, 10,000 x 1,024 | Gen. PPL | 21.95 +- 0.44 | 15.10 +- 0.38 | - |
| 4 | **Our** generator on **our** compressor, paper schedule (50,000 x 2,048) stopped at 15,000, weight EMA | Gen. PPL | **18.40 +- 0.32** | 15.80 +- 0.32 | - |

- Check 1 loss: 4.74 at 500, 3.28 at 1,000, 2.75 at 2,000, 2.37 at 5,000, 2.21 at 10,000.
- Check 4 (EMA weights): 22.24 +- 0.65 at 5,000, 19.67 +- 0.34 at 10,000, 18.40 +- 0.32 at 15,000.
  Raw weights at 15,000: 19.38 +- 0.43.
- Check 4 schedule: paper Table 6, cosine 3e-4 -> 3e-5 over 50,000, 500 warm-up, batch 2,048. Stopped
  at the first checkpoint at or past 15,000 (`train.max_steps=15000` would compress the cosine). One
  RTX 4070, ~19.5 s per update, ~80 GPU-hours.
- Check 4 NaN: update 14,293 gave a non-finite gradient, caught before the step. Resumed from 14,288
  with seed 43 instead of 42.
- Check 4 cool-down: linear lr 2.47e-4 -> 3e-6 over 15,000 -> 17,000, from the 15,000 checkpoint
  (EMA kept). EMA 18.43 +- 0.19, raw 18.87 +- 0.35. Raw gets better (-0.51), EMA doesn't move. One
  NaN at 15,187 on the first try; resumed from 15,183 with seed 44, clean to 17,000. ~19 s per update.
- Takeaway: with weight EMA on, skip the cool-down.
- 10,000 x 1,024 is the paper's short recipe (appendix F.3). Official for checks 1-3 is the HEAD
  release, not a run of that recipe.
- Check 3 is check 1's recipe on our compressor: 18.85 -> 21.95 is the compressor. Reconstruction is
  close to official; the codes are harder to learn.
- Codebook use grows with the windows counted. Official: 89.2 % on 4,096 (paper 90.12 %), 97.20 % on
  26,341.
- We score the official checkpoint 15.10; upstream publishes 15.54. Compare within one evaluation.

Check 4 command, then `ncm-train export` (EMA is the default):

```sh
uv run ncm-train generator --config configs/tinystories/generator.yaml --machine rtx4070-wsl \
  train.level_attention=true train.max_steps=50000 train.ema.enabled=true checkpoint.every_minutes=10 \
  tokenizer.path=<your compressor>/tokenizer.pt data.codes_dir=<codes dir>
```

## Commands

Run from the repo root. Training, `evaluate`, `check`, `encode-codes` and `benchmark` take `--config`;
all but `check` take extra `key=value` overrides. `export` takes no config; for `generate` it is optional.

- `--machine NAME`: batch and compile settings for your GPU, from `configs/machines/`. Optional.
- `ncm-train evaluate --config <run config> [--step N]`: score one checkpoint into `metrics.jsonl`.
- `ncm-train check`: metrics of a checkpoint directory, plus per-level code entropy (biased low on few
  windows: compare on the same windows).
- `train.ema.enabled=true`: generator weight EMA. Exported unless `ncm-train export --weights raw`.
- `tokenizer.path=artifacts/tinystories/tokenizer.pt`: generator on the official compressor (check 1).
- `configs/smoke/*.yaml`: real model and data, 300 updates. Minutes on a laptop (MPS or CPU).
- Several GPUs: `uv run torchrun --standalone --nproc_per_node=2 -m ncm_train.cli tokenizer --config ...`.
- Upstream `evaluate.py` needs `transformers` below 5 (5 clashes with upstream's `kernels/`).

## Sampling

`ncm-train generate` runs upstream's sampler on an export, or on the official checkpoint with upstream's
`configs/generation/tinystories.yaml` as `--config`. Defaults match upstream `generate.py` bit for bit.

```sh
uv run ncm-train generate --checkpoint-dir artifacts/ours --samples 8 --seed 7 \
  --temperature 0.8 --top-k 50 --top-p 0.9 --format jsonl --out samples.jsonl
```

| Option | What it does |
| --- | --- |
| `--samples` `--batch-size` `--seed` `--temperature` `--top-k` `--top-p` | Override `generation.yaml` (written by `export`) or `--config`. |
| `--level-temperature 9:0,10:0` | Temperature per level. Levels are 1-based, 2 to 12. 0 = argmax. Level 1 is the stored unigram. |
| `--format text\|jsonl`, `--out FILE` | Text as upstream prints it, or one record per sample. |
| `--device auto\|cuda\|mps\|cpu` | Where it runs. |
| `--precision auto\|bf16\|fp32` | auto, bf16: BF16 on CUDA, FP32 elsewhere. fp32: no autocast. The record names the precision that ran. |
| `--[no-]kv-cache` `--[no-]resize-matmul` `--[no-]compile` `--[no-]cuda-graphs` | Upstream's speed switches, all on. Compile and CUDA graphs act on CUDA only. |

`--level-temperature` changes the sampling: its Gen. PPL is not comparable to `evaluate.py`, and
upstream `evaluate.py` cannot apply it. Top-k and top-p apply at every level sampled with temperature
above 0. Argmax levels draw no random numbers, so later levels see other draws. Refused with
`generation.soft_decisions: true`. No `generation.yaml` key on purpose: upstream would ignore it.
Unconditional model only (a continuation model: `ncm-train continue`, see Continuation).

## Continuation

`continuation.enabled: true` (`configs/tinystories/generator_continuation.yaml`): the prefix is the
prompt window's 128 tokens (`model.prefix_len: 128`, `raw_token_prefix`), and the first level of the
next window is predicted from it (`model.predict_level0`). Upstream's own conditional setup, so
upstream `generate()` and `generate.py` load the export unchanged.

- **Pairs.** Stories are cut into windows from their first token; window k+1 follows a full window k
  of the same story and holds at least `continuation.min_successor_tokens` of its tokens (the rest
  pad). The recipe takes 32: 2,292,261 training pairs. Stories come from `data.*_offsets` (story
  starts) or from their end tokens. Pairs never cross a story end.
- **Short prompts.** `continuation.short_prompt_fraction` (default 0: full prompts only, as before)
  is the share of training pairs whose prompt is a file's first L tokens, `continuation.min_prompt_tokens`
  (16) <= L <= 127, padded at the end with `model.prefix_pad_token_id` and masked, as `continue` pads
  a short prompt. The window after them is the successor (same `min_successor_tokens`, never past the
  file's end). With probability `continuation.short_prompt_line_end` (0.9) L is a line end: the
  prompt ends clean and the successor starts with a line-break token (`"\n  "`), which is what
  `--prompts-jsonl` gives the model once it holds back a prompt's final line break. The cut of each
  file is fixed (one short pair per file, the same in every run), so a codes cache holds the short
  successors too (`encode-codes` with the same config) and the validation short pairs are the same
  for every run. Line ends come from the tokenizer's BPE vocabulary, read beside `tokenizer.path`.
  Evaluation adds `valid_short_cross_entropy` (and `_by_level`, `_after_first`, mismatched, `_ema`)
  and `valid_short_cross_entropy_by_prompt_length` (1-15, 16-31, 32-63, 64-95, 96-127 tokens) on
  the first `eval.max_windows` short pairs. No mid-file short prompts: a real short prompt is a whole
  text, so its first token is a file start; prompts that start mid-file are the full pairs.
- **`train.init_from`**: a run, checkpoint or export to start from (fresh starts only). Same
  architecture except `prefix_len`, `predict_level0`, `context_length`; only the first level's head
  is new. `train.init_from_weights`: null takes a run's EMA when it has one, else its raw weights; an
  export gives what it holds. `ema` / `raw` force one and refuse a source without it. The checkpoint
  records which (`extra.init_from.weights`) and, for an EMA, its decay, warm-up and update count
  (`extra.init_from.weights_ema`, also printed): an early average is mostly the source's random init.
- **EMA.** The recipe runs with `train.ema` on (0.999), like the 15k run. The run's own average
  starts from the weights it starts from, not from the source's average. Evaluation reports
  `valid_cross_entropy_ema`, `_ema_by_level`, `valid_cross_entropy_after_first_ema` and
  `valid_mismatched_cross_entropy_ema`; the export holds the average unless `--weights raw`, plus
  `prompts.pickle` / `references.pickle` (16 validation pairs) for upstream `generate.py`. Those are real
  windows of your data: `--no-data-samples` leaves them out, for an export you publish.
- **Metrics.** `valid_cross_entropy` covers all levels; `valid_cross_entropy_after_first` levels
  2..K (not comparable with an unconditional run: other windows); `valid_mismatched_cross_entropy`
  gives each window the prompt of another story (equal = the prompt is not used).
  `ncm-train continue-eval --baseline <unconditional export>` scores both models on the same windows
  and records each file's `weights` and `weights_ema`. It also scores the config's short pairs
  (`short_*`, by prompt length) whatever `short_prompt_fraction` says, so a model trained on full
  prompts only gets measured on short ones too.
- **Pairs from files.** `data.pairs_dir`: prompt -> target pairs from npz files instead of the `.bin`
  windows, drawn by weight. Prompts padded at the end and masked, targets end with the end token then pad.
  Format and recipe: [ruby.md](ruby.md#m21-fine-tune-on-chosen-pairs).
- **Batch 16.** 768 positions per sequence: batch 32 does not fit 12 GB. The machine files set 32,
  so pass `train.batch_size=16`. Estimate (not measured): about 78 pairs/s on the 4070, 36 h for
  the recipe; about 8 h on an H100.

`ncm-train continue`:

| Option | What it does |
| --- | --- |
| `--prompt TEXT`, `--prompt-file FILE` | One prompt. Its last 128 tokens are the prompt; the file's final line break is dropped. |
| `--prompts-jsonl FILE --out FILE` | One JSON object per line with `name` and `prompt` (MultiPL-E's problems). Writes JSONL `{"name", "completions", "prompt_tokens", "padded", "whitespace_mismatch"}`: the continuation text only, to append to the prompt as given. The prompt's trailing whitespace (the line break after a signature) is held back from the model, whose BPE joins a line break with the indentation after it, and taken off the front of each completion; `whitespace_mismatch` counts samples that did not start with it (kept as written). Settings and prompts are checked before anything is written; the file is written as `FILE.<pid>-<random>.partial`, a name of the run's own, and renamed when done. The summary (padded count, batch size, device, precision, export directory and its weights, `ema` or `raw`) is printed and written to `FILE.meta.json`. |
| `--samples N` `--batch-size B` | Samples per prompt, drawn B at a time. The samples depend on B: another batch size gives other samples. |
| `--windows W` | Windows per sample, each prompted by the one before; stops at the end token. |
| `--seed` `--temperature` `--top-k` `--top-p` | Sampling. Each prompt is seeded from (seed, name): same seed, batch size and device, same completions, whatever else the file holds. |

`--out` of a single prompt and the batch summary record `checkpoint_dir`, `weights` (`ema`, `raw`, or
`not recorded` for an export that does not say) and `weights_ema`.

A prompt shorter than 128 tokens is padded at the end (upstream masks those positions). A model trained
with full prompts only never saw that, so expect worse results there; the summary counts them. A model
trained with short prompts records it in `generator.pt` (`inference.short_prompts`) and `continue` drops
the warning from `min_prompt_tokens` up.
`ncm-train generate` and `ncm-train check` refuse a continuation export (`predict_level0` and a prompt of
exactly one tokenizer window) and name the command to use; other conditional exports (XSum, Sudoku, and
WMT14, whose 96-token source is longer than its 64-token window) get the refusals they always got, and
`continue` refuses them.

## Hardware

Training windows per second. BF16, torch 2.15 (T4: FP16).

| GPU | Compressor | Generator | `--machine` |
| --- | --- | --- | --- |
| RTX 4070 12 GB, WSL2 | ~1,800 at batch 256 (lean quantizer, compile). Check 2: ~19 h. | ~107 at batch 32 (compile, level attention). Check 3: 27.3 h. | `rtx4070-wsl` |
| RTX 4070 12 GB, native Windows | ~930 (no compile: no Triton) | ~52 at batch 16 | `rtx4070-12gb` |
| H100 80 GB (Modal) | 3,677 at batch 512 | ~440 at batch 64 (compile). Check 1: ~6.5 h. | `h100` |
| T4 16 GB (Kaggle, Modal) | 243 at batch 64 | 19 at batch 16 | `t4` |

- `a100-80gb` and `l40s` are guesses, not measured.
- A machine file sets only physical batch, compile and precision. The config's global batch and
  schedule stay; accumulation fills the gap.
- WSL2: install `python3.12-dev` first (Triton needs `Python.h`).
- `cloud/modal_app.py` runs the same on a rented [Modal](https://modal.com) GPU. Needs a Modal account
  and `uv sync --group cloud`. Prints a cost estimate; starts only with `--max-hours` and `--yes`.

## Resume, deadlines and checkpoints

- Checkpoints every `checkpoint.every_steps` updates and every `checkpoint.every_minutes` (30). Atomic.
  `checkpoint.keep` sets how many stay.
- `--resume` continues from the newest. Without it, a run refuses a `run_dir` with checkpoints.
- Data order and randomness come from `(seed, update)`. Same `train.batch_size`, same run. On CPU the
  weights are identical (tested).
- `train.deadline_unix=<unix seconds>` or `train.time_limit_minutes=N`: clean stop with a checkpoint.
- A non-finite loss or gradient stops the run before the step. Bad weights are never saved.

## Speed options

All off in the configs. "Yes" = same math, sums maybe in another order.

| Option | Stage | What it does | Same result? |
| --- | --- | --- | --- |
| `train.compile=true` | both | `torch.compile`, Linux and WSL2. | Yes. CUDA-graph modes refused with accumulation. |
| `train.lean_quantizer=true` | compressor | Codebook EMA without one-hot matrices. +28 % with compile. | Same codes. Not bitwise on CUDA. |
| `train.fast_code_search=true` | compressor | FP16 shortlist for the nearest code, FP32 fallback. | Yes, except exact ties. Off in our runs. |
| `train.cudnn_benchmark=true` | compressor | cuDNN picks the fastest convolution. | Yes, not bitwise. Off in our runs. |
| `train.prefetch_batches` (on) | both | Prepares the next batch while this one runs. | Bit for bit. |
| `data.codes_dir=DIR` | generator | Codes from `ncm-train encode-codes`, no compressor per update. | Bit for bit on CPU. |
| `train.level_attention=true` | generator | Attention level by level, skips the 87 % masked scores. +28 % on an RTX 4070 (83.3 -> 106.6 windows/s). | Yes. |
| `train.loss_chunk_windows=N` | generator | Heads and loss N windows at a time. Less memory. | Yes. |
| `train.flex_attention=true` | generator | Upstream's FlexAttention, CUDA only. | No: no dropout, needs `model.dropout=0`. |

`ncm-train benchmark --variant "NAME: key=value" ... --check-grads` times variants side by side and
compares compiled gradients with eager.

## What differs from the paper

Where the paper is silent we guessed. Each guess is a config value marked `GUESS`.

| Setting | Ours | Evidence |
| --- | --- | --- |
| Compressor LR after warm-up | constant at the peak | Never-used embedding rows of the released compressor shrink as under a constant rate. |
| Generator LR after warm-up | cosine to the floor | none |
| Corruption per level | 0.8 (coarse) -> 0.2 (fine), linear | Paper: "mean 0.50, linearly decreasing". |
| Loss weight alpha | 0 | Paper: 0 to 1 equal. |
| Commitment, dead-code restart, k-means init | 0.25, off, off | upstream defaults |
| 128-token windows | one per story, from its start. Compressor pads short stories (pad not a target); generator skips them. | released models |
| Weight init | as upstream's constructors leave it (torch defaults plus what they set) | Upstream's 0.02 init is never called. Released compressor agrees. |
| Weight decay | matrices and embeddings, not biases or norms | Released compressor decays its embeddings. |
| Generator weight EMA | off; on: decay 0.999 | none: upstream says "15k EMA", no decay |

Also ours: compressor batch 4,096 = 16 x 256, codebook EMA per micro-batch with decay scaled per update
(`train.ema_accumulation: power`), not identical to one batch. Windows sampled with replacement, no
epochs. Quantizer math in FP32. Where paper and upstream code differ, the code wins.

## Untested

Multi-GPU on CUDA/NCCL, Kaggle sessions and parts of Modal ran only on CPU (gloo) or with fakes in
the tests. Expect rough edges there.

## Tests

```sh
uv run pytest -q        # CPU, tiny models; CUDA-only tests skipped
uv run ruff check .
```

Tests marked `official` need the official checkpoint (`artifacts/tinystories` or
`NCM_OFFICIAL_CHECKPOINT=/path`). Skipped without it.

## Acknowledgements

GPT-2 large by OpenAI ([openai-community/gpt2-large](https://huggingface.co/openai-community/gpt2-large))
scores Gen. PPL in upstream's evaluation. Downloaded at evaluation time, not included. TinyStories:
Ronen Eldan and Yuanzhi Li, arXiv:2305.07759, 2023. No dataset files included.
