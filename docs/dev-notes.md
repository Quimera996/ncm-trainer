# Development notes

These are the working notes kept while the code was written (2026-12-12 to 2026-12-14). They go into
more detail than the [README](../README.md): every option, every measurement and every check. They are a
log, so some statements were true on the day they were written and are out of date now (for example the
"Not done, not tested" list: the check runs in the README have run since). The README has the
current results.

Training code for Next-Concept Modeling (NCM, [arXiv 2610.14162](https://arxiv.org/abs/2610.14162)).

Stanford released the model code, the inference and evaluation code and checkpoints
([HazyResearch/ncm](https://github.com/HazyResearch/ncm), MIT), but no training code. This repo holds the
two training loops, written around their model code, which is used as a library from a pinned checkout
and never edited:

1. **Tokenizer**: the multiscale residual VQ-VAE (paper section 3.3).
2. **Generator**: the next-concept transformer, trained on the codes of the frozen tokenizer (section 3.4).

It is checked on TinyStories against the released model. Everything specific to a dataset lives in the
YAML configs, so the same code can train on other token streams.

## Setup

```sh
uv sync                    # Python 3.12 environment in .venv
bash scripts/setup.sh      # clones upstream at the pinned commit into vendor/ncm (git-ignored)
```

To use an upstream checkout that already exists, skip `setup.sh` and set `NCM_UPSTREAM=/path/to/ncm`
or `upstream.path` in a config (a relative path is taken from the working directory; setting both to
different places is an error). Without either, `vendor/ncm` is looked for beside the package and then
in the working directory. A warning is printed when the checkout is not at the pinned commit. Every
checkpoint records the checkout and commit it was trained with; resume and export warn when the commit
in use is another one.

Data: the tokenized TinyStories files go in `data/tinystories/` (`train_bpe_8192.bin`,
`valid_bpe_8192.bin`, `train_bpe_8192_offsets.npy` and the two BPE pickles). The `.bin` files are flat
`uint16` token ids, stories back to back, each ending with token 0 (`<|endoftext|>`). `data/`, `vendor/`,
`artifacts/` and `runs/` are git-ignored.

Windows: PyPI's torch wheel for native Windows is CPU-only, so install the CUDA build from the PyTorch
index there; under WSL2 the default wheel has CUDA. On native Windows also:

- set `PYTHONUTF8=1`: upstream `generate.py` prints box-drawing characters, which fail in the default
  code page;
- set `NCM_UPSTREAM` to the upstream checkout (for example `C:\path\to\ncm-trainer\vendor\ncm`) when it
  is not `vendor/ncm` beside the package;
- leave `train.compile` off (`--machine rtx4070-12gb` does): `torch.compile` needs Triton, which native
  Windows does not have.

WSL2 (Ubuntu) on the same PC runs `torch.compile` (`--machine rtx4070-wsl`). Measured there on
2026-12-13 (torch 2.15.0+cu132, BF16, every variant passing `ncm-train benchmark --check-grads`): the
generator at batch 32 with `train.compile=true` (`compile_mode: default`, `compile_cache_limit: 64`) does
83.8 windows/s at 10.1 GB peak (batch 16: 75.0 at 5.9 GB; eager batch 16: 52.5); the tokenizer at batch
256 with compile does 1,469 windows/s at 5.6 GB with `train.lean_quantizer=true` (batch 128: 1,435;
batch 64: 1,414; batch 64 with upstream's quantizer and compile: 1,108; eager batch 64: 925). A machine
file may not set `train.lean_quantizer`, so pass `train.lean_quantizer=true` on the command line for the
tokenizer numbers. The CUDA-graph modes (`train.compile_mode` `reduce-overhead`, `max-autotune`) fail
the gradient check with gradient accumulation ("accessing tensor output of CUDAGraphs that has been
overwritten by a subsequent run") and stay refused; `max-autotune-no-cudagraphs` gave no gain. Also:

- install the Python headers before the first compiled run: `sudo apt install python3.12-dev`. Triton
  builds a small C module against them when it starts, and fails without `Python.h`;
- cap the memory WSL2 may take in `%UserProfile%\.wslconfig` on the Windows side, so a run (the
  compiler, the memory-mapped token files in the page cache) leaves Windows enough RAM; `wsl --shutdown`
  makes WSL2 read the file again. For example (pick the number for the machine):

  ```ini
  [wsl2]
  memory=12GB
  ```

## Commands

Run from the repo root. Extra `key=value` arguments override config values.

```sh
# 1. tokenizer, then export it
uv run ncm-train tokenizer --config configs/tinystories/tokenizer.yaml
uv run ncm-train export --out artifacts/tinystories-ours --tokenizer-run runs/tinystories/tokenizer

# 2. generator on the exported tokenizer (tokenizer.path in the config), then export it
uv run ncm-train generator --config configs/tinystories/generator.yaml
uv run ncm-train export --out artifacts/tinystories-ours --generator-run runs/tinystories/generator

# evaluate one saved checkpoint of a run (newest unless --step); appends its eval record to metrics.jsonl
# (--eval-log evals.jsonl: to that file instead)
uv run ncm-train evaluate --config configs/tinystories/generator.yaml --step 20000

# a generator with a weight EMA, in a run directory of its own (the EMA is off in the configs; a --resume of
# this run takes the same two overrides). Its export holds the EMA unless --weights raw: one directory each
uv run ncm-train generator --config configs/tinystories/generator.yaml train.ema.enabled=true \
  run_dir=runs/tinystories/generator_ema
uv run ncm-train export --out artifacts/tinystories-ours-ema --generator-run runs/tinystories/generator_ema
uv run ncm-train export --out artifacts/tinystories-ours-raw --generator-run runs/tinystories/generator_ema \
  --weights raw

# 3. check a checkpoint directory: the official one or ours
uv run ncm-train check --checkpoint-dir artifacts/tinystories-ours --config configs/tinystories/tokenizer.yaml

# speed options (see "Speed options"): encode the generator's windows once, then train with data.codes_dir
uv run ncm-train encode-codes --config configs/tinystories/generator.yaml --out data/codes/tinystories-ours
uv run ncm-train generator --config configs/tinystories/generator.yaml data.codes_dir=data/codes/tinystories-ours
# short timed runs of speed variants: windows/s, peak memory, time per part of an update
uv run ncm-train benchmark --config configs/tinystories/generator.yaml --machine t4 \
  --variant "eager: train.compile=false" --variant "compile: train.compile=true"

# 4. sample: upstream's sampler, optionally with a temperature per level (README, "Sampling")
uv run ncm-train generate --checkpoint-dir artifacts/tinystories-ours --samples 4
uv run ncm-train generate --checkpoint-dir artifacts/tinystories-ours --level-temperature 9:0,10:0,11:0,12:0
# or upstream's script, unchanged (uv finds this repo's environment from vendor/ncm)
cd vendor/ncm
uv run python generate.py --config configs/generation/tinystories.yaml --checkpoint-dir ../../artifacts/tinystories-ours
```

**Generate.** `ncm-train generate` loads the directory with upstream's `load_generation_config` and
`Generator` and samples with upstream's `generate_samples`, so default settings reproduce upstream
`generate.py`. The test runs both on a tiny export (CPU, KV cache and resize matrices on, as upstream's
defaults) and compares the records. Only the `precision` field differs: upstream records `bf16`, the
precision it was asked for, and we record `fp32`, the one that ran on CPU. The per-level temperature wraps
`_sample_level` on the loaded model instance. Upstream's `generate()` calls that method once per predicted
level, coarse to fine, when it is given the first level's codes. The wrapper counts the calls and passes
that level's temperature instead of the global one. It checks each call's number of positions against the
level's length and the number of calls against the number of levels, so a change in upstream's loop fails
loudly. With `soft_decisions` upstream feeds the next level and the decoded latent from the soft code
mixture, so the sampled codes are never used: per-level temperatures are refused there, before the model is
loaded. The other sampling settings either go through `_sample_level` (`cfg_scale` guides the logits inside it)
or act on the decoded tokens (frequency and adjacency penalties). Upstream's `_sample_level_raw` already treats temperature 0 as argmax before top-k and top-p, so
argmax and the filters are upstream's own code. The device reaches upstream's loader through
`$NCM_DEVICE`, set for the load only. The thread count is upstream's (4) while sampling and is restored
afterwards.

Configs:

| Config | What it is |
| --- | --- |
| `configs/tinystories/tokenizer.yaml` | paper Table 5: 30,000 updates, global batch 4,096 |
| `configs/tinystories/generator.yaml` | paper Table 6: 50,000 updates, global batch 2,048 |
| `configs/tinystories/generator_ablation.yaml` | the paper's short recipe (appendix F.3): 10,000 updates, batch 1,024 |
| `configs/smoke/*.yaml` | real architecture and data, 300 updates at a small batch, sized for a Mac |

`tokenizer.path` of a generator config can also point at the official `tokenizer.pt`, to train a
generator on the released tokenizer.

**Export.** The export directory has the layout of the official checkpoint (`tokenizer.pt`,
`generator.pt`, `config.yaml`, the BPE pickles), with the same dict structure inside the `.pt` files
and two added keys in `generator.pt`'s `inference` block, both ignored by upstream:
`tokenizer_fingerprint`, a hash of the weights of the tokenizer the generator was trained on, and
`weights`, which says which weights the file holds (`raw` or `ema`, see "Generator weight EMA";
`check` prints it, and "not recorded" for a file without the key, such as the official one). `check`
refuses a directory whose two files do not belong together (for the official checkpoint, which has no
fingerprint, it reports "not recorded"). `export` does not write a `tokenizer.pt` next to a
`generator.pt` that was trained on other weights (unless the matching generator run is exported in the
same command), and never replaces a `tokenizer.pt` that holds other weights, because a generator run
may name that file. `--overwrite-tokenizer` lifts both refusals. An export is staged: all files are
written under temporary names first, and a failure while they are written changes nothing. They are
then renamed into place one after another, which is not a single atomic step: if a rename fails, the
export stops, removes its temporary files and names the files it had already replaced; running the
export again repairs the directory.

A generator export needs the tokenizer the run was trained on, and copies it in when the export
directory does not hold it yet. It looks for it at the path the run recorded (absolute: inside the
container for a Modal run), then at the path relative to the training directory it recorded (runs from
now on) and at the run config's `tokenizer.path`, both taken from the current directory; the first that
holds those weights (by fingerprint) is used. When none does, the export stops and names `--tokenizer`:
`--tokenizer PATH` gives the tokenizer explicitly, a `tokenizer.pt` or an export directory holding one,
and is refused unless it holds the weights the generator was trained on. The pre-tokenizer files (BPE
pickles) come from the export directory, from beside that tokenizer, or from where the tokenizer's
config names them by a path; a missing one stops the export before anything is written. For example, a
Modal run trained on the official tokenizer, exported on the Mac:

```sh
uv run ncm-train export --out artifacts/ablation-official --generator-run runs/modal/generator_ablation_official \
  --tokenizer <official checkpoint directory>/tokenizer.pt
```

Upstream's `configs/generation/tinystories.yaml` takes the architecture from upstream's own config, so
it only fits models of that architecture. For any other architecture use the `generation.yaml` written
into the export: `uv run python generate.py --config <export>/generation.yaml`. That file names the
export directory by its absolute path: after copying or moving an export, also pass
`--checkpoint-dir <new place>` to `generate.py`, or it loads from the old place.

**Check.** `ncm-train check` prints, for the tokenizer: reconstruction accuracy and token cross-entropy
of the full hierarchy, accuracy with levels 1..k decoded, codebook utilization and code perplexity per
level, and two rows in nats that say how predictable a level's codes are (added 2026-12-16):

- `code entropy (nats)`: the entropy of each level's code distribution on the checked windows (the
  perplexity row is `exp` of it over the codebook size).
- `code entropy given left neighbour (nats)`: the entropy of a code given the code to its left at the
  same level, H(pairs) - H(left codes), from the counts of (left code, code) pairs on the checked
  windows. Pairs stay inside a window; a level of one code per window has no pair and shows `-`
  (`null` in the JSON). The row was added because the generator's difficulty appeared to track how
  predictable a compressor's codes are from their neighbours; no comparison of compressors with this
  row is recorded here yet.

The second number is **biased low on few windows**. A level with 4,096 codes has 16.8 million possible
pairs, and an entropy estimated from counts cannot exceed the logarithm of the number of pairs counted
(at 2,048 windows a level of 8 codes has 14,336 pairs: at most 9.57 nats for H(pairs), whatever the
codes do). So the estimate grows with the number of windows, like the codebook utilization does. Use it
to compare compressors measured on the same windows, not as the entropy of the code source. The official
compressor, first N windows of the tokenizer's validation set (short stories padded), CPU, FP32
(`--max-windows N`), levels 1 to 12 of lengths 1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128:

| Row | Windows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| code entropy | 256 | 5.385 | 7.051 | 7.352 | 7.285 | 7.311 | 7.186 | 7.374 | 7.187 | 7.290 | 7.380 | 7.499 | 6.857 |
| code entropy | 2,048 | 6.959 | 7.849 | 7.808 | 7.626 | 7.548 | 7.384 | 7.528 | 7.334 | 7.423 | 7.503 | 7.608 | 6.950 |
| given left neighbour | 256 | - | 0.551 | 0.902 | 1.323 | 1.541 | 1.825 | 1.815 | 2.107 | 2.231 | 2.352 | 2.367 | 2.156 |
| given left neighbour | 2,048 | - | 1.765 | 2.409 | 2.922 | 3.181 | 3.387 | 3.299 | 3.423 | 3.645 | 3.770 | 3.784 | 2.837 |

Eight times the windows raise the second row by 0.7 to 1.6 nats: at these counts much of the number is
the bias, not the compressor. For scale: independent uniform codes (true value log 4,096 = 8.32) at a level
of 128 codes give an estimate of 6.61 even on 27,631 windows (3.5 million pairs). The 2,048-window check
took 153 s and 2.5 GB of memory on the CPU, with a 16-window generator pass; the pair counts add no
measurable time (256 windows: 16.7 to 18.8 s with and without them; counting 3.5 million pairs takes
0.13 s).

Both rows are in the JSON report (`--out`): `tokenizer.code_entropy_by_level` and
`tokenizer.code_entropy_given_left_by_level`. The pair counts are kept sparse (only pairs that occur),
so memory follows the number of distinct pairs seen. For the generator the report names the weights
the file holds (`weights in generator.pt`: `raw`, `ema` with its decay and number of updates, or
`not recorded`).

**Checkpoints and resume.** A run writes `runs/<name>/checkpoints/step_XXXXXXXX.pt` every
`checkpoint.every_steps` updates and at least every `checkpoint.every_minutes`, atomically (temporary
file, then rename), keeping the newest `checkpoint.keep` (with `checkpoint.keep_milestones: true`, as on
Modal, every checkpoint at a multiple of `checkpoint.every_steps` is kept as well and `keep` counts only
the other ones). `--resume` continues from the newest one;
without it a run refuses a `run_dir` that already holds checkpoints. Data order, code corruption and
torch's random numbers are derived from `(seed, update number)`, so a resumed run with the same
`train.batch_size` does what the uninterrupted run would have done (on CPU the weights come out
identical; the tests check this). Windows are drawn per micro-batch and the tokenizer's codebook EMA
runs once per forward, so a resume with another physical batch (another machine) is not identical;
resume prints a warning then.
`train.time_limit_minutes` stops a run cleanly with a checkpoint, for sessions with a time cap;
`train.deadline_unix` does the same at a wall-clock time (seconds since 1970), counting start-up too.
Both are checked after every update; when one has passed the run writes a checkpoint and stops (an
evaluation due on that update still runs). Evaluations run when `eval.every_steps` says, and each `eval`
record in `metrics.jsonl` has the `seconds` it took.

`ncm-train evaluate --config <run's config> [--step N]` scores one saved checkpoint of a run (the newest
unless `--step`) with the config's `eval` settings (windows, batch) and appends its `eval` record to the
run's `metrics.jsonl` (`--eval-log evals.jsonl`: to that file in the run directory instead, so a
training session can write `metrics.jsonl` meanwhile); nothing else in the run directory changes. A step
that already has an `eval` record in `metrics.jsonl` or that file is refused (one per step), and so is a
step without a checkpoint (only the newest `checkpoint.keep` are kept, plus the milestones with
`checkpoint.keep_milestones`).
On resume the config decides: weight decay, betas and eps are taken from the config, not from the
checkpoint, and every config value that differs from the checkpoint's is printed with old and new value. A key
that the checkpoint's code did not have yet counts as what that code did (`LEGACY_VALUES` in
`src/ncm_train/config.py`, which is not always today's default: the generator did not prefetch before
`train.prefetch_batches`), so resuming an older checkpoint names only real changes.

**Non-finite updates.** When a micro-batch loss or the gradient norm of an update is NaN or infinite,
the run stops before the optimizer step and names the update and what was not finite. A checkpoint is
never written from weights that are not finite, so the newest checkpoint is always a good one. A
resume with unchanged settings replays the same updates and stops at the same place, so change a
setting first (learning rate, precision or seed). One exception: with the FP16 gradient scaler a non-finite gradient is the scaler's own overflow
signal; it skips that optimizer step and lowers its scale, and the run goes on. The skip is printed,
and `skipped_updates` in `metrics.jsonl` counts the skips of the session. A non-finite loss stops the
run with the scaler too.

**Logs.** Loss, learning rate, gradient norm and throughput (updates/s, windows/s, tokens or codes/s)
go to the console and to `runs/<name>/metrics.jsonl` (`log.every_steps: 0` turns this off). The file
holds one attempt per update: a fresh start moves an existing file aside to `metrics.jsonl.N`, and a
resume drops the records written after the checkpoint it continues from; `evals.jsonl` (the records of
`ncm-train evaluate --eval-log evals.jsonl`) is moved aside and trimmed the same way. When a checkpoint and an
evaluation are due on the same update, the checkpoint is written first.

**Devices.** `device: auto` takes CUDA, then MPS, then CPU. `precision: auto` uses BF16 autocast on
CUDA, FP16 with a gradient scaler on GPUs without native BF16 (T4), FP32 on MPS and CPU. Training uses
one GPU.

## Machine settings

`--machine <name>` applies known-good speed and memory settings from `configs/machines/<name>.yaml` on
top of the stage config; overrides on the command line still win. The name is looked up in
`configs/machines/` beside the package, then in the working directory; a path to a YAML file works too. A machine file has a section per
stage and may only set `train.batch_size`, `train.compile`, `train.compile_mode`,
`train.compile_cache_limit`, `train.precision` and `eval.batch_size`, so it changes how fast a run goes and how much memory it takes: the global batch and the schedule stay the
config's and the accumulation adapts. It is not bit-for-bit neutral: another physical batch draws other
windows per micro-batch, and the tokenizer's codebook EMA runs once per forward, so a run continued on
another machine differs from one that stayed (resume warns when `train.batch_size` changed). A batch that does not divide the global batch is an
error that names the machine file (the smoke configs' small global batches do not fit the H100 file).
`train.lean_quantizer` and `train.fast_code_search` (they change the arithmetic of the codebook EMA and of
the code search), `train.cudnn_benchmark` (no other arithmetic, but CUDA runs are no longer bitwise
repeatable), `train.level_attention`, `train.flex_attention` and `train.loss_chunk_windows` (other rounding;
flex also needs dropout off)
and `train.prefetch_batches` are speed settings too, but a machine file may not set them: a run gets them from its
config or its command line, where they are seen.

```sh
uv run ncm-train tokenizer --config configs/tinystories/tokenizer.yaml --machine rtx4070-12gb
```

| Machine | Tokenizer | Generator | Status |
| --- | --- | --- | --- |
| `h100` | batch 512 | batch 64, compile | measured |
| `rtx4070-12gb` | batch 128 | batch 16, no compile | measured (native Windows) |
| `rtx4070-wsl` | batch 256, compile | batch 32, compile | measured (WSL2; the tokenizer numbers need `train.lean_quantizer=true` on the command line) |
| `t4` | batch 64, FP16 | batch 16, FP16 | measured (Kaggle) |
| `a100-80gb` | batch 256 | batch 32, no compile | **not measured**, conservative guess |
| `l40s` | batch 256 | batch 32, no compile | **not measured**, conservative guess |

## Measured speeds

Training windows per second, 40-update runs at the batch shown (the global batch set to the same value,
no accumulation), TinyStories architecture, torch 2.15.0, measured 2026-12-13. The generator runs used
the official tokenizer. The WSL2 row comes from `ncm-train benchmark --check-grads` instead (timed updates
after a warmup, every variant's gradients checked against eager's).

| Machine | Precision | Tokenizer | Generator |
| --- | --- | --- | --- |
| RTX 4070 12 GB desktop, native Windows | BF16 | ~930 at batch 64, 128 and 256 (256 needs 11.9 GB) | 52 at batch 8 or 16; batch 32 spills into shared memory (5/s); batch 64 out of memory; no `torch.compile` (no Triton) |
| RTX 4070 12 GB desktop, WSL2 (torch 2.15.0+cu132, `ncm-train benchmark --check-grads`) | BF16 | 925 eager at batch 64; with `train.compile=true`: 1,108 at batch 64 with upstream's quantizer; with `train.lean_quantizer=true`: 1,414 at batch 64, 1,435 at 128, **1,469 at batch 256** (5.6 GB) | 52.5 eager at batch 16; with `train.compile=true`: 75.0 at batch 16 (5.9 GB), **83.8 at batch 32** (10.1 GB) |
| Kaggle T4 16 GB | FP16 | 243 at batch 64 | 19 at batch 16 |
| Modal H100 80 GB | BF16 | 3,073 at batch 128; 3,677 at batch 512 (23.7 GB) | 197 at b16; 255 at b64 (26 GB); 273 at b128 (51 GB); **433 at b64 with `train.compile=true`** (18.8 GB) |
| Modal T4 (one 20-update run of ours) | FP16 | - | 23 at batch 16 |

Measured Modal H100 bill: about $3.5-4.0 per hour; Modal's price list says $4.29 per GPU hour plus CPU
and memory (2026-12-13).

## Speed options

Nothing here is switched on in the configs or the machine settings until it is measured (batch prefetch, on by
default, excepted: it changes nothing that is computed); the Kaggle
benchmark below measures all of it at once.

### Pre-encoded codes (`data.codes_dir`)

Every generator update encodes its windows again with the frozen tokenizer, although a window's codes
never change. `ncm-train encode-codes --config <generator config> [--split train|valid|both] [--out
DIR]` encodes every window the config's data block yields (same window mode, short-story rule and
order as training) once, with the config's `tokenizer.path`, in FP32 and in chunks of the 128 MB
distance-matrix budget (see "Memory"). It writes `DIR/<split>.npy`, a memory-mappable `[windows, 641]`
array in the smallest unsigned type that holds the codebooks (`uint16` for 4,096 codes), and
`DIR/<split>.json`: the upstream commit, the window spec (the pad id only when windows are padded), window count and a hash
of every window's start (in the stream modes, where the starts
follow from the count, of mode, length and count), the level lengths
and codebook sizes, the dtype, the tokenizer fingerprint (the hash training already records) and the
token file's size, modification time and SHA-256. Progress is written to `DIR/<split>.partial.json`
after every block of 4,096 windows (with the TinyStories tokenizer) and the header comes last, so an
interrupted encode continues where it stopped when the same command is run again; a finished split is
not encoded again (unless its array is missing or has another shape or type: then it is encoded again).
`--limit N` stops after N windows (an unfinished encode, for timing); `--overwrite` replaces codes in
`DIR`, finished or not, that were made for something else (refused otherwise); codes that fit the run
are kept and continued.

With `data.codes_dir: DIR` in a generator config (default null), training reads the codes of its sampled
windows from `DIR/train.npy` instead of encoding them, and so does the first-level unigram. Evaluation
reads `DIR/valid.npy` when it is there and encodes as before when it is not; `ncm-train evaluate` opens
only the validation codes and does not need the training ones. Validation codes that do not fit the run
or are not finished are left out with a note (evaluation then encodes); training codes must fit. Windows, corruption, level
inputs, unigram and evaluation are otherwise untouched: the same windows are drawn and the same code
tensor goes in. A run refuses to start when the cache does not belong to it, and names what differs
(tokenizer fingerprint, upstream commit when both are known, window spec or count, the window starts, level lengths, codebook sizes, the
token file's size or content) or that the encode is not finished. The token file is taken as unchanged
when its size and modification time match the header; otherwise its SHA-256 is computed and compared
(0.4 s for the 1.1 GB TinyStories train file on the Mac, when it is in the page cache).

Identity: on CPU, training with and without the cache gives the same losses, evaluation and weights bit
for bit, resume included (`tests/test_codes_cache.py`). The cache is encoded in chunks of 64 windows,
training encodes at its physical batch; the codes are an argmin over distances, so a different matmul
blocking could in principle flip a near-tie. Measured on MPS: 0 of 1.3 million codes differ between
chunks of 64 and 16 (2,048 windows, official tokenizer). On CUDA the Kaggle benchmark measures it.

Size: TinyStories train has 2,592,784 generator windows x 641 codes x 2 bytes = 3.3 GB (valid: 26,340
windows, 34 MB). Encoding speed, measured on the Mac (M5, MPS, FP32): 325 windows/s, so about
2.2 h for the training split, against about 200 h for one epoch of generator training there (3.5
windows/s at batch 1). **Estimate, not measured**: on a T4 the encode should take 0.5 to 2 h against
38 h per epoch at 19 windows/s (2 to 6 %); on an H100 tens of minutes against 1.7 h per epoch at 433
windows/s. The ablation recipe draws 10.24 million windows (about 4 epochs), the full recipe 102 million
(about 40). What the cache saves per update is the encode's share of an update, which the benchmark
reports.

**Check 3** (the ablation recipe, `configs/tinystories/generator_ablation.yaml`, on our own tokenizer) with the
codes encoded once. The export directory is the one the config's `tokenizer.path` names; `encode-codes` reads
the tokenizer from there, and training refuses the codes unless they were made with those weights (fingerprint),
the same upstream commit, window set and token files:

```sh
# 1. export the tokenizer run (writes artifacts/tinystories-ours/tokenizer.pt and the BPE pickles)
uv run ncm-train export --out artifacts/tinystories-ours --tokenizer-run runs/tinystories/tokenizer
# 2. encode every generator window once with that tokenizer (FP32, on the GPU when there is one; train 3.3 GB,
#    valid 34 MB; run the same command again to continue an interrupted encode)
uv run ncm-train encode-codes --config configs/tinystories/generator_ablation.yaml --out data/codes/tinystories-ours
# 3. train from the codes (prefetch is on by default: the next micro-batch's codes and corruption are prepared
#    while the current one runs)
uv run ncm-train generator --config configs/tinystories/generator_ablation.yaml --machine rtx4070-wsl \
  data.codes_dir=data/codes/tinystories-ours
```

On CPU the export, encode and both training paths are run by `tests/test_generator_speed.py` (from the command
line, as above): training from the codes and encoding on the fly give the same losses, evaluations and weights
bit for bit. On CUDA the two can differ where a window's codes do (a near-tie flipped by another matmul blocking,
see "Identity" above).

### Lean quantizer (`train.lean_quantizer`)

Tokenizer only (default false; in a generator config the key is refused as unknown: the generator never
runs the quantizer's training forward), and only with `train.quantizer_fp32: true` (the default): with the
quantizer under autocast, upstream's EMA sums are rounded to FP16/BF16 and the lean FP32 sums would drift
from them, so the config refuses that combination. Upstream's quantizer training forward builds, per level and per
forward, a float32 one-hot matrix of `[windows x level length, 4,096]` and takes the codebook EMA
statistics from it (`encodings.sum(0)` and `encodings.t() @ inputs`, a second matmul as large as the
distance matmul); it also builds the distance matrix from three temporaries of that size and keeps each
level's distances and one-hot alive until the next level has built its own. With the option the built
quantizer gets our own forward (`src/ncm_train/lean_quant.py`, set on the instance; upstream's file is
untouched, and `z_to_idx`, `encode` and the other inference methods are upstream's): the counts and sums
are `index_add_`s over the chosen codes, the distances are computed into one buffer without autograd
and freed after the argmin. Everything else is upstream's, in upstream's order, with the same draws from
torch's random number generator: per-level EMA decay (with our accumulation correction), epsilon
smoothing, dead-code restart, `codebook_hit`, the straight-through estimator at level 0, `quant_resi`,
the VQ loss, nested dropout and its annealing counter, the returned tuple.

Equivalence (`tests/test_lean_quant.py`, CPU, tiny models): the distances are upstream's bit for bit
(the same matmul, then `(a + b) + (-2m)` instead of `(a + b) - 2m`, which IEEE arithmetic rounds the
same); the codes, `codebook_hit`, the EMA counts, the nested-dropout counter and the random generator's
state are identical; EMA sums, codebooks, VQ loss, output and gradients agree within rtol 1e-5, atol 1e-6
(the sums are added in another order); after 10 accumulated updates losses agree within 1e-4 relative,
weights within rtol 1e-4, atol 1e-5, and the codes of 64 windows are identical; with dead-code restarts,
nested dropout (every forward and annealed), per-level decay and learned sampling at all levels as well.
On CPU the results were in fact bit for bit equal everywhere, also over 8 updates of the real TinyStories
tokenizer (batch 16, 2 micro-batches): 0 of 164,096 codes differ on 256 windows afterwards. On CUDA the
sums may differ in the last bits (another reduction order), so a near-tie can flip a code now and then;
and `index_add_` adds with atomics there, in an order that changes from run to run, so two lean runs with
the same seed, or a resumed run and an uninterrupted one, can drift apart: bitwise reproducibility of
resume is not guaranteed with `train.lean_quantizer` on CUDA.

Memory and time, measured on CPU (FP32, real architecture, torch profiler peak of live tensors):

| Batch | Quantizer forward peak, upstream / lean | Whole update peak, upstream / lean |
| --- | --- | --- |
| 16 | 0.26 / 0.16 GB (0.63) | 0.46 / 0.46 GB (1.00) |
| 64 | 1.01 / 0.55 GB (0.55) | 1.83 / 1.83 GB (1.00) |

The quantizer's own peak drops by 37 to 45 %, but on CPU the update's peak does not move: it comes later,
at the decoder's `[windows, 128, 8,192]` logits and the cross-entropy and its backward, when the
quantizer's matrices are already freed. Whether that holds on CUDA (BF16/FP16 activations, the quantizer
in FP32) is for the Kaggle benchmark to show. CPU time is dominated by the `quant_resi` convolution; the
quantizer's matmul time halves (152 to 76 ms at batch 64). It works with `train.compile` (checked on CPU with
a small model: losses within 1e-6 of upstream's compiled).

Host synchronisations and `torch.compile`. Upstream's forward reads every level's codebook utilization with
`.item()` (12 host synchronisations per forward), marks `codebook_hit` with `index_put_` of a Python 1 (on
CUDA a blocking copy of that 1 to the GPU per level) and picks each level's `quant_resi` module with numpy,
which dynamo cannot trace: a graph break inside the level loop, so a compiled model ran that whole loop
eagerly. The lean forward returns the utilization as float64 tensors with upstream's values (the trainer
ignores them; `.tolist()` gives upstream's floats; on MPS, which has no float64, they are computed on the
host from one read of all levels' counts), marks the hits with `index_fill_` (the same result), picks
the `quant_resi` modules once, and draws nested dropout's two random numbers in two small functions outside
the compiled graph (`torch.compiler.disable`): the same draws from the same CPU generator in the same order
as eagerly (before, a compiled run drew the first one with inductor's own generator). Compiled, the level
loop is now one graph: on CPU (tiny tokenizer, inductor) 4 graph breaks instead of 7, 1 recompile (one graph
per nested-dropout decision) instead of 10, no eager frame instead of 1. Eager results are unchanged bit for
bit (CPU, 8 updates of the tiny tokenizer with and without dead-code restarts, 3 updates of the TinyStories
recipe on its data, against the code before the change). Left as upstream has them: the annealed
nested-dropout probability (one `.item()` per forward, only with `fine_drop.prob_start`) and dead-code restarts
(one `.item()` per level and a graph break in the loop, only with `restart_threshold` > 0, which the recipe
leaves at 0).

### Fast code search (`train.fast_code_search`)

Tokenizer only, only with `train.lean_quantizer: true` (the config refuses it otherwise), default false;
a machine file may not set it. It replaces the lean quantizer's nearest-code search (the FP32 distance
matmul against all 4,096 codes, run on the RTX 4070 as `ampere_sgemm` without tensor cores, about 30 ms
per update at batch 256) by an FP16 shortlist whose result is certified by an error bound
(`fast_nearest_codes` in `src/ncm_train/lean_quant.py`):

1. One FP16 matmul (tensor cores, twice the FP32 rate on an RTX 40xx) of the augmented rows
   `[x, c_b, c_n]` and codes `[e, |e|^2, |e|]` gives, per code, minus half a lower bound of its FP32
   distance: the error bound of this pass and of the FP32 path is folded into the coefficients `c_b`
   and `c_n` (per row), so that ranking by the FP16 score is ranking by the lower bound. In blocks of
   4,096 rows (32 MB of FP16 at a time instead of the FP32 path's 512 MB buffer at level 128).
2. Per row the 8 codes of the best scores; their FP32 distances, with the FP32 path's formula, pick the
   code (of equal distances the lowest index, as argmin does).
3. A row is certain when the lower bound of the 9th code is above the smallest upper bound among the 8:
   then no code outside them can be the FP32 path's argmin. Uncertain rows get the FP32 path's own
   distances. When more than 1/32 of a level's rows are uncertain, or a value could overflow FP16,
   the whole level takes the FP32 path (one host synchronisation per level for that decision; inside
   `torch.compile` it is a `torch.cond`, so the graph does not break).

The bound (`fast_search_bounds`): with nx >= |x|, n_j >= |e_j| and the low type's unit roundoff ul
(2^-11 for FP16), the FP16 dot product of K terms is off by at most kappa x sum|r v| (plus subnormal terms),
kappa = 1.01 (2 ul + ul^2 + 2 K 2^-23 (1 + ul)^2 + ul (1 + ul)^2 (1 + 2 K 2^-23)): rounding the inputs, the
FP32 summation at four times the classical bound (so that adders which truncate are covered), rounding the
result. The FP32 path's distance is off from the exact value of its formula by at most
E_D = 2.02 (E_mm + 2^-24 (|x|^2 + |e|^2 + nx n)), E_mm = 2 C 2^-23 nx n. Both are affine in n_j and |e_j|^2,
and the coefficients are chosen so that a - 2 H_j - gamma <= D_j <= a - 2 H_j + 2 beta |e_j|^2 + 2 alpha n_j +
gamma for every code. So a row gets the FP32 path's code, except where the FP32 distances of two codes lie
within FP32 rounding of each other (the candidates' dot products are summed in another order than the full
matmul's): a tie that either path may break either way. The bound assumes FP32 sums, which PyTorch's cuBLAS
defaults do not promise for FP16 (split-K partial sums may be reduced in FP16:
`allow_fp16_reduced_precision_reduction`, on by default; `allow_fp16_accumulation` would sum in FP16
throughout). So the shortlist matmul is a custom operator (`ncm_train::shortlist_scores`) that switches both
off for its own call and puts the exact previous state back right after it (cuBLAS reads them when the matmul
is launched). No other matmul or convolution sees a changed setting: with the option on, the encoder and
decoder (FP16 autocast on a T4, say) compute exactly what they compute without it. `torch.compile` does not
trace into a custom operator: dynamo and inductor call it as it is on every call, so the switch happens around
the very matmul when compiled as well, without a graph break (checked on CPU with inductor: the settings
inside and outside the call, on every call). With TF32 matmuls allowed the FP32 path's bound is widened: the
setting (`torch.backends.cuda.matmul.allow_tf32`) is read when the trainer is built, and a later change stops
training before the next forward. Without `train.compile` on CUDA the trainer warns: eagerly each level's decision
is read on the host, a blocking synchronisation per level and forward.

Checked on CPU (`tests/test_fast_code_search.py`, the low-precision matmul simulated: inputs rounded to FP16
or BF16, products summed in FP32, the result rounded): the bound holds for every row and code on random data
from 3e-6 to 5 in scale (FP16 subnormals included) and codes of very different lengths; the codes equal the
FP32 path's on random data, codebooks with spread norms, and rows almost equally far from 12 codes (all
uncertain, so the FP32 path); rows halfway between two codes differ only by rounding ties; values beyond the
FP16 range send the level to the FP32 path; compiled and eager give the same codes in all three cases (all
certain, some uncertain, the whole level) without a graph break; 8 updates of the tiny tokenizer with and
without it give the same losses and weights bit for bit. On the official tokenizer and 32 validation
windows (CPU): 0 of 20,512 codes differ, every row of levels 1 to 11 is certain, level 0 is beyond the FP16
range (its inputs and codes are of the order of 1e11) and takes the FP32 path (it has one row per window).

On the GPU: `scripts/check_fast_code_search.py` compares both paths on TinyStories validation windows
through a tokenizer (by default the official one), per level: codes that differ, how many of those are
rounding ties (the two distances in float64 within the sum of the two codes' E_D), the share of uncertain
rows, the levels that took the FP32 path, and with `--repeats` the time and peak memory of each search. It
exits with status 1 when a differing code is not a rounding tie. Not measured yet: the speed and the share
of uncertain rows on CUDA.

### Batch prefetch (`train.prefetch_batches`)

Both stages, default true; a machine file may not set it. During training a background thread prepares the
next micro-batch while the current one runs, on CUDA in pinned (page-locked) memory, so the copy to the GPU is
queued without waiting for the GPU (a copy from ordinary memory waits until all queued work is done; on the
RTX 4070 under WSL2 the profiler showed about 11 ms per update of pageable host-to-device copies, and the
benchmark 15 ms of data per update). For the tokenizer a micro-batch is its windows. For the generator it is its
windows (or with `data.codes_dir` the cached codes of the same windows) and its conditioning corruption: the
replacement codes, drawn from the corruption's own generator seeded from (seed, update, micro-batch), in the
same order as before (per level a uniform number per code, then a random code per code), as one int64 tensor
(-1 where the code is kept; `corruption_replacements` in `src/ncm_train/corruption.py`). Before, the corruption
was drawn when the micro-batch ran and its 20 small tensors were copied to the GPU one by one, each copy from
ordinary memory waiting for the GPU's queue. A micro-batch depends on nothing but (seed, update, micro-batch), and
preparing it draws from no global random generator, so the same windows and the same corruption reach the model
in the same order: losses and weights are bit for bit the same with and without it (CPU: the tokenizer 8 updates
of 3 micro-batches with both quantizers, the generator 6 updates of 3 micro-batches on the fly and from the codes
cache, and resumed runs), and the same as commit b93bd9b, which had no generator prefetch (CPU, both stages, both
quantizers, both generator data paths, 6 updates of 3 micro-batches with evaluation). Outside training
(`ncm-train benchmark --check-grads`, evaluation) batches are loaded when they are asked for. In the benchmark's
breakdown the generator's corruption draws now count under "data" when a batch is not prefetched, and "corrupt"
is only their application on the GPU.

### cuDNN autotuning (`train.cudnn_benchmark`)

Tokenizer only, default false; a machine file may not set it. On CUDA it sets
`torch.backends.cudnn.benchmark = True` while the training loop runs (and puts the previous value back when it
ends; a model built only to evaluate, `ncm-train evaluate`, never sets it): cuDNN times its convolution algorithms for
each new shape and keeps the fastest, for the `quant_resi` Conv1d layers (12 levels, 12 lengths) among
others. The algorithms compute the same convolution in the same precision (FP32, or TF32 where PyTorch
allows it, as without the option), in another order of operations, so no math changes; but which algorithm
wins can differ from run to run, so CUDA runs with it are not bitwise repeatable (as with
`train.lean_quantizer` on CUDA). No effect on CPU or MPS. `train.prefetch_batches` is not compared on resume (no
"config differs" warning when it changes); `train.cudnn_benchmark` is, because a resume that switches it changes
whether the run is repeatable.

### Level-by-level attention (`train.level_attention`)

Generator only, default false; a machine file may not set it; compared on resume; refused together with
`train.flex_attention`. Upstream's mask (`attn_mask_for_masking`, `block_diagonal`): the prefix token attends to
itself, every predicted position to the prefix and to its own level, nothing else (with `block_causal`, also to the
coarser levels). The default path computes all 641 x 641 scores of a window and masks 87 % of them away (53,249
pairs are allowed), through SDPA with a dense mask, which keeps SDPA off its flash kernel. With
`train.level_attention: true` the training forward (`GeneratorForward`, compiled with `train.compile`) attends one
segment at a time with plain SDPA calls and no mask: the prefix against the prefix, then each level's queries
against the prefix and that level's keys (`block_causal`: everything up to the end of the level, a contiguous
range). This is the same attention, not an approximation: a row's softmax over its allowed keys is the masked
softmax, whose masked weights are 0. The layout is derived from the model and checked against its own mask when the
trainer is built; any other mask is refused. Dropout is the same: SDPA drops each allowed weight of a segment with
probability `model.dropout` and scales the kept ones by 1 / (1 - p), as the default path does to the whole row
(the masked weights are 0 either way); only the random numbers differ. The 12 segments have fixed shapes, so
`torch.compile` traces the loop once, without a graph break.

The blocks run through `block_forward` / `attention_forward` (`src/ncm_train/generator_forward.py`), which follow
upstream's `Block.forward` and `SelfAttention.forward` without a key/value cache, with the attention call
replaceable; with upstream's own call they give upstream's block output bit for bit, dropout draws included
(tested with the TinyStories block, parallel blocks with normformer, layerscale with grouped keys, and without
RoPE). The model's own forward (evaluation, `--check-grads`' eager reference, the export, upstream's scripts) keeps
the default attention; no parameter, buffer or config block changes, so checkpoints and exports are as without it.

Checked on CPU (`tests/test_generator_speed.py`): the layout's mask equals upstream's exactly (both patterns, the
TinyStories levels); with dropout off, outputs and the gradients of q, k and v equal the default path's to 1e-6
(FP32), and so do a whole trunk's hidden states and every parameter's gradient (relative 1e-4); with dropout 0.1,
one-hot values show each weight: masked pairs never get weight, 10.0 % +- 0.5 % of the allowed weights are dropped
(the default path's too), every kept one is scaled by exactly 1 / 0.9, and the mean over 2,000 draws is the
eval-mode output; 6 updates without dropout train to the default path's losses (relative 1e-4); compiled on CPU it
has the default path's graph breaks and recompiles, no eager frames, and passes `--check-grads` (also with the
chunked loss). Two CUDA tests (skipped on the Mac) compare it with the dense path in FP32 and BF16, eager and
compiled, check the dropout share of the CUDA kernels, and the compiled training forward's loss and gradients
against the eager model.

Expected effect (FLOPs, not measured): per window and layer the dense attention does 4 x 64 x 641^2 x 12 heads =
1.26 GFLOP in the forward, level by level 4 x 64 x 53,249 x 12 = 0.16 GFLOP, 7.7 times less (the backward scales
the same way). Against the rest of a layer (about 2 x 7.1 M weights x 641 positions = 9.1 GFLOP) the dense
attention is about 12 % of the forward's FLOPs, level by level under 2 %. What it saves in time also depends on the
kernels: without a mask SDPA can use its flash kernel, with dropout; the 12 small calls per layer cost launches. On
the RTX 4070 the benchmark decides: `ncm-train benchmark` with a variant `"level attention:
train.level_attention=true"` beside the configured default.

### FlexAttention (`train.flex_attention`)

Generator only, CUDA only (training refuses it on CPU and MPS, where FlexAttention has no backward; a config with it
still loads anywhere, for a launch or an evaluation), default
false; a machine file may not set it; compared on resume. The generator's attention is
block-diagonal over the levels: the prefix token sees itself, every predicted position the prefix and its own
level. The default path (upstream's) runs it through SDPA with a dense 641 x 641 mask, so every score is computed
and most are masked away (53,249 of 410,881 pairs are allowed at TinyStories size), and a dense mask keeps SDPA
off its flash kernel. Upstream already has a FlexAttention path (`use_flex_attention` in the model block,
`_get_flex_block_mask`): a block mask of 128 x 128 blocks that skips the 16 of 36 blocks with no allowed pair and
needs the mask function only inside partial blocks. With `train.flex_attention: true` the trainer runs that path
for the training forward only (`GeneratorForward` in `src/ncm_train/generator_forward.py`, compiled with
`train.compile`): the model's own forward, so evaluation, `--check-grads`'s eager reference, checkpoints, the
export and upstream's scripts, keeps the default attention. The model block is unchanged (and the config refuses
`model.use_flex_attention: true`, which would go into the export), no parameter or buffer is added, so a
checkpoint trained with it loads without it and the other way round.

What was checked: the block mask equals the dense mask exactly on the TinyStories level structure, element by
element, and block by block (every allowed pair lies in a block the kernel visits, every block it treats as full
is all allowed); the 641 positions are not a multiple of 128, and FlexAttention bounds the keys at the sequence
length (the mask function alone would allow the padding of the last block). On CPU FlexAttention's forward equals
SDPA's with the dense mask to 1e-5 (random inputs, the real structure), and so do the hidden states of a whole
generator. FlexAttention has no backward on CPU or MPS and no compiled CPU kernel, so the gradients, the compiled
kernel and BF16 are checked on CUDA only: `tests/test_generator_speed.py` has two tests that run there (they are
skipped on the Mac), and `ncm-train benchmark --check-grads` compares a compiled flex variant with the eager model
(default attention) under BF16 autocast. Not measured yet: its speed.

**It is not the same training with dropout.** Upstream's flex path applies no attention dropout: the default path
drops attention weights at `model.dropout` (0.1 in the TinyStories configs) in training, FlexAttention has no
dropout. The two paths would train different models, so `train.flex_attention` needs `model.dropout: 0` (the
config refuses it otherwise; upstream has no separate key for attention dropout). To measure its speed, compare
it with the default path both at `model.dropout=0`; for the paper's recipe it stays off, and level-by-level
attention (above) is the way to skip the masked scores with dropout.

### Chunked cross-entropy (`train.loss_chunk_windows`)

Generator only, default 0 (off); a machine file may not set it; compared on resume. The heads are tied to the
codebooks with a learned scale and score 11 levels x 4,096 codes: the logits of a micro-batch are
batch x 640 x 4,096, 10.5 MB per window in FP32. Without the option the model returns all of them, and the loss
keeps FP32 copies of them for the backward (the scaled distances for the learned scale, the log-softmax), which
the backward joins with gradients of the same size. With `train.loss_chunk_windows: N` the training forward stops
at the last layer norm (`hidden_states`, upstream's forward up to the heads; the tests compare `head_logits` of it
with the model's forward bit for bit) and `chunked_generator_loss` runs the heads and the cross-entropy N windows
at a time, each chunk a checkpoint (`torch.utils.checkpoint`): its forward keeps only the chunk's per-position
sums, its backward computes the chunk's logits again. The same math: the same heads under the same autocast, the
cross-entropy in FP32, the mean over the windows, the same level weights (no position is ignored, as without the
option); only the order of the sums differs. Checked on CPU: loss, per-position cross-entropy and every parameter's
gradient equal the plain path's to FP32 rounding (relative 1e-6 for the loss, 1e-5 for the gradients) for chunks of
1, 2, 3, 7 and 50 windows of a batch of 7, with tied heads (learned and fixed scale) and untied ones; 6 updates
with padded windows train to the same losses (relative 1e-4); `--check-grads` passes with it compiled. The heads
run eagerly then (the trunk is compiled): roughly 18 passes over the logits per update instead of a few fused
kernels, a cost to measure.

Memory (an estimate from tensor sizes, not measured): at batch 64 one FP32 copy of the logits is 0.67 GB. Eagerly
the plain path holds about two such copies for the backward and two more while the loss's backward runs, about
2.7 GB at its peak; compiled (inductor fuses the head's arithmetic and the softmax), about 1.0 to 1.7 GB. With
chunks of 8 windows a chunk's few copies are about 0.4 GB. So the option saves about 1 to 2.5 GB at batch 64.
That does not make batch 64 fit in 12 GB: the measured peaks (5.9 GB at batch 16, 10.1 GB at batch 32, compiled,
RTX 4070) grow by 0.26 GB per window, which puts batch 64 at about 18.5 GB, 16 to 17.5 GB with the option. Most of
it is the transformer's activations; fitting batch 64 would need activation checkpointing of the blocks.

### Compile mode and recompile limit (`train.compile_mode`, `train.compile_cache_limit`)

Both only act with `train.compile: true` (they are checked either way, and ignored without compile), both
may be set in a machine file, and neither changes what is trained: the model, the data order and the
schedule stay the same. They, `train.compile` and `train.compile_allow_cudagraph_accumulation` are not
compared on resume (no "config differs" warning when they change).

`train.compile_mode` (default `default`) is passed to `torch.compile(model, mode=...)`: `default`,
`reduce-overhead`, `max-autotune` or `max-autotune-no-cudagraphs`. `reduce-overhead` and `max-autotune`
record CUDA graphs (on CUDA only; inductor leaves them out on other devices), `max-autotune` and
`max-autotune-no-cudagraphs` also try several kernel variants per operation while compiling, which makes
the compile take much longer. In the two CUDA-graph modes the trainer marks a new CUDA-graph step
(`torch.compiler.cudagraph_mark_step_begin()`) before every call of the compiled model, that is before
every micro-batch: a micro-batch's forward and backward run before the next call, and every output of the
compiled model is turned into new tensors within its micro-batch (the loss, the logged sums), so nothing
is read after the next step overwrites the graphs' outputs. Evaluation (during training, `ncm-train
evaluate`) always calls the uncompiled model, so it never meets the CUDA graphs.

What is verified for gradient accumulation: on CPU, where inductor records no CUDA graph, a compiled run
gives the losses of an eager run, `reduce-overhead` included (see below), and `ncm-train benchmark
--check-grads` gives `grads ok` for every mode. What is not: on CUDA, whether a graph replay for the next
micro-batch leaves the gradients of the earlier micro-batches of the same update intact (they may sit in
memory the graphs own). So the config refuses `reduce-overhead` and `max-autotune` with more than one
micro-batch per update (`train.global_batch_size` > `train.batch_size`) unless
`train.compile_allow_cudagraph_accumulation: true` (default false), which should only be set after
`ncm-train benchmark --check-grads` with that mode said `grads ok` on the GPU in question. `default` and
`max-autotune-no-cudagraphs` record no CUDA graphs and are always allowed, and so is any mode with one
micro-batch per update. Measured on an RTX 4070 under WSL2 (2026-12-13): `--check-grads` with
accumulation fails in both CUDA-graph modes ("accessing tensor output of CUDAGraphs that has been
overwritten by a subsequent run"), so the refusal stays. Not checked on a GPU yet: CUDA graphs keep their own memory
pool, so the peak memory is higher and a batch that fits in `default` mode may not; inductor records no
CUDA graph for a graph it cannot record (it says `skipping cudagraphs due to ...` in its log); and a run
in a CUDA-graph mode is not checked to be reproducible (dropout draws inside the graphs).

`train.compile_cache_limit` (default 64): before compiling, dynamo's `recompile_limit` (per function) and
`accumulated_recompile_limit` (formerly `cache_size_limit` and `accumulated_cache_size_limit`) are raised
to at least this value; they are process-wide and never lowered (upstream's generation code raises the same
limits before it compiles). With dynamo's default of 8, a function compiled for an 8th shape is not
compiled again: from then on it runs eagerly. Upstream's tokenizer quantizer calls its per-level helpers
once per level with another length each, 12 levels at TinyStories size. Measured on CPU (TinyStories
tokenizer, FP32, batch 2, inductor, 5 updates): with the limit at 8, 13 recompiles and one function at the
limit, running eagerly; with 64, 16 recompiles and none at the limit. With either limit, the rest of
upstream's quantizer forward after its nested-dropout draw (`float(torch.rand(()))`, `models/quant.py`
line 475) runs eagerly: that draw is a graph break, the rest has another one (a data-dependent operation)
inside its level loop, and dynamo runs a frame with a graph break in a loop eagerly (the functions it
calls are still compiled as frames of their own). The lean quantizer's forward no longer has these breaks
(see "Lean quantizer"). `ncm-train benchmark` shows all of this per variant.

On CPU (tests, tiny tokenizer, inductor) a compiled run gives the same losses as an eager one within
1e-7 relative over 4 updates with accumulation, with the lean quantizer too, when inductor draws its
random numbers through eager's generator (`torch._inductor.config.fallback_random`); by default inductor
generates its own dropout masks, so a compiled run and an eager one draw different dropout (losses 2 %
apart after 4 updates there). That was so before these settings as well.

### `ncm-train benchmark`

```sh
uv run ncm-train benchmark --config configs/tinystories/generator_ablation.yaml --machine t4 \
  --variant "eager: train.compile=false" \
  --variant "eager + cache: train.compile=false data.codes_dir=/tmp/codes" \
  --warmup 5 --steps 20 --profile-steps 10 --out bench.json tokenizer.path=...
```

Each `--variant "NAME: key=value ..."` is a list of config overrides on top of the config, the machine
settings and the overrides given for all variants. A variant trains `warmup + steps + profile-steps`
updates with one micro-batch each (the global batch is set to the physical batch), with no checkpoints,
evaluation or training log, in a scratch run directory that is removed afterwards (for the generator the
unigram is counted on 256 windows unless overridden). The table has, per variant: windows/s (median over
the timed updates after the warm-up, which is where `torch.compile` compiles), ms per update with its
range, peak memory of the timed and profiled updates (CUDA's peak allocation, its statistics reset at the
first timed update; on MPS the driver's allocation sampled once per update; none on CPU), the peak of the
set-up before them (build, unigram, warm-up and compile), the warm-up time and, for compiled variants, what
dynamo did during the variant (its counters are cleared when the variant starts): graph breaks met while
compiling, recompiles, eager frames (functions whose compile failed on code dynamo does not support, which
then run eagerly; a function skipped because it has no tensor operations counts as compiled) and,
among those, limit hits (functions at the recompile limit, see `train.compile_cache_limit`; dynamo's
limits are put back after each variant, so one variant's limit does not carry over to the next, and so are
`torch.backends.cudnn.benchmark`, which `train.cudnn_benchmark` sets process-wide); then a breakdown in ms per update over the profiled updates: data
(windows or cached codes to the device), encode, corrupt, level inputs, forward (for the tokenizer
without compile also its encoder, quantizer and decoder), loss (the cross-entropy after the forward; with
`train.loss_chunk_windows` also the generator's heads, which then run outside the forward), backward, grad clip,
optimizer and the rest.
The breakdown wraps those calls with timers that synchronise the device before and after, the approach
of the earlier profiling script; the wrappers are removed after each variant, also when it fails, and
the profiled updates are not counted in windows/s. A variant that fails (out of memory, a compile
error) gets a "failed" row and the others still run; a config error in any variant, or a `data.codes_dir`
whose training codes are missing, unfinished or made for something else, stops before anything runs.
`--variant NAME` without `=` is a variant without overrides. It works on CUDA, MPS and CPU (CPU only for the tests).

`--check-grads` adds a gradient check after every compiled variant that ran: a trainer of its own (so the
timed run is untouched) runs one update of 2 micro-batches from the same weights, buffers and batch, first
through the compiled model 3 times (so CUDA graphs, in the modes that record them, replay by then), then
eagerly, then compiled once more, with weights and buffers put back before each. The eager update is the model's
own forward and loss (default attention, the plain loss), so a generator variant with level attention,
FlexAttention or the chunked loss is checked against the default path; all three run with the training loop's
`train.cudnn_benchmark`. It compares each
micro-batch's loss and every parameter's accumulated gradient before clipping: the error of a parameter
is |compiled - eager| / max(|eager|, 0.001 x the norm of all eager gradients), and the largest one must be
at most 1e-3 in FP32 and 5e-2 under BF16/FP16 autocast (eager rounds every operation's output there, the
compiled kernels keep fused intermediates in FP32; a gradient overwritten by the next micro-batch is off by
the order of 1). Randomness is taken out: dropout is off for the check (every numeric `*dropout*` setting
of the `vqvae` or `model` block set to 0) and inductor draws any other random numbers through eager's
generator (`torch._inductor.config.fallback_random`); nested dropout and corruption draw from seeded
generators outside the graphs anyway. The table's last column says `grads ok` or `grads MISMATCH (max rel
err ...)`, a line under the table names every variant that did not pass, and the JSON has `grad_check` with
the errors, the worst parameter and the tolerance.

Why a subcommand and not a script under `scripts/`: it needs the config loading, the machine settings
and the trainers anyway, so as part of the package it is about the same size, the CPU tests run it in
`uv run pytest`, and the wrappers sit next to the code they wrap instead of in a file that is only run
on Kaggle.

### The Kaggle benchmark

`scripts/kaggle/benchmark/benchmark_kernel.py` (kernel `<your-kaggle-user>/ncm-benchmark`, T4,
internet on, datasets `<your-kaggle-user>/ncm-tinystories` and `<your-kaggle-user>/ncm-trainer-code`)
unpacks the code as the profiling kernel did and then:

1. encodes the generator's training windows with the official tokenizer: 20,000 windows first to
   measure the rate, then the whole split when that projects to at most 45 minutes; otherwise it cuts
   the training stream after the stories of the first 100,000 windows and every variant trains on that
   subset (the speed of an update does not depend on which full-length windows it draws), and the full
   encode time is reported as a projection;
2. encodes 4,096 cached windows again at batch 16 and counts the codes that differ;
3. benchmarks (FP16, `--machine t4`, 5 + 20 + 10 updates): generator {compile off, on} x {cache off, on}
   at batch 16; tokenizer {lean quantizer off, on} x {compile off, on} at batch 64; then the fastest
   generator combination at batch 64, 48 or 32, the largest whose batch-16 peak memory scaled up fits
   90 % of the GPU, and the faster lean tokenizer variant at batch 512, 384, 256, 192 or 128, the largest
   whose batch-64 peak scaled up fits 90 % of the GPU;
4. prints the tables, the encode rate and time and the agreement, and writes
   `/kaggle/working/benchmark/{generator,tokenizer,generator_larger,tokenizer_larger,summary}.json`. The
   codes go to `/tmp`, so they are not saved as kernel output.

Expected runtime (estimate): set-up 3 min; probe 1 min; generator variants about 1 min each without
compile and 3 to 4 min with (compile happens in the warm-up); tokenizer about 1 min per eager and 3 min
per compiled variant, 8 min for the four; generator larger batch 3 to 5 min; tokenizer larger batch
(about 1 s per update at batch 256, 35 updates, plus compile when the compiled variant was faster) 2 to
5 min; in all about 35 min plus the encode: about 6 min on the subset path or up to 45 min for the whole
split, so 40 to 80 min.

Push it (with the Kaggle CLI logged in):

```sh
bash scripts/kaggle/pack_code.sh /tmp/ncm-trainer-code      # ncm-trainer.tgz, ncm-upstream.tgz, dataset-metadata.json
kaggle datasets version -p /tmp/ncm-trainer-code -m "speed options" # new version of <your-kaggle-user>/ncm-trainer-code
kaggle datasets status <your-kaggle-user>/ncm-trainer-code          # wait for "ready"
kaggle kernels push -p scripts/kaggle/benchmark
kaggle kernels status <your-kaggle-user>/ncm-benchmark
kaggle kernels output <your-kaggle-user>/ncm-benchmark -p /tmp/ncm-benchmark-output
```

`pack_code.sh` packs `src tests configs scripts licenses docs pyproject.toml README.md LICENSE NOTICE .python-version
cloud` into `ncm-trainer.tgz` and `vendor/ncm` (with its `.git`, so runs record the upstream commit) into
`ncm-upstream.tgz`, because a new dataset version replaces all of the dataset's files.

## Generator weight EMA (`train.ema`)

Added 2026-12-16. Upstream labels its released TinyStories generator "15k EMA" (README results table); our
runs so far exported the weights as the optimizer left them. `train.ema.enabled=true` keeps a running
average of the generator's weights beside the trained ones, so one run gives both and they can be compared.
It is off in every config, and with it off nothing changes (checked below). Code:
`src/ncm_train/weight_ema.py`.

```yaml
train:
  ema:
    enabled: false
    decay: 0.999      # GUESS 7
    warmup: true      # decay min(decay, (1 + n) / (10 + n)) at EMA update n; false = constant decay
    device: cpu       # cpu | model
```

**What is averaged.** The trainable floating-point parameters (all 195 parameter tensors of the
TinyStories generator, 88,605,707 values). Buffers (the attention mask, the RoPE tables, the head tables
copied from the codebooks) are not averaged: the export and the evaluation of the averaged weights use the
model's own buffers.

**When.** Once per update, after the optimizer step: `average += (1 - d) * (weights - average)`. Not per
micro-batch, so `train.batch_size`, the accumulation and the number of processes do not change it. With
several processes (torchrun) process 0 alone keeps the average; the weights are the same in all of them
after every update. An update whose optimizer step the FP16 gradient scaler skipped still counts as an EMA
update (the weights did not move, the average moves a little further towards them).

**Decay: 0.999, a guess.** Neither the paper nor upstream states one. Searched: the upstream checkout at the
pinned commit has no weight-EMA code and no decay for one (its only EMA is the quantizer's codebook EMA,
`decay: 0.95`); the released `generator.pt` holds `model` and `inference` (`level0_unigram`, `config`) and
nothing about an average. 0.999 averages over about the last 1,000 updates, a tenth of the short recipe.

**Warm-up (our choice, on by default).** The average starts as a copy of the initial weights. With a
constant 0.999 their share after n updates is 0.999^n: 74 % at 300, 37 % at 1,000, 13.5 % at 2,000, 5 % at
3,000, 0.7 % at 5,000. So the averaged weights would be scored as partly random at the first evaluations of
a 10,000-update run, and a smoke run of 300 updates would get nothing useful. With `warmup: true` update n
uses `min(decay, (1 + n) / (10 + n))`: the average follows about the last n / 9 updates, the initial
weights are below 1e-6 after 20 updates, and from update 8,990 on the decay is the constant 0.999. At the
end of a 10,000-update run both forms are averages over roughly the last 1,000 updates, with differently
shaped weights on the older ones; which is closer to what upstream did is not known. `warmup: false` gives
the constant form.

**Where (`device`).** `cpu` (default): the average lives in host memory, 354 MB for the TinyStories
generator, and takes no GPU memory; every update copies each parameter to the host and blends it in there,
one parameter at a time (the largest is 9.4 MB). `model`: the average lives on the model's device, 354 MB
more there, so not for a 12 GB card that is already full; no host copy per update.

**Checkpoints and resume.** With the EMA on, a checkpoint's `extra` holds `weight_ema` (the averaged
parameters and the number of EMA updates): the TinyStories generator's checkpoint grows from 1,065 MB to
1,420 MB. A resumed run restores it and ends with the same average as an uninterrupted run, bit for bit
(tested on CPU). A run has an EMA from its first update or never: resuming with `train.ema.enabled=true`
from a checkpoint without an EMA is refused (an EMA started mid-run would start from that checkpoint's
weights, not average the run), and so is resuming with it `false` from a checkpoint that holds one
(continuing would drop it; this catches a forgotten `train.ema.enabled=true` on the command line of a
resume). `ncm-train evaluate` does not train, so it follows the checkpoint instead: it scores both weights
when the checkpoint holds an EMA and the raw weights alone when it holds none, whatever `train.ema.enabled`
says, and prints a line when the config says otherwise. `decay`, `warmup` and `device` may change on resume;
the config decides and the resume prints the change.

**Evaluation.** With the EMA on, each `eval` record also has `valid_cross_entropy_ema` and
`valid_cross_entropy_ema_by_level`: the averaged weights on the same validation windows; the raw-weight keys
are unchanged. It is a second pass, so an evaluation takes twice as long. For that pass the averaged values
are copied into the model's parameters in place and the model's own weights are copied back afterwards
(also when the pass fails); meanwhile they wait in host memory (354 MB), nothing extra on the GPU. The
parameters stay the same objects, and no random number, optimizer state or other training state is touched:
a run that evaluates every update and one that never does end with the same weights, optimizer state and
average, bit for bit (tested).

**Export.** `ncm-train export --weights raw|ema`. Without the option: `ema` when the checkpoint holds one,
else `raw`. The choice is printed (`[export] generator weights: ema (decay 0.999 with warm-up, 10000
updates)`) and written into `generator.pt` as `inference.weights` (with `ema` also `inference.weights_ema`:
decay, warm-up, updates). `--weights ema` on a checkpoint without an EMA is refused before anything is
written. The `model` state dict has the same keys either way (the averaged parameters in place of the
trained ones, buffers as they are), so upstream's `generate.py` and `evaluate.py` load it as before; a test
loads an EMA export through upstream's own loader with `strict=True`. To compare both weights of one run,
export twice into two directories (the commands are under "Commands").

**On Modal.** `cloud/modal_app.py export` takes `--weights raw|ema` and passes it to `ncm-train export` (a
wrong value, or `--weights` without `--generator-run`, is refused before anything is deployed or spawned).
The estimates read `train.ema.enabled` from the loaded config, so pass it in `--overrides` as for training:
`train` then counts 1.42 GB per generator checkpoint instead of 1.07 (the measured 1,420 MB against 1,065 MB)
and 9.3 s per save instead of 7 (scaled with the file size: an assumption, not measured on Modal), and
`evaluate` prices two passes over the validation windows. The job itself follows the checkpoint, as
`ncm-train evaluate` does. The time of the EMA update is not in the estimate (not measured on a GPU). None of
this has run on Modal.

**What stays the same with it off.** Checked against commit bd393bc with the tiny models on CPU (tokenizer;
generator with and without `train.level_attention` and the chunked loss; 8 updates, a resume, 2 more;
evaluation every 2): every checkpoint's weights, optimizer state and first-level unigram, every logged loss
and evaluation, the exported `tokenizer.pt` (byte for byte), `config.yaml` (byte for byte) and the exported
generator's `model` and `level0_unigram` are identical. A baseline checkpoint resumed by both versions ends
identical too. What differs: a generator checkpoint's stored config has the `train.ema` block, and every
exported `generator.pt` has the `inference.weights` key (`raw`). The same comparison with the EMA **on**
shows that the trained weights, losses and raw-weight evaluations are also identical then: the EMA only
reads the weights.

**Measured (2026-12-16, Apple M5 CPU, FP32, torch's default 4 threads; no GPU).** TinyStories generator,
88.6M parameters, `configs/smoke/generator.yaml` with `device=cpu train.batch_size=1
train.global_batch_size=2`:

| | EMA off | EMA on (`device: cpu`) |
| --- | --- | --- |
| EMA update, per optimizer update | - | 10.3 ms median, 13.3 ms max (6 updates); 10.5 ms median over 20 updates in isolation, 11.4 ms with one thread |
| Host memory held by the average | - | 354 MB (88.6M x 4 bytes) |
| Peak resident memory of the run | 3,846 MiB | 4,121 MiB |
| Checkpoint file | 1,065 MB | 1,420 MB |
| Swap for the EMA evaluation (in and out) | - | 22 ms, plus 354 MB of host memory while it lasts |
| Evaluation of 2 windows | 0.29 s | 0.65 to 0.77 s (two passes) |
| Raw-weight validation cross-entropy at updates 3 and 6 | 7.3671, 7.3437 | 7.3671, 7.3437 |

Against the 4070's update of about 10 s (1,024 windows at 107 windows/s) 10 ms is 0.1 %.

**Not measured: the copy off a GPU.** On CUDA with `device: cpu` every update also copies the 354 MB of
parameters from the GPU to host memory (pageable, one parameter at a time), and the host CPU there is not
this one. Expected a few tenths of a second per update at most, not verified: no GPU was used for this
step. `ncm-train benchmark` times the EMA update as its own part (`weight ema`, synchronised), so
`--variant "ema: train.ema.enabled=true"` beside a plain variant measures it on the card, with the peak
memory of both. GPU memory with `device: cpu` should be unchanged (the average, the copies and the
evaluation's backup are all host tensors); that too is to be confirmed by that benchmark. The average is
kept in FP32 like the parameters, under BF16 or FP16 autocast as well.

## Memory

`train.batch_size` is the physical batch (of one process); `global_batch_size / batch_size` micro-batches
are accumulated per update (`global_batch_size / (batch_size x N)` with N processes, see "Several GPUs").

- Tokenizer: the quantizer builds float32 matrices of `batch x level length x codebook size` per level
  (one-hot and distances): 2 MB per window and matrix at TinyStories size. The paper's batch of 4,096
  is 8.6 GB per matrix, hence accumulation. `train.lean_quantizer` (see "Speed options") builds one
  such matrix at a time instead of several.
- Generator: upstream's training forward attends over all 641 positions with a mask. On MPS that costs
  about 1 GB per training window (FP32). The `batch_size: 32` in the paper configs spills into shared
  memory on a 12 GB card (see "Measured speeds"); use `--machine` instead of editing the configs.
- Evaluation and `check` use `eval.batch_size` / `--batch-size` (default 16, about 3 to 4 GB on MPS
  with the TinyStories generator). Encoding with the frozen tokenizer is always done in chunks that
  keep one distance matrix under 128 MB.
- Generator weight EMA (`train.ema`, off by default): with `device: cpu` 354 MB of host memory for the
  TinyStories generator and none on the GPU, 354 MB more of host memory during the EMA's evaluation pass,
  and 354 MB more per checkpoint file. With `device: model` the 354 MB are on the model's device instead.

## What was guessed

The paper does not state these. Each is a commented config value.

| # | Setting | Default | Config key |
| --- | --- | --- | --- |
| 1 | Corruption rate per conditioning level: the paper says "mean rate 0.50, linearly decreasing from coarse to fine" | line from 0.8 to 0.2 | `train.corruption.start`, `.end` |
| 2 | Loss weight exponent alpha (eq. 10); the paper finds 0..1 equal | 0 | `train.loss_alpha` |
| 3 | Learning-rate shape after warmup | tokenizer: constant at the peak (evidence below); generator: cosine to the floor (no evidence either way) | `train.lr.shape` |
| 3 | Commitment weight | 0.25 (upstream default) | `vqvae.vector_quantizer_config.commitment_cost` |
| 3 | Dead-code restart | off | `vqvae.vector_quantizer_config.restart_threshold` |
| 3 | K-means codebook init | off | `train.kmeans_init` |
| 4 | How 128-token windows are cut | one window per story from its start; tokenizer: short stories padded, pad not a loss target; generator: short stories left out (evidence below) | `data.window`, `train.ignore_pad_in_loss` |
| 5 | Weight initialisation | as upstream's constructors leave the model (evidence below) | `train.init` |
| 6 | Which parameters get weight decay | matrices and embeddings, not biases and norm gains; the released tokenizer shows decay acting on its embedding matrix (below) | `train.optimizer.decay_1d` |
| 7 | Generator weight EMA: upstream labels its released generator "15k EMA" and states no decay; the paper does not mention one | off; when on, decay 0.999 (no evidence; nothing in the upstream code or the released file), with a warm-up of our own (see "Generator weight EMA") | `train.ema.enabled`, `.decay`, `.warmup` |

Our own choices, also in the configs:

- **EMA with accumulation** (`train.ema_accumulation`). Upstream updates the codebook statistics on
  every training forward, so with accumulation they are updated `global/physical` times per update, on
  smaller batches. `power` (default) uses `decay^(physical/global)` per forward, so old statistics
  still fade by `decay` per update; `linear` is upstream's multi-GPU form `1 - (1 - decay) *
  physical/global`; `none` leaves the decay alone. The statistics are sums over a micro-batch, so they
  are `global/physical` times smaller than with one big batch; the codebook is their ratio and is not
  affected, but `restart_threshold` is on that scale.
- **Nested dropout with accumulation.** Upstream draws one cutoff per forward, so each micro-batch gets
  its own. Upstream's optional annealing of the dropout probability (`fine_drop.prob_start`,
  `anneal_steps`) counts forwards; we stretch `anneal_steps` by `global/physical`, so the config
  value means updates.
- **Quantizer in FP32** (`train.quantizer_fp32`, default on): inside autocast the quantizer's distances
  and EMA sums are computed in FP32.
- **Pad positions and the VQ loss.** With `train.ignore_pad_in_loss` pad positions are left out of
  the reconstruction cross-entropy and of the accuracy. The VQ loss and the codebook statistics are
  computed inside upstream's quantizer and still cover every position, pad included; masking them
  would mean editing upstream.
- **Sampling of windows**: uniform with replacement, not epochs.
- **First-level unigram** (`train.level0_unigram_windows`): the official one is counted over exactly
  65,536 windows (its nonzero entries are multiples of 1/65,536); ours uses 65,536 random training
  windows.
- Where the paper's formula and upstream's code differ, the code wins: the VQ loss is upstream's
  (summed over all levels, not only at the nested-dropout cutoff), and the generator loss is normalised
  over the predicted levels 2..K, because the first level is drawn from the unigram, not predicted.
- K-means init: upstream has `kmeans_init_level` but nothing that calls it; `train.kmeans_init` drives
  it level by level through the quantizer's own (underscore-named) resize helpers.

### How windows are cut (guess 4)

Both stages take **one window per story: its first 128 tokens**. They differ in what happens to the
4.6 % of stories shorter than that. The other window modes stay available.

**Tokenizer: short stories are padded, and pad is not a loss target**
(`short_stories: pad`, `train.ignore_pad_in_loss: true`).

- The released tokenizer saw the pad token as an input. 124 token ids never occur in the training
  stream; the embedding rows of 123 of them are untouched noise (standard deviation 0.86), the row of
  the pad token is trained (0.12).
- It never saw pad as a target. On 1,024 short validation stories padded to 128 tokens it recovers
  100.00 % of the text and 0 % of the pad positions, and its output row for pad looks like the rows
  of the never-used tokens.
- It recovers padded short stories better (100.00 %) than short stories whose window runs on into the
  next story (99.90 %).
- So pad positions are left out of the reconstruction cross-entropy, and out of the accuracy in
  evaluation and in `check`, which print how many positions they counted. `check` reads the config the
  way training does (stage defaults included) and follows its `train.ignore_pad_in_loss`. Pad
  positions are told from text by the pad token's id, so that id must not be the end-of-story id and
  must not occur in the token stream; the stream is scanned in full when it is opened with padding
  on, and refused if it holds the id. What the released training
  did with pad positions in the VQ loss is not known; here they are in, as upstream computes it.

**Generator: short stories are left out** (`short_stories: skip`). The first-level unigram is counted
on the same windows, so neither ever sees a padded window.

- 2,048 samples from the official model (temperature 1): all start with token 12, the newline every
  story starts with, so the windows start at story starts, not anywhere in the stream.
- None of the 2,048 has an end-of-story token before the last position. With short stories in the
  generator's training data about 94 would. 4 have it exactly at the last position, as stories of
  exactly 128 tokens do (0.4 % of the long stories).
- First-level codes of story openings have the probability mass under the official unigram that a
  sample from the unigram itself has (0.00074 against 0.00075); windows at random stream positions or
  consecutive chunks have 0.00029.

### Weight initialisation (guess 5)

`train.init: upstream` (default) leaves the weights as upstream's constructors make them; `normal`
applies N(0, 0.02) weights and zero biases to Linear and Embedding layers.

- Upstream defines the second scheme as `Transformer._init_weights` but never calls it: there is no
  `.apply(` in the repo. The generator's constructor only scales the residual projections
  (`c_proj.weight`); the VQ-VAE has no such method at all. So the released code builds both models
  with torch's defaults: Embedding N(0, 1), Linear uniform within 1/sqrt(fan_in).
- Tokenizer, strong evidence for `upstream`: the embedding rows of the 123 never-used tokens got no
  gradient, only weight decay. They are Gaussian with standard deviation 0.859 +- 0.003: N(0, 1)
  shrunk by decay. An N(0, 0.02) start would have left 0.017.
- Generator, weak evidence for `upstream`: no parameter is free of gradients, so there is no clean
  test. The level embedding `transformer.wle` has standard deviation 0.32 and is close to Gaussian;
  N(0, 1) shrunk by weight decay 0.1 would be 0.22 to 0.44, and a start at 0.02 would have had to grow
  sixteen-fold and still look like noise. Its rows are mildly correlated (0.2 to 0.3 between
  neighbouring levels), so part of it is learned. Linear weights cannot tell: at width 768 both
  schemes start at standard deviation 0.02. Biases are inconclusive.

### Learning-rate shape and weight decay (guesses 3 and 6)

The same untouched embedding rows say two more things.

- **Tokenizer learning rate: `constant` after warmup.** The rows shrank by exp(-weight decay x sum of
  learning rates) = 0.859, so weight decay x sum of learning rates = 0.152 +- 0.003. With the paper's
  decay of 0.01 that is a learning-rate sum of 15.2 +- 0.3. The peak held for all 30,000 updates
  gives 14.75; cosine or a line down to the floor gives 8.2. Caveat: this rests on the paper's
  weight decay of 0.01 and its 30,000 updates, and the paper also lists a floor of 5e-5, which a
  constant schedule does not use. `cosine` and `linear` stay as options.
- **Generator learning rate: `cosine`**, unchanged: no parameter of the generator is free of
  gradients, so there is no such test, and no evidence either way.
- **Weight decay acts on embeddings.** The rows did shrink, so the embedding matrix was in the decayed
  group, as with `decay_1d: false` (matrices and embeddings decayed, biases and norm gains not).
  Whether the 1-D parameters were decayed cannot be read off the weights.

## Official checkpoint, measured with `ncm-train check`

`uv run ncm-train check --checkpoint-dir <official> --config configs/tinystories/tokenizer.yaml`, FP32 on MPS.

Tokenizer, on **all 27,631 validation stories from their start, short ones padded** (the tokenizer's
window set): 3,522,947 text positions counted, 13,821 pad positions left out.

- Reconstruction accuracy, full hierarchy: **99.9954 %** (paper: 99.98 %). Cumulative by level:
  10.08, 15.95, 28.86, 43.78, 66.32, 80.26, 90.07, 96.84, 98.61, 99.32, 99.61, 100.00 %.
- On the **26,341 validation stories of at least 128 tokens** only (nothing padded; the generator's
  window set) the same number is **99.9952 %**: padding the short stories makes no real difference.
- Codebook entries used at least once, mean over levels: **97.32 %** on all windows (97.20 % on the
  full windows only). This number grows with the number of windows: 82.5 % on 2,048, **89.2 %** on
  4,096, 93.8 % on 8,192 full windows. The paper's 90.12 % matches about 4,096 held-out windows. Every
  entry was hit during training (the counters stored in the checkpoint are all set).

Generator, on the **first 2,048 validation stories of at least 128 tokens** (the generator's window
set), clean conditioning:

- Validation cross-entropy: **1.024** over all positions; levels 2..12: 7.47, 4.76, 3.40, 2.18, 1.32,
  0.84, 0.25, 0.66, 0.88, 0.99, 0.14.

## Check 1 result (2026-12-13)

Our generator trained on the **official** compressor, with `configs/tinystories/generator_ablation.yaml` (the
paper's short recipe: 10,000 updates x 1,024 windows) on one Modal H100 80 GB (`--machine h100`: batch 64, BF16,
compile). The numbers come from the run's `metrics.jsonl` and from upstream's `evaluate.py` and merge script on
the export.

Time and speed: about 6.5 hours of training at about 440 windows/s (0.43 to 0.44 updates/s). The run was
interrupted once at update 2,400 and resumed from the checkpoint at 2,000.

Training loss by update: 500: 4.74, 1,000: 3.28, 2,000: 2.75, 5,000: 2.37, 10,000: 2.21.

Gen. PPL (upstream `evaluate.py`, GPT-2 large, 5 seeds x 256 unconditional samples, the same evaluation for both):

| | Gen. PPL | Entropy |
| --- | --- | --- |
| Our generator on the official compressor | **18.85 +- 0.41** | 3.974 |
| Released checkpoint (upstream labels it 15k EMA) | 15.10 +- 0.38 | 3.971 |

Equal entropy means our samples do not repeat themselves more than the released model's. Generator size:
89.02M values in the exported `generator.pt` state dict (parameters and buffers).

## Check 2 result (2026-12-14)

Our compressor, trained with `configs/tinystories/tokenizer.yaml` (paper Table 5: 30,000 updates x 4,096
windows) on one RTX 4070 12 GB under WSL2 (`--machine rtx4070-wsl train.lean_quantizer=true`, batch 256 x 16
accumulated micro-batches, BF16 with the quantizer in FP32, compile). Code at commit b93bd9b. The numbers below
come from the run's own log and from `ncm-train check` on its export; the logs stay on the training machine.

Time and speed: about 18.7 hours of wall time from start to finish (late 2026-12-13 to 2026-12-14, UTC), at
1,770 to 1,870 windows/s. The benchmark of commit b93bd9b on the same GPU (batch 256, compile, lean quantizer)
measured 1,845 windows/s, up from 1,416 before that commit (+30 %, peak 5.6 GB, grads ok).

On **all 26,341 validation stories of at least 128 tokens** (the generator's window set), the same windows as
the official checkpoint above:

| | Ours | Official |
| --- | --- | --- |
| Reconstruction accuracy, full hierarchy | **99.9810 %** | 99.9952 % |
| Codebook entries used, mean over levels | **94.45 %** | 97.20 % |
| Code perplexity as a share of the codebook ("spread"), mean over levels | 51.3 % | 48.3 % |
| Codebook use at level 1 (one code per window) | 50.0 % | 77.0 % |
| Codebook entries hit during training (checkpoint counters) | 100 % | 100 % |

The paper reports 99.98 % reconstruction and 90.12 % codebook use (which matches about 4,096 windows, see above).

During the run (`eval` records, 2,048 validation windows): the final evaluation at update 30,000 gave 99.9847 %
reconstruction and 83.27 % codebook use (fewer windows, so lower use; see above). Reconstruction dipped twice,
to 99.707 % at update 15,000 and to 99.921 % at update 29,000, and recovered both times.

## Check 3 result (2026-12-16)

Our generator trained on **our** compressor (the check 2 export), with
`configs/tinystories/generator_ablation.yaml` (the paper's short recipe: 10,000 updates x 1,024 windows, the
same recipe as check 1) on one RTX 4070 12 GB under WSL2 (`--machine rtx4070-wsl train.level_attention=true`,
batch 32 x 32 accumulated micro-batches, BF16, compile, codes encoded once with `encode-codes`). Code at commit
8d62e0c. The numbers come from the run's `metrics.jsonl` and from upstream's `evaluate.py` and merge script on
the export.

Time and speed: 27.3 hours of training (`elapsed_s` 98,282) at 103 to 108 windows/s. The run stopped once on a
deadline at update 4,981 and resumed from that checkpoint about 13 hours later; resume is exact.

Validation cross-entropy (2,048 windows) by update: 1,000: 2.64, 2,000: 2.16, 3,000: 1.98, 4,000: 1.87,
5,000: 1.79, 6,000: 1.73, 7,000: 1.69, 8,000: 1.66, 9,000: 1.64, 10,000: 1.63.
Training loss by update: 500: 5.45, 1,000: 4.05, 2,000: 3.49, 5,000: 3.01, 10,000: 2.82. Losses on different
compressors are not comparable (different codes), so these are not set against check 1's.

Gen. PPL (upstream `evaluate.py`, GPT-2 large, 5 seeds x 256 unconditional samples):

| | Gen. PPL | Entropy |
| --- | --- | --- |
| Check 3, update 4,981 (mid-run) | 25.01 +- 0.89 | 3.967 |
| **Check 3, update 10,000** | **21.95 +- 0.44** | 3.968 |
| Check 1 (same recipe, official compressor) | 18.85 +- 0.41 | 3.974 |
| Released checkpoint (upstream labels it 15k EMA) | 15.10 +- 0.38 | 3.971 |

Per seed at update 10,000: 21.94, 21.68, 21.54, 22.68, 21.92. Only the compressor differs from check 1, so it
accounts for about 3.1 of Gen. PPL. Reconstruction is close to the official compressor's (check 2), so the codes
are not lossy but harder to learn. One difference that stands out in check 2 is codebook use at level 1 (one
code per window): 50.0 % against 77.0 %. Not yet tested as the cause. Our generator also has no weight EMA,
which the released checkpoint uses.

## Smoke runs on a Mac (M5, MPS, FP32)

`configs/smoke/*.yaml`, real architecture and data, 300 updates each. These runs were made before the
tokenizer defaults changed: the tokenizer run left short stories out and used the cosine schedule. They
have not been repeated with padding and the constant schedule.

| Run | Batch | Loss, first -> last update | Speed | Peak memory |
| --- | --- | --- | --- | --- |
| tokenizer | 32 x 2 | 10.58 -> 4.24 | 2.0 updates/s, 128 windows/s, 16.3k tokens/s | 3.8 GB |
| generator | 2 x 2 | 7.57 -> 6.73 | 1.03 updates/s, 4 windows/s, 2.6k codes/s | 5.1 GB |

Upstream `generate.py --config configs/generation/tinystories.yaml --checkpoint-dir <export>` runs on
the exported result. The text is poor, as expected after 300 updates.

In the first 200 or so tokenizer updates almost all codes are unused (validation utilization 0.2 %).
Likely cause, from reading upstream's EMA code (not verified): the statistics of unused codes decay,
after about 225 updates at decay 0.95 they fall below `epsilon`, and the codes then shrink towards the
origin, where they get picked up again. Utilization then rises
(9 % at 300 updates, 16 % at 600, measured on 512 windows), and so does reconstruction (63 % at 300,
88 % at 600).

## Several GPUs

Training runs data-parallel on the GPUs of one machine, one process per GPU, started by `torchrun`:

```sh
torchrun --standalone --nproc_per_node=2 -m ncm_train.cli tokenizer \
  --config configs/tinystories/tokenizer.yaml --machine t4
```

Without `torchrun` (or with one process) nothing changes. Each process takes the GPU of its `LOCAL_RANK`
(NCCL); on the CPU the processes talk over gloo, which is what the tests use. MPS has no backend for
several processes and is refused. Only `tokenizer` and `generator` run as several processes; `evaluate`,
`export`, `check`, `encode-codes` and `benchmark` refuse to (they run in one process, as before).
`ncm_train/distributed.py` holds the pieces.

### How the batch is split

`train.batch_size` is the batch of one process. With N processes a micro-batch is `train.batch_size x N`
windows and an update is `global_batch_size / (train.batch_size x N)` micro-batches; a global batch that
does not split that way is refused before any process starts (every process stops with the same error).
Micro-batch m of update s is the `train.batch_size x N` windows that one process with that batch draws for
(seed, s, m), and process r takes rows `r x batch_size` to `(r + 1) x batch_size - 1` of them. So a run on
N GPUs with `train.batch_size` b trains on the same windows, in the same micro-batches, as a run on one
GPU with `train.batch_size` b x N. On Kaggle's two T4s with `--machine t4` that is 64 windows per GPU for
the tokenizer (micro-batch 128, 32 per update of 4,096) and 16 per GPU for the generator (micro-batch 32,
64 per update of 2,048).

### What equals one GPU with the whole micro-batch

- **Gradients.** Every process runs forward and backward on its windows for every micro-batch; once per
  update, after the last micro-batch's backward, the gradients are summed over the processes (in buckets
  of 64 MB) and divided by N. Every micro-batch loss is a mean over its windows, so the mean over the
  processes is the loss of the whole micro-batch and the averaged gradient is one GPU's gradient. The
  tokenizer's cross-entropy is a mean over the positions that are not padding, which the processes hold
  different numbers of: each process takes its sum times N over the count of all processes (one small
  all-reduce per micro-batch). The VQ loss and the generator's loss are means over equally many
  elements in every process already.
  Why not `DistributedDataParallel`: with these global batches an update is 32 to 64 micro-batches per GPU,
  and DDP overlaps its communication only with the last micro-batch's backward (`no_sync` before it), so it
  would save at most one all-reduce per update against one micro-batch (the generator's 340 MB of FP32
  gradients over PCIe: roughly 50 to 100 ms against an update of about a minute on two T4s). In return
  the manual sum keeps `torch.compile` as it is for one GPU (no DDP graph splitting, no `no_sync` under
  compile), leaves the buffers alone (DDP would broadcast process 0's codebook hit flags over the
  others' every forward) and needs no unused-parameter detection.
- **Clipping and the FP16 gradient scaler** work on the averaged gradients, which are the same in every
  process, so the norm, the clipping and the scaler's skip decision are the same everywhere. A NaN loss in
  any process stops every process (the micro-batch losses are averaged before the check).
- **Codebook EMA.** Upstream's quantizer (and the lean one, `train.lean_quantizer`) sums the EMA counts
  and sums over the processes in every training forward (`dist.all_reduce`), so every process applies the
  statistics of the whole micro-batch and all hold the same codebooks. The decay: with A micro-batches
  per update, one GPU runs per forward m on micro-batch M_m
  `n <- d_f n + (1 - d_f) count(M_m)`, `w <- d_f w + (1 - d_f) sum(M_m)`, with `d_f = decay^(1/A)`
  (`train.ema_accumulation: power`; `linear` and `none` likewise). With N processes A is the same
  (`global / (b x N)` per process = `global / (b x N)` for one GPU with batch b x N), process r holds
  M_m^r, and `sum_r count(M_m^r) = count(M_m)` (exactly: whole numbers) and
  `sum_r sum(M_m^r) = sum(M_m)` (up to the order of the sum). So one forward of all processes is one EMA
  step on the whole micro-batch with the same `d_f`, and the codebooks are one GPU's. Upstream's
  `ema_scale_by_world_size` (decay `1 - (1 - d_f)/N` on top) would count that shared step as N steps and
  make the codebooks forget N times more slowly; with several processes it is refused.
- **Dead-code restarts** draw their rows from the whole micro-batch: `randint(0, rows of the whole
  micro-batch)` as one GPU draws it (process 0's draw), the row is taken from the process that holds it
  and handed to the others by a sum in which they add zeros. The dead codes are the same everywhere
  (their counts are).
- **Nested dropout** decides once per forward (and picks its level) from torch's CPU generator, which
  every process seeds from (seed, update) as one GPU does. On CUDA nothing else draws from the CPU
  generator during training, so all processes take the same decision as each other and as one GPU: a
  forward split over the processes is one forward of the whole micro-batch with one decision. The annealing
  counter counts forwards, which are the same in number.
- **Corruption** of the generator's conditioning is drawn for the whole micro-batch (from its own
  generator, seeded by seed, update and micro-batch); each process takes its rows.
- **Codebook hit flags** (the training utilisation in the checkpoint) are the union over the processes at
  every checkpoint.
- **Evaluation** runs in process 0 alone, on the whole validation set, as one GPU evaluates; the other
  processes wait at a barrier (collectives wait up to 60 minutes).
- **One machine only:** a launch whose `LOCAL_WORLD_SIZE` differs from `WORLD_SIZE` is refused.
- **Files and console:** process 0 alone writes checkpoints, `metrics.jsonl` and `evals.jsonl` and prints;
  the others print nothing but errors. Every process loads the same checkpoint on resume, and decisions
  taken on a clock (a timed checkpoint, the time limit, the deadline) are process 0's. A checkpoint records
  `world_size`. A run resumes with another number of processes; with the same micro-batch
  (`train.batch_size x N`) it continues on the same windows and micro-batches (with dropout on, the dropout
  masks and restart draws differ), otherwise the warning about a changed physical batch applies.

### What differs, and by how much

- **Order of floating-point sums** (gradients, EMA sums, losses). In the CPU tests (two processes against
  one, six updates, FP32) weights and EMA buffers differ by at most 4e-6 (absolute) and the logged losses
  by at most 1e-7 (relative); the tests allow 2e-4 relative and 2e-5 absolute. Every process holds the same
  weights, buffers and optimizer state, bit for bit.
- **Dropout masks.** Each process draws the masks of its own windows, so with dropout on (the configs: 0.3
  in the tokenizer, 0.1 in the generator) the masks are another draw from the same distribution than one
  GPU's. On CUDA process 0 keeps one GPU's seeds and every other process seeds its GPU generator apart
  (`seed_process_device`), so the processes' masks are independent of each other. On the CPU all draws
  share one generator and the processes repeat each other's masks: CPU processes are for the tests, which
  train with dropout off. The dead-code restart rows are drawn on the GPU generator after the masks, so
  with dropout on they are another draw too.
- **The lean quantizer on CUDA** adds with atomics, as on one GPU (see "Lean quantizer").
- **Speed:** not measured on GPUs yet. The communication per update is one sum of the gradients, a few
  scalars, and per forward the codebook statistics of every level (the tokenizer: 12 levels of 4,096 x
  385 floats, about 75 MB per forward, under 10 % of a T4 forward at batch 64 if PCIe gives 5 GB/s; an
  estimate, not measured).

### Kaggle, two T4s

`scripts/kaggle/train/train_kernel.py` (kernel `<your-kaggle-user>/ncm-train-t4x2`, T4, internet on,
datasets `<your-kaggle-user>/ncm-tinystories` and `<your-kaggle-user>/ncm-trainer-code`) trains one session
of a run on every GPU of the session. Its settings sit at the top of the file: `STAGE`, `CONFIG`,
`RUN_NAME`, `MACHINE` (t4), `OVERRIDES`, `TOKENIZER` (generator: the official one, or a path),
`REQUIRE_PREVIOUS`, `SESSION_HOURS` (12) and `MARGIN_MINUTES` (45). A session unpacks the code into `/tmp`,
copies an earlier session's `runs/<RUN_NAME>` from its inputs to `/kaggle/working/runs/<RUN_NAME>` (the
attached copy with the newest checkpoint), runs `torchrun --standalone --nproc_per_node=<GPUs> -m
ncm_train.cli <STAGE> --resume` with `train.deadline_unix` at the session's start plus 12 hours less the
margin (wall clock, so the set-up counts), and writes `/kaggle/working/session.json`. Training stops after the first update past the
limit with a checkpoint (and the evaluation due on that update), so the kernel ends before Kaggle stops it.
The kernel exits normally when training fails too, so the checkpoints written before the failure are kept;
the exit code is in `session.json`.

`/kaggle/working` survives a session only as the kernel's output. A new session sees it once that output
is attached as input:

1. Code: `bash scripts/kaggle/pack_code.sh /tmp/ncm-trainer-code`, `kaggle datasets version -p
   /tmp/ncm-trainer-code -m "..."`, wait for `kaggle datasets status <your-kaggle-user>/ncm-trainer-code` to
   say ready (as for the benchmark).
2. First session: set the settings, `kaggle kernels push -p scripts/kaggle/train`.
3. When `kaggle kernels status <your-kaggle-user>/ncm-train-t4x2` says complete: add the kernel itself to
   its inputs, `"kernel_sources": ["<your-kaggle-user>/ncm-train-t4x2"]` in `kernel-metadata.json` (the
   newest version's output is attached under `/kaggle/input`), set `REQUIRE_PREVIOUS = True` (a session
   that finds no earlier run then stops instead of starting the run again) and push again. Repeat for
   every session; the settings must stay the same, apart from `OVERRIDES` that the resume accepts.
4. If Kaggle does not accept a kernel's own output as its input (not tried yet): `kaggle kernels output
   <your-kaggle-user>/ncm-train-t4x2 -p /tmp/ncm-state`, upload that folder as a dataset (e.g.
   `<your-kaggle-user>/ncm-train-state`, a new version per session) and list it in `dataset_sources`
   instead. The kernel looks for `runs/<RUN_NAME>` in every input either way.
5. At the end, `kaggle kernels output ...` gives the run directory for `ncm-train export` here.

Kaggle gives 30 GPU hours a week, so about two and a half sessions. `NCCL_P2P = False` (the default) sets
`NCCL_P2P_DISABLE=1`: peer-to-peer copies between the two T4s have been reported to hang on Kaggle (not
checked here); the gradients are summed once per update, so going through host memory costs little.
Untested: nothing of this has run on Kaggle or on any GPU yet.

## Running on Modal

`cloud/modal_app.py` runs the same commands on one Modal GPU (modal.com, billed per second). The jobs run
on a **deployed** app, `ncm-jobs`, and are started with `spawn`: the local command checks, prints the
estimate, starts the job and exits. From then on the job does not depend on this machine: closing the
terminal, sleeping or turning off the Mac, or losing the connection does not touch it. (The earlier
`modal run --detach` launch did not protect the job: a call made by a local entrypoint can be cancelled
when that client stalls or loses its connection, which ended an H100 run after 2.5 h.) `modal` is in the
optional `cloud` dependency group; nothing in `src/ncm_train` imports it.

Volumes: `ncm-tinystories` holds the data and the official tokenizer (`tinystories/...`); training jobs
mount it read-only as `data/`, so the configs' `data/tinystories/...` paths work unchanged, and the
official tokenizer is `data/tinystories/official_tokenizer.pt`. `ncm-runs` holds `runs/` and
`artifacts/`: run directories, checkpoints, metrics, logs, call records, exports. Run directories and
export directories must therefore be relative paths under `runs/` and `artifacts/`.

The image is Debian slim with Python 3.12 and the exact versions of `uv.lock` (torch 2.15.0), upstream
cloned at the pinned commit by `scripts/setup.sh` during the image build, and `src/`, `configs/` from
this checkout (uploaded with each deployment, so editing them does not rebuild the image).

**One-time setup** (from the repo root):

```sh
uv sync --group cloud                    # modal in the project environment
uv run --group cloud modal token new     # only if this machine is not logged in yet
uv run --group cloud python cloud/modal_app.py fetch_data   # CPU job; fills ncm-tinystories, checks sizes
```

Every command below runs from the repo root as `uv run --group cloud python cloud/modal_app.py <command>`
(they read the config locally first, so they need this project's environment; `--help` after a command
lists its options).

**The deployed app.** Every command that starts a job deploys `ncm-jobs` first when needed, and says
so: the deployment is tagged with a fingerprint of the code that goes into it (`cloud/`, `src/`,
`configs/`, `scripts/setup.sh`, `uv.lock`, `pyproject.toml`); when the deployed tag matches this
checkout it prints `Deployed app ncm-jobs is current` and does not deploy, otherwise it deploys (a few
seconds; the image is rebuilt only when `uv.lock` or `setup.sh` changed). `deploy` does only that
(`--force` to deploy anyway); `modal deploy cloud/modal_app.py` works too but leaves the deployment
untagged, so the next job command deploys once more. A deployment is rolling: a job already running
keeps the code it started with. The deployed functions keep no warm containers (`min_containers` 0,
idle containers stop after 2 s), have no schedule and no retries (`retries=0`: a retry would repeat a
failure at full GPU price; a run is continued by hand from its newest checkpoint), so the deployed app
costs nothing while no job runs. It is called `ncm-jobs`, not `ncm-train`, so it does not mix with the
earlier one-off `ncm-train` apps in `modal app list`. To remove it:

```sh
modal app stop ncm-jobs        # stops the deployment; the volumes and their runs stay
```

**Start, follow, cancel.**

```sh
uv run --group cloud python cloud/modal_app.py train --stage generator \
    --config configs/tinystories/generator_ablation.yaml --gpu H100 --max-hours 7.5        # read the estimate
uv run --group cloud python cloud/modal_app.py train --stage generator \
    --config configs/tinystories/generator_ablation.yaml --gpu H100 --max-hours 7.5 --yes  # deploy, spawn, exit
uv run --group cloud python cloud/modal_app.py status --run-dir runs/tinystories/generator_ablation
uv run --group cloud python cloud/modal_app.py logs --call-id fc-... --follow
uv run --group cloud python cloud/modal_app.py cancel --call-id fc-... --run-dir runs/tinystories/generator_ablation
```

`train --yes` prints the call id (`fc-...`), the links to the call and the app, and the three commands
above with the right ids, then exits. It also writes a small record next to the run on `ncm-runs`:
`<run>/modal-calls/<call id>.json` (call id, function, start time, GPU, max hours, timeout, the
arguments, the command that continues the run and its deadline, see below). Before it deploys and
spawns it writes a pending record, `<run>/modal-calls/pending-<host>-<pid>-<ms>.json` (host, process,
start time, deadline), and writes the call id into it the moment the spawn returns. The pending record is
deleted only when the launch stopped before the spawn request (deploy failed, refused); after a failed or
interrupted spawn it stays, because the request may have reached Modal. Training and evaluation jobs
write `<call id>.started.json` when their container starts and `<call id>.result.json` when they end by
themselves; a training job writes its console output to
`<run>/logs/train-<time>-<call id>.log`.

- `status --run-dir <run>` lists the run's recorded calls and pending launches, newest first, each as
  running, starting (a pending launch without a call id), finished, stopped (on time, with a
  checkpoint), failed, cancelled, timed out (Modal's timeout ended it), unknown (Modal gave no answer:
  it may be running; or it ended and Modal no longer keeps its result) or over (past its deadline, not
  asked any more), with the run's outcome (`finished at update N of M`, `stopped on time ...`), the
  newest checkpoint on `ncm-runs`, and what to run next: `logs` and `cancel` for the newest busy call,
  and, from the newest training call (an evaluation after it does not hide it), the command that
  continues the run when it stopped, timed out, was cancelled, is over or failed (read its log first). `status --call-id fc-...` shows
  one call, also one without a record (`export`, `check`, `fetch_data`).
- `logs --call-id fc-...` prints the last `--lines` (40, at least 1) lines of the job's output from
  Modal; `--follow` prints all of it and follows it until the job ends (Ctrl-C stops following, not the
  job). `--run-dir <run>` without `--call-id` takes the run's newest training call. `--run-dir <run>
  --from-volume` prints the training log on `ncm-runs` instead (committed with every checkpoint, so up
  to 5 minutes behind; still there when Modal no longer keeps the output); without a recorded training
  call it takes the newest `logs/train-*.log`. When Modal has no output (or fails) and `--run-dir` is
  given, `logs` falls back to that file.
- `cancel --call-id fc-... --run-dir <run>` stops the job's container at once (no further GPU time) and
  notes the cancel in the call's record (or in the pending record that holds its call id). What remains
  is the newest checkpoint, committed when it was saved, so at most 5 minutes of training are lost.
  `cancel --run-dir <run>` cancels the run's busy training call, else its busy evaluation; when more than
  one of them may be running it lists them and asks for `--call-id`. When Modal gives no answer about the call,
  the cancel is sent all the same.

**No two training jobs on one run.** A job can never outlive its timeout, which Modal counts from the
container's start. Each job writes `<call id>.started.json` with that start and commits it before it does
anything else; from then on its launch's deadline is that start plus the job's timeout plus 15 minutes
(the last commit). Until that file exists the deadline is the spawn plus 6 hours of waiting for a GPU
plus the timeout plus 15 minutes; a call still not seen to start after that is asked once more and stays
busy while Modal says it is waiting, and counts as over when Modal says it ended or gives no answer. A
pending launch without a call id counts from before its deploy (60 more minutes for the longest deploy).
A run is busy while one of its training launches is before its deadline and has not positively ended:
no result file, and Modal has not returned a result or an exception for the call. Only exceptions known
to come from the call's stored result count as an end; any other error of the request (network, login,
an unknown id, a dropped stream) is "no answer", and the launch stays busy until its deadline, never
longer. Past its deadline a started launch is over and Modal is not asked about it any more. `train`
checks this before the estimate and again right before the spawn (after the deploy), and names the
blocking call or pending launch, how long until its deadline, and the `cancel` command. Of two launches
at once, the one that began first goes on. A pending launch without a call id (its process died or was
interrupted during the spawn) blocks the run until its deadline: if a job did start for it, find it with
`modal app list` and the dashboard and stop it there. Launches are meant to come from one checkout at a
time: another machine that deploys different code between this machine's check and its spawn is not
detected. `evaluate` may run while a training job of the run runs (it only reads checkpoints, and then
scores a milestone: the newest by default, a timed checkpoint is refused because the training job may
prune it first), but not beside another evaluation of the run. (A job started with the earlier `modal
run` launch has no record, so it is not seen.)

**The cost guard.** `train` reads the config (with the machine settings of the GPU) and the newest
checkpoint on `ncm-runs`, then prints the GPU, the updates still to do, the speed it assumes (from
"Measured speeds", or marked as a guess), the hourly rate it assumes, the checkpoint saves, the storage
the milestone checkpoints will take on `ncm-runs` (count, GB and monthly cost), the expected
duration and cost, and the maximum cost (`--max-hours` x rate). It deploys and starts nothing unless
`--max-hours` is given and `--yes` is passed: run without `--yes` first, read the estimate, then run the
same command with `--yes`. The Modal timeout of the job is `--max-hours` (Modal allows 24 h at most). The
rates are one table in `cloud/modal_plan.py`; they are estimates, check them against modal.com/pricing
(or `modal billing rates`). `evaluate` and `check` have the same guard; `export` is a short CPU job
(cents). A job must leave room for its start-up (5 minutes assumed) and one update before its deadline; a
shorter `--max-hours` is refused with the minimum to use.

**Checkpoints every 5 minutes.** Modal training jobs pass `checkpoint.every_minutes=5` (a constant in
`cloud/modal_plan.py`; an override of it is refused), on top of the config's `checkpoint.every_steps`,
and `checkpoint.keep_milestones=true`: every checkpoint at a multiple of `checkpoint.every_steps` (1,000)
stays, and `checkpoint.keep` (2) prunes only the other ones (the timed saves and the save at the
deadline), so the timed saves never delete a milestone. A checkpoint is about 1.07 GB for the generator
and 0.36 GB for the tokenizer: the short generator recipe leaves 10 milestones (about 10.6 GB, about
$0.95 a month on `ncm-runs` at $0.09 per GiB), the tokenizer recipe 30 (about 10.9 GB, about $0.98 a
month); remove the ones not needed with `modal volume rm`. `ncm-runs` is committed after every save. A save plus the commit measured about 5-7 s for the 88M generator: about 2 %
of the run time, against at most 5 minutes of GPU time lost when a job is cancelled, crashes or loses its
container. The estimate includes the saves (7 s each: the timed ones and the final save of every
job). A generator run with a weight EMA (`train.ema.enabled=true` in `--overrides`) is estimated with
1.42 GB per checkpoint and 9.3 s per save (see "Generator weight EMA", "On Modal"). Local runs keep their
configs' values (30 minutes).

**Phase 1's two checks on H100** (expected with the measured speeds and $4.61/h assumed: H100 plus the
CPU and memory a job reserves):

```sh
# 1. tokenizer, paper recipe (30,000 x 4,096): expected 9.6 h, ~$44; max 10.5 h = $48
uv run --group cloud python cloud/modal_app.py train --stage tokenizer \
    --config configs/tinystories/tokenizer.yaml --gpu H100 --max-hours 10.5          # read the estimate
uv run --group cloud python cloud/modal_app.py train --stage tokenizer \
    --config configs/tinystories/tokenizer.yaml --gpu H100 --max-hours 10.5 --yes
uv run --group cloud python cloud/modal_app.py status --run-dir runs/tinystories/tokenizer   # until finished
uv run --group cloud python cloud/modal_app.py evaluate \
    --config configs/tinystories/tokenizer.yaml --gpu H100 --max-hours 0.25 --yes   # the final checkpoint
uv run --group cloud python cloud/modal_app.py export \
    --out artifacts/tinystories-ours --tokenizer-run runs/tinystories/tokenizer

# 2. generator, short recipe (10,000 x 1,024) on that tokenizer: expected 6.8 h, ~$31; max 7.5 h = $35
uv run --group cloud python cloud/modal_app.py train --stage generator \
    --config configs/tinystories/generator_ablation.yaml --gpu H100 --max-hours 7.5 --yes
uv run --group cloud python cloud/modal_app.py evaluate \
    --config configs/tinystories/generator_ablation.yaml --gpu H100 --max-hours 0.25 --yes
uv run --group cloud python cloud/modal_app.py export \
    --out artifacts/tinystories-ours --generator-run runs/tinystories/generator_ablation
uv run --group cloud python cloud/modal_app.py check --checkpoint-dir artifacts/tinystories-ours \
    --config configs/tinystories/generator.yaml --gpu T4 --max-hours 1 --generator-windows 2048 --yes
```

Each of these starts its job and returns; wait for `status` to report it finished before the next step
that needs its result (`evaluate`, `export` and `check` print their call id; `status --call-id` follows
them). Together that is about 16.5 H100 hours, about $76 at the rates assumed: more than the $30 of
monthly free credits.

**What a training job does.** It resumes by itself when the run directory on `ncm-runs` already holds a
checkpoint (`--resume` is added), applies the GPU's machine settings (`--machine` to choose others,
`--machine none` for none; a machine file of your own must lie under `configs/machines/`), and sets
`train.deadline_unix` to the job's start plus its timeout less a margin, so the trainer writes its
checkpoint and stops before Modal would kill it. The deadline is wall-clock time, so start-up (imports,
data, model build, first-level unigram) counts against it. The margin is 10 minutes, or 5 % of the job up
to 30 minutes, plus one update; it covers one update (the one running when the deadline passes), the
final checkpoint save and the commit of `ncm-runs`, nothing else. A `train.deadline_unix` of your own in
`--overrides` is kept when it is earlier, and refused (on this machine, and again in the job against its
real start) when it is in the past or less than the margin ahead.

**Modal training jobs do not evaluate.** `train` always passes `eval.every_steps=0`, says so in its
printed plan, and refuses an `eval.every_steps` override. An evaluation inside a job could run past the
deadline and cost the final checkpoint. Score checkpoints with `evaluate` instead: it runs `ncm-train
evaluate` on one checkpoint of the run on `ncm-runs` (the newest unless `--step N`) with the run's config,
on the GPU you choose, priced by the guard (expected cost from the eval windows and the measured speeds),
and appends the `eval` record to the run's `evals.jsonl` on the volume (not `metrics.jsonl`: a training
job of the run may be writing that file at the same time). A step that already has an `eval` record in
either file is refused (the message names the file) before any job starts. The milestone checkpoints
and the newest `checkpoint.keep` others exist to be scored; while a training job of the run runs, only
milestones are scored (the newest by default; a timed `--step` is refused, the training job may prune it
first). Local runs (Mac, a desktop GPU, Kaggle) evaluate as their
config says.

It commits `ncm-runs` after every checkpoint and at the end, writes its console output to
`runs/<run>/logs/train-<time>-<call id>.log`, and ends with one of: finished, already finished, stopped
on time, failed (`status` shows it). A run that is already finished is reported locally and starts no
job. Extra config overrides go in `--overrides "key=value key=value"`; write paths in them with forward
slashes (backslashes are refused, also on Windows).

**Runs longer than one job.** Modal stops a job after 24 h at most. A longer run (the full generator
recipe on an H100 is about 66 h) is continued by running `train` again with the same arguments: it
resumes from the newest checkpoint. The estimate says how many jobs a run needs. When a job stopped on
time (or timed out, or was cancelled), `status` prints the command to run next; a job that stopped on
time also writes it at the end of its log (`<run>/logs/train-<time>-<call id>.log`, before its last
commit). It is the same `train` command with `--yes`, quoted for a POSIX shell, without a
`train.deadline_unix` override (which was for that job only); it spawns a new job on the deployed app
like the first one.
Jobs are not chained automatically. If Modal preempts a job and restarts it, it resumes from the newest
committed checkpoint too.

**Results to this machine.** `download` copies a run's metrics and logs (not its checkpoints) to
`runs/modal/...` and an export (with `check.json`) to `artifacts/modal/...`, both git-ignored. It does
not replace local files: when any of them is already there it stops before copying anything; pass
`--overwrite` to replace them (or `--dest` for another folder under `runs/` or `artifacts/`).

```sh
uv run --group cloud python cloud/modal_app.py download \
    --run runs/tinystories/generator_ablation --export artifacts/tinystories-ours
```

The export's `generation.yaml` names its directory inside the container; pass `--checkpoint-dir` to
upstream `generate.py` (see Export above). Downloading costs network egress ($0.04 per GiB) and
`ncm-runs` costs storage ($0.09 per GiB and month); remove what is no longer needed with
`modal volume rm -r ncm-runs <path>`.

**Nothing left running.** `modal app list` must show `ncm-jobs` as `deployed` with 0 tasks when no job
runs (and the earlier `ncm-train` apps as `stopped`). A job that should not run any more: `cancel`. To
remove the deployment: `modal app stop ncm-jobs`. `modal billing report --for today --show-resources`
shows what was billed.

**Tried once (2026-12-13):** a 20-update generator run on a T4 with the official tokenizer
(`--overrides "tokenizer.path=data/tinystories/official_tokenizer.pt run_dir=runs/modal-test/generator
train.max_steps=20 train.global_batch_size=32 train.level0_unigram_windows=2048 eval.max_windows=256"`,
`--max-hours 0.25`; the start-up rule added since would now ask for at least 0.26), the same command again (reported "already finished" without starting a job),
`export`, `check` with 256/64 windows, `download`. Guard estimate for the run: $0.08 expected, $0.21 at
most; Modal billed about $0.03 for the jobs and the image build, plus network egress for downloading
the 578 MB export.

**Spawn tried once (2026-12-13):** a 10-update generator run on a T4 with the official tokenizer
(`--overrides "tokenizer.path=data/tinystories/official_tokenizer.pt run_dir=runs/spawn-test/generator
train.max_steps=10 train.global_batch_size=32 train.level0_unigram_windows=1024"`, `--max-hours 0.26`):
the first `train --yes` deployed `ncm-jobs`, spawned the job and exited after 7 s; `status` from new
processes showed it running, then finished at update 10 of 10 with its checkpoint, record and result on
`ncm-runs`; the same command again reported "already finished". Guard estimate $0.08 expected, $0.22 at
most; Modal billed $0.02 for it (`modal billing report --for today`, the `ncm-jobs` line).

## Tests

```sh
uv run pytest          # fast, CPU, tiny models
uv run ruff check .
```

`tests/test_distributed.py` starts two CPU processes (gloo; `torch.multiprocessing.spawn`, and `torchrun`
for the command line) and checks that they train what one process with the whole micro-batch trains: both
stages, the lean quantizer, the gradient scaler, the codes cache, compile, resume across process counts,
the files and the console of process 0 only. It takes about 20 seconds.

`tests/test_modal_plan.py` checks the Modal planning (cost guard, estimates, deadline, commands, call
states, records, the status report, the order of the launch with a fake Modal side) without Modal. Its
tests that import `cloud/modal_app.py` or `modal` (currently 16) are skipped unless
`modal` is installed (`uv run --group cloud pytest`). No test needs a Modal account or the network.

Six tests in `tests/test_generator_speed.py` need CUDA (FlexAttention's backward and compiled kernel, the CUDA
kernels of level-by-level attention) and are skipped elsewhere; `uv run pytest tests/test_generator_speed.py -k
on_cuda` runs them on a GPU machine.

Tests marked `official` need the official checkpoint (`NCM_OFFICIAL_CHECKPOINT=/path`, or
`artifacts/tinystories` here or in the upstream checkout) and the validation `.bin`; they are skipped
otherwise.

`tests/test_weight_ema.py` covers `train.ema` on CPU with the tiny generator: the formula and the warm-up,
one EMA update per optimizer update with two micro-batches, training bit for bit the same with the EMA on
and off (weights, optimizer state, logged losses, raw-weight evaluations, checkpoint keys), the evaluation
of the averaged weights leaving training untouched, the swap putting the weights back after a failure, an
exact resume, the refusals on resume, the export (`--weights`, the default, the refusal,
the same state-dict keys, loading through upstream's loader), `evaluate` following the checkpoint with the
option on or off, and what `check` prints. `tests/test_modal_plan.py` covers the Modal side without Modal:
the export command with `--weights`, the two evaluation passes and the larger checkpoints in the estimates.
A two-process run in
`tests/test_distributed.py` checks that process 0 alone keeps the average and that it is one process's
average. `tests/test_code_entropy.py` checks the two entropy rows of `check` on hand-made arrays (a level
where each code determines the next gives 0, independent uniform codes give about log K, the bias on few
windows) and against a direct count of the checked windows' codes.

## Not done, not tested

- On CUDA only short runs so far: 40-update speed runs (RTX 4070 BF16, T4 FP16, H100 BF16 with and
  without `train.compile`), one 20-update Modal T4 run with export and check, and one 10-update T4 job
  started with spawn on the deployed app. Resume on CUDA and the A100 / L40S machine settings are
  untested. The Modal `evaluate` command, the deadline, `cancel` and the refusal of a second job while
  one runs have not run on Modal yet (the refusal and the states are tested with fakes).
- No full training run yet, so it is not known whether the guessed settings reproduce the paper's numbers.
- The codes cache and `ncm-train benchmark` have run on CPU (tests) and MPS (smoke runs on a few thousand
  windows) only; the Kaggle benchmark has not been pushed yet. Modal does not know about the cache: a
  Modal run with `data.codes_dir` would need the codes on its volume.
- `train.lean_quantizer` has run on CPU (tests, CPU measurements) and in `ncm-train benchmark
  --check-grads` on an RTX 4070 under WSL2 (grads ok); no full GPU run with it yet. Its `all_reduce` path (several processes) is tested on CPU processes (gloo) only.
- `train.fast_code_search`, `train.prefetch_batches`, `train.cudnn_benchmark` and the lean quantizer's
  compiled level loop have run on CPU only (tests, the official tokenizer on 32 windows): their speed on
  CUDA, the share of uncertain rows there and the FP16 matmul on tensor cores are to be measured
  (`ncm-train benchmark`, `scripts/check_fast_code_search.py`).
- `train.level_attention`: speed not measured; its CUDA kernels (flash or memory-efficient, with dropout) are
  checked by tests that run on CUDA only.
- `train.flex_attention` and `train.loss_chunk_windows`: speed and memory not measured; FlexAttention's
  gradients and compiled kernel are checked on CUDA only (tests skipped on the Mac, `--check-grads`), and it
  needs `model.dropout: 0` (no attention dropout in upstream's flex path). The generator's prefetch (windows,
  codes, corruption) has run on CPU only.
- `train.compile_mode` `reduce-overhead` and `max-autotune` (CUDA graphs): on an RTX 4070 under WSL2
  `--check-grads` with accumulation fails in both ("accessing tensor output of CUDAGraphs that has been
  overwritten by a subsequent run"), so the config keeps refusing them with accumulation; their speed,
  memory and reproducibility with one micro-batch per update are not checked.
- Several GPUs (see "Several GPUs") are tested with two CPU processes over gloo only: no run on NCCL, on
  CUDA, with FP16 autocast or on Kaggle yet, and no speed measured. Kaggle accepting the kernel's own
  output as its input is not tried.
- Pad positions are left out of the reconstruction loss only; the VQ loss and the codebook statistics
  still include them (see "How windows are cut").
- `train.ema` has run on CUDA in a full TinyStories generator run on one RTX 4070 (BF16, level attention, one
  GPU): at update 14,288 the EMA weights (decay 0.999) scored Gen. PPL 18.50 against 19.75 for the raw
  weights. Not run: several GPUs on CUDA (two CPU processes are tested), `train.compile` with it, and Modal
  (the export's `--weights` and the estimates for a run with an EMA are tested with fakes there).
- `ncm-train generate` has run on CPU (tests) and MPS (check 1's checkpoint) only. On CUDA, BF16, `--compile`
  and `--cuda-graphs` with per-level temperatures are untested. The graph is captured with the per-level
  choice of argmax or sampling baked in, which is what is wanted, but this has not been run.
- Only the unconditional model (one-token null prefix, first level from the unigram). Conditional
  prefixes, `contextual_prefix`, the context encoder and predicted first levels are refused with an
  error.

## Licence

See the [README](../README.md#license) and [NOTICE](../NOTICE). The original notes follow.

This repo is licensed under the Apache License 2.0, see `LICENSE`.

Upstream [HazyResearch/ncm](https://github.com/HazyResearch/ncm) is MIT-licensed. Its code is not
redistributed here: `scripts/setup.sh` clones it into the git-ignored `vendor/ncm`, and our code
imports it from there.

One part of upstream is reproduced here: the architecture and tokenizer blocks of the five files in
`configs/` (`pre_tokenizer`, `vqvae`, `model`, `generation`, `export_eval`) are taken from upstream's
`config/eval/tinystories.yaml`. They are used under upstream's MIT licence, a copy of which is in
`licenses/ncm-MIT.txt`; each of these blocks is marked with a comment in the config files.

`src/ncm_train/lean_quant.py` (`train.lean_quantizer`) reimplements upstream's
`MultiscaleResidualVectorQuantizer.forward` from `models/quant.py`: its structure, steps and order follow
upstream's method, under the same MIT licence (`licenses/ncm-MIT.txt`); the file says so in its header.
