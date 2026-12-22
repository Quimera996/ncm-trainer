# ncm-trainer

Open training code for Next-Concept Modeling (NCM,
[arXiv 2610.14162](https://arxiv.org/abs/2610.14162)).

The NCM authors released the model code, the evaluation code and checkpoints
([HazyResearch/ncm](https://github.com/HazyResearch/ncm), MIT), but no training code. This repo is an
independent re-implementation of the two training stages, written from the paper and around their
model code, which is used unchanged from a pinned checkout:

1. **Compressor**: the multiscale residual VQ-VAE that turns 128 tokens into 12 levels of codes, coarse
   to fine (paper section 3.3). The upstream code and this CLI call it the *tokenizer*.
2. **Generator**: the transformer with block-diagonal attention that predicts each level of codes in
   parallel, trained on the codes of the frozen compressor (paper section 3.4).

It is checked on TinyStories against the released checkpoint and the paper. This project is not
affiliated with, or endorsed by, the paper's authors.

## Results

Reconstruction and codebook use are on the validation split. Gen. PPL scores 1,280 unconditional
samples (5 seeds × 256) with GPT-2 large. "Official" is the released checkpoint (upstream labels it
15k EMA), measured with the same code and settings as ours.

| Check | What is trained | Metric | Ours | Official | Paper |
| --- | --- | --- | --- | --- | --- |
| 1 | Generator on the **official** compressor, 10,000 updates x 1,024 | training loss at update 10,000 | 2.21 | - | - |
| 1 | | Gen. PPL (GPT-2 large, 5 seeds x 256) | 18.85 +- 0.41 | 15.10 +- 0.38 | - |
| 2 | **Our** compressor, 30,000 updates x 4,096 | reconstruction, all 26,341 windows | 99.9810 % | 99.9952 % | 99.98 % |
| 2 | | codebook use, mean over levels | 94.45 % | 97.20 % | 90.12 % |
| 3 | **Our** generator on **our** compressor, 10,000 updates x 1,024 | Gen. PPL (GPT-2 large, 5 seeds x 256) | 21.95 +- 0.44 | 15.10 +- 0.38 | - |

Check 1 training loss by update: 500: 4.74, 1,000: 3.28, 2,000: 2.75, 5,000: 2.37, 10,000: 2.21.

Notes:

- 10,000 x 1,024 is the paper's short generator recipe (appendix F.3). The official column is the
  released checkpoint (upstream labels it 15k EMA), not a run of that recipe.
- Check 2's full numbers (per-level use, the run's evaluations, the official checkpoint on the same
  windows) are in [docs/dev-notes.md](docs/dev-notes.md#check-2-result-2026-12-14).
- Check 3 uses our compressor (check 2) and the same generator recipe as check 1, so the gap from
  18.85 to 21.95 comes from the compressor. Its reconstruction is close to the official one; the
  codes are harder for the generator to learn. Run details are in
  [docs/dev-notes.md](docs/dev-notes.md#check-3-result-2026-12-16).
- Codebook use grows with the number of windows it is counted on. On 4,096 windows the official
  compressor uses 89.2 %, which is close to the paper's 90.12 %. On all 26,341 windows it uses 97.20 %.
- Gen. PPL is upstream's `evaluate.py` (GPT-2 large scores 1,280 unconditional samples). Our number
  for the official checkpoint (15.10) is a little lower than upstream's published 15.54. Compare
  models with the same evaluation run.

## Install

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). A CUDA GPU is needed for real training. The
tests run on CPU.

```sh
git clone https://github.com/Quimera996/ncm-trainer.git
cd ncm-trainer
uv sync                    # Python 3.12 environment in .venv
bash scripts/setup.sh      # clones upstream HazyResearch/ncm at the pinned commit into vendor/ncm
```

To use an upstream checkout you already have, skip `setup.sh` and set `NCM_UPSTREAM=/path/to/ncm`.
A warning is printed when it is not at the pinned commit.

Data: the tokenized TinyStories files published by the NCM authors go in `data/tinystories/`.

```sh
uv run --with huggingface_hub hf download hazyresearch/ncm-datasets --repo-type dataset \
  --include "tinystories/*" --local-dir data
# optional, for check 1 and for comparisons: the official checkpoint
uv run --with huggingface_hub hf download hazyresearch/ncm-checkpoints \
  --include "tinystories/*" --local-dir artifacts
```

`data/`, `vendor/`, `artifacts/` and `runs/` are git-ignored.

## Quick start

Run from the repo root. Every command takes `--config`, and extra `key=value` arguments override
config values. `--machine` applies known-good batch and compile settings for a GPU (see below). The
commands use `rtx4070-wsl`: use your own GPU's file from `configs/machines/`, or leave `--machine` out.

```sh
# 1. compressor: paper Table 5, 30,000 updates x 4,096 windows -> runs/tinystories/tokenizer
uv run ncm-train tokenizer --config configs/tinystories/tokenizer.yaml \
  --machine rtx4070-wsl train.lean_quantizer=true

# 2. export it in the layout of the official checkpoint
uv run ncm-train export --out artifacts/tinystories-ours --tokenizer-run runs/tinystories/tokenizer

# 3. encode every generator window once with the frozen compressor (optional, saves time per update)
uv run ncm-train encode-codes --config configs/tinystories/generator_ablation.yaml \
  --out data/codes/tinystories-ours

# 4. generator: the short recipe, 10,000 updates x 1,024 -> runs/tinystories/generator_ablation
uv run ncm-train generator --config configs/tinystories/generator_ablation.yaml \
  --machine rtx4070-wsl train.level_attention=true data.codes_dir=data/codes/tinystories-ours

# 5. export the generator next to its compressor
uv run ncm-train export --out artifacts/tinystories-ours --generator-run runs/tinystories/generator_ablation

# 6a. reconstruction, codebook use and validation cross-entropy (0 = all validation windows)
uv run ncm-train check --checkpoint-dir artifacts/tinystories-ours \
  --config configs/tinystories/generator_ablation.yaml --generator-windows 0

# 6b. Gen. PPL with upstream's evaluate.py, unchanged (it downloads GPT-2 large)
EXPORT="$PWD/artifacts/tinystories-ours"
cd vendor/ncm
uv run --with "transformers>=4.51,<5" python evaluate.py --config config/eval/tinystories.yaml \
  --checkpoint-dir "$EXPORT" --out "$EXPORT/genppl"

cd ../..

# 7. sample a few stories (upstream's sampler; see "Sampling")
uv run ncm-train generate --checkpoint-dir artifacts/tinystories-ours --samples 4
```

Notes:

- Upstream `evaluate.py` needs `transformers` below 5: version 5 clashes with upstream's own
  `kernels/` package. `--with` adds it for that one command.
- `configs/tinystories/generator.yaml` is the full recipe (paper Table 6: 50,000 x 2,048).
  `tokenizer.path` in a generator config can point at the official `tokenizer.pt` instead
  (`artifacts/tinystories/tokenizer.pt`). That is check 1.
- `ncm-train evaluate --config <run config> [--step N]` scores one saved checkpoint of a run and adds
  the result to the run's `metrics.jsonl`.
- `train.ema.enabled=true` (generator, off by default) keeps a running average of the weights: saved in
  the checkpoints, scored beside the raw weights at every evaluation, and exported unless
  `ncm-train export --weights raw`. See [docs/dev-notes.md](docs/dev-notes.md#generator-weight-ema-trainema).
- `ncm-train check` also prints, per level, the entropy of the codes and of a code given its left
  neighbour (biased low on few windows: compare compressors on the same windows).
- `configs/smoke/*.yaml` use the real architecture and data, with 300 updates at a small batch. They
  run on a laptop (Apple MPS or CPU) in minutes.
- Several GPUs of one machine:
  `uv run torchrun --standalone --nproc_per_node=2 -m ncm_train.cli tokenizer --config ... --machine t4`.

## Sampling

`ncm-train generate` samples text from a checkpoint directory in the official layout: an export, or the
official checkpoint with upstream's `configs/generation/tinystories.yaml` as `--config`. It runs upstream's
own sampler (its settings loader, inference class and sample loop), so with default settings it samples
what upstream `generate.py` samples for the same checkpoint, settings and seed, bit for bit. The tests check
this on CPU; on MPS it was checked with check 1's checkpoint.

```sh
uv run ncm-train generate --checkpoint-dir artifacts/tinystories-ours --samples 8 --seed 7
uv run ncm-train generate --checkpoint-dir artifacts/tinystories-ours --samples 8 \
  --temperature 0.8 --top-k 50 --top-p 0.9 --format jsonl --out samples.jsonl
# the most likely code at the four finest levels, sampled codes at the others
uv run ncm-train generate --checkpoint-dir artifacts/tinystories-ours --level-temperature 9:0,10:0,11:0,12:0
```

- Settings come from `generation.yaml` in the checkpoint directory (`export` writes it), or from `--config`.
  `--samples`, `--batch-size`, `--seed`, `--temperature`, `--top-k` and `--top-p` override them, as with
  upstream's `generate.py`.
- `--level-temperature LEVEL:T,...` sets the temperature of single levels. Levels are 1-based, 2 to 12:
  level 1 is drawn from the stored unigram (`inference.level0_unigram`) and has no temperature. The other
  levels keep `--temperature`. Temperature 0 takes the most likely code (argmax), and top-k and top-p do not
  apply there. Top-k and top-p apply, with the same k and p, at every level sampled with a temperature
  above 0. An argmax level draws no random numbers, so the levels after it see other random draws than at
  default settings. The levels before the first changed level stay the same for the same seed. It is
  refused with `generation.soft_decisions: true`: upstream then decodes the soft code mixture, not the
  sampled codes, so the option would have no effect.
- **This option changes the sampling procedure.** Gen. PPL measured on samples drawn with it is not
  comparable to numbers from upstream's `evaluate.py` at default settings, such as the table above.
  Upstream's `evaluate.py` cannot apply it. There is deliberately no `generation.yaml` key for it: upstream
  reads the same file and would ignore the key without a word.
- Output: text as upstream prints it, or `--format jsonl` (one record per sample in upstream's format:
  `task`, `seed`, `batch_size`, `precision`, `generation`, `output`, `raw_ids`; with per-level
  temperatures, `generation.level_temperatures`). `--out FILE` also writes the records to a new file.
- `--device auto|cuda|mps|cpu`. `--precision auto` and `bf16` autocast to BF16 on CUDA and run FP32
  elsewhere, as upstream does; `fp32` turns autocast off. The record names the precision that ran, where
  upstream records the one it was asked for. Upstream's speed switches (`--[no-]kv-cache`,
  `--[no-]resize-matmul`, `--[no-]compile`, `--[no-]cuda-graphs`) keep upstream's defaults, all on.
  Compile and CUDA graphs act on CUDA only.
- Only the unconditional model is supported, as for training.

## Hardware

Measured with BF16 and torch 2.15 (T4: FP16). Windows/s is training windows per second.

| GPU | Compressor | Generator | Machine file |
| --- | --- | --- | --- |
| RTX 4070 12 GB, Linux (WSL2) | ~1,800 windows/s at batch 256 (lean quantizer, compile). Check 2 (30,000 updates) took about 19 hours (18.7 h measured wall time, 2026-12-13 to 12-14). | ~107 windows/s at batch 32 (compile, `train.level_attention=true`; measured 106.6). Check 3 (10,000 x 1,024) took 27.3 hours of training (measured, 103 to 108 windows/s). | `rtx4070-wsl` |
| RTX 4070 12 GB, native Windows | ~930 windows/s (no `torch.compile`: no Triton) | ~52 windows/s at batch 16 | `rtx4070-12gb` |
| H100 80 GB (Modal) | 3,677 windows/s at batch 512 | ~440 windows/s at batch 64 (compile). Check 1 took about 6.5 hours. | `h100` |
| T4 16 GB (Kaggle, Modal) | 243 windows/s at batch 64 | 19 windows/s at batch 16 | `t4` |

The `a100-80gb` and `l40s` files are conservative guesses, not measured. A machine file only changes
the physical batch, compile and precision. The global batch and the schedule stay the config's, and
gradient accumulation makes up the difference. On WSL2, install `python3.12-dev` first (Triton needs
`Python.h`).

`cloud/modal_app.py` runs the same commands on a rented [Modal](https://modal.com) GPU, with a cost
estimate and a confirmation before anything starts. It needs `uv sync --group cloud` and a Modal
account. See [docs/dev-notes.md](docs/dev-notes.md#running-on-modal).

## Resume, deadlines and checkpoints

Long runs on a home GPU stop and start. These settings make that safe.

- A run writes `runs/<name>/checkpoints/step_XXXXXXXX.pt` every `checkpoint.every_steps` updates and
  at least every `checkpoint.every_minutes` (30 by default). Writes are atomic. `checkpoint.keep`
  sets how many are kept.
- `--resume` continues from the newest checkpoint. Without it, a run refuses a `run_dir` that already
  holds checkpoints.
- Data order, corruption and random numbers come from `(seed, update)`. A resumed run with the same
  `train.batch_size` does what the uninterrupted run would have done. On CPU the weights come out
  identical, and the tests check this.
- `train.deadline_unix=<seconds since 1970>` stops a run cleanly at a wall-clock time, with a
  checkpoint. `train.time_limit_minutes=N` does the same after N minutes.
- A non-finite loss or gradient stops the run before the optimizer step. No checkpoint is ever written
  from non-finite weights.

## Speed options

None of these is on in the configs. Turn them on from the command line. "Same result" means the same
math; floating-point sums may be added in another order.

| Option | Stage | What it does | Same result? |
| --- | --- | --- | --- |
| `train.compile=true` | both | `torch.compile` (Linux and WSL2 only). `compile_mode` and `compile_cache_limit` tune it. | Yes. CUDA-graph modes are refused with gradient accumulation (they failed the gradient check). |
| `train.lean_quantizer=true` | compressor | Codebook EMA from `index_add_` instead of large one-hot matrices, fewer host syncs. With compile about +28 % on an RTX 4070. | Same codes and counts. Sums in another order, so CUDA runs are not bitwise repeatable. |
| `train.fast_code_search=true` | compressor | FP16 shortlist for the nearest code, with a proven error bound and an FP32 fallback. | Yes, except exact rounding ties (0 of 2.6 million codes differed). Left off in our runs. |
| `train.cudnn_benchmark=true` | compressor | cuDNN picks the fastest convolution. | Yes, but not bitwise repeatable. Left off in our runs. |
| `train.prefetch_batches` (on) | both | Prepares the next micro-batch in pinned memory while the current one runs. | Bit for bit. |
| `data.codes_dir=DIR` | generator | Reads pre-encoded codes (`ncm-train encode-codes`) instead of running the frozen compressor every update. | Bit for bit on CPU. |
| `train.level_attention=true` | generator | Attention one level at a time, so the 87 % of masked scores are never computed. +28 % on an RTX 4070 (83.3 to 106.6 windows/s). | Yes, same mask and dropout rate. |
| `train.loss_chunk_windows=N` | generator | Output heads and cross-entropy N windows at a time, to save memory. | Yes. |
| `train.flex_attention=true` | generator | Upstream's FlexAttention path. CUDA only. | No: it has no attention dropout, so it needs `model.dropout=0`. Not for the paper recipe. |

`ncm-train benchmark` times variants side by side, with `--check-grads` to compare each compiled
variant's gradients with eager mode:

```sh
uv run ncm-train benchmark --config configs/tinystories/generator_ablation.yaml --machine rtx4070-wsl \
  --variant "default: train.level_attention=false" --variant "level: train.level_attention=true" --check-grads
```

## Reproducibility and what differs from the paper

The paper does not state everything. Where it is silent we guessed, and each guess is a commented
config value marked `GUESS`. Some guesses are backed by evidence read from the released weights
(details in [docs/dev-notes.md](docs/dev-notes.md#what-was-guessed)).

| Setting | Our choice | Evidence |
| --- | --- | --- |
| Compressor learning rate after warmup | constant at the peak | The weight-decay shrinkage of never-used embedding rows in the released compressor fits a constant rate, not cosine. The paper also lists a floor, which a constant rate does not use. |
| Generator learning rate after warmup | cosine to the floor | none either way |
| Corruption rate per conditioning level | straight line from 0.8 (coarse) to 0.2 (fine) | The paper says only "mean 0.50, linearly decreasing". |
| Loss weight exponent alpha | 0 | The paper finds 0 to 1 equal. |
| Commitment weight, dead-code restart, k-means init | 0.25, off, off | upstream defaults |
| How 128-token windows are cut | one window per story, from its start. Compressor: short stories padded, pad is not a loss target. Generator: short stories left out. | samples and weights of the released models |
| Weight initialisation | as upstream's constructors leave it (torch defaults) | Upstream defines a 0.02 init but never calls it. The released compressor shows torch defaults. |
| Weight decay groups | matrices and embeddings decayed, biases and norm gains not | The released compressor shows decay on its embeddings. |
| Generator weight EMA | off; when on (`train.ema.enabled`), decay 0.999 | none: upstream labels its checkpoint "15k EMA" and states no decay |

Our own choices:

- **Batch by accumulation.** The compressor's global batch of 4,096 is 16 micro-batches of 256 on a
  12 GB GPU. The codebook EMA runs on every micro-batch, with the decay scaled so old statistics
  still fade by `decay` per update (`train.ema_accumulation: power`). This is not identical to one
  batch of 4,096.
- Windows are sampled uniformly with replacement, not in epochs.
- The quantizer's distances and EMA sums stay in FP32 under autocast.
- Where the paper's formula and upstream's code differ, the code wins (for example the VQ loss over
  all levels).
- Only the unconditional model is supported: no prompts, no context encoder.

## Tests

```sh
uv run pytest -q        # CPU, tiny models; CUDA-only tests are skipped
uv run ruff check .
```

Tests marked `official` need the official checkpoint (`artifacts/tinystories`, or
`NCM_OFFICIAL_CHECKPOINT=/path`) and are skipped without it.

## More detail

[docs/dev-notes.md](docs/dev-notes.md) holds the working notes: every option and its checks, memory
use, multi-GPU details, Modal and Kaggle runs, and the measurements behind the tables above.

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).

Upstream [HazyResearch/ncm](https://github.com/HazyResearch/ncm) is MIT-licensed. It is not
redistributed here: `scripts/setup.sh` clones it into `vendor/ncm`. The config blocks taken from
upstream's `config/eval/tinystories.yaml` and the code that follows upstream methods
(`src/ncm_train/lean_quant.py`, `src/ncm_train/generator_forward.py`) keep upstream's notice; a copy
of its license is in [licenses/ncm-MIT.txt](licenses/ncm-MIT.txt).

## Citation

If you use this code, please cite the NCM paper:

```bibtex
@misc{kumbong2026nextconcept,
      title={Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation},
      author={Hermann Kumbong and Ishan S. Khare and Iddah Mlauzi and Andrew Woen and Charles Ding and E. Kelly Buchanan and Simran Arora and Azalia Mirhoseini and Christopher Ré},
      year={2026},
      eprint={2610.14162},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2610.14162},
}
```

## Acknowledgements

- The NCM authors, for the paper and for releasing the model code, evaluation code, checkpoints and
  tokenized data ([HazyResearch/ncm](https://github.com/HazyResearch/ncm),
  [hazyresearch/ncm-datasets](https://huggingface.co/datasets/hazyresearch/ncm-datasets)).
- TinyStories: Ronen Eldan and Yuanzhi Li, "TinyStories: How Small Can Language Models Be and Still
  Speak Coherent English?", arXiv:2305.07759, 2023
  ([roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories); for its license,
  see the dataset card). No dataset files are included in this repo.
- GPT-2 large by OpenAI ([openai-community/gpt2-large](https://huggingface.co/openai-community/gpt2-large))
  scores Gen. PPL through upstream's evaluation. It is downloaded at evaluation time, not included here.
