# ncm-trainer

Training code for Next-Concept Modeling (NCM, [arXiv 2610.14162](https://arxiv.org/abs/2610.14162)).

The NCM authors released the model, the evaluation and checkpoints
([HazyResearch/ncm](https://github.com/HazyResearch/ncm)), but no training code. This repo trains both
stages from scratch:

1. **Compressor**: turns 128 tokens into 12 levels of codes, coarse to fine.
2. **Generator**: predicts those codes, trained on the frozen compressor.

Independent project, not affiliated with the paper's authors.

## Results

TinyStories, Gen. PPL (lower is better). Same evaluation for every row: upstream `evaluate.py`,
GPT-2 large, 5 seeds x 256 samples.

| Model | Generator updates | Gen. PPL |
| --- | --- | --- |
| **Ours**: our compressor + our generator, one RTX 4070 | 15,000 | **18.40 +- 0.32** |
| Official 15k release | 15,000 | 15.80 +- 0.32 |
| Official October release | - | 16.74 +- 0.49 |
| Official HEAD release (EMA) | 30,000 | 15.10 +- 0.38 |

Our curve: 22.24 at 5,000, 19.67 at 10,000, 18.40 at 15,000. Everything ran on a single 12 GB
consumer GPU: about 19 h for the compressor and 80 h for the generator.

Cool-down (lr 2.5e-4 -> 3e-6 over 15,000 -> 17,000): EMA 18.43 +- 0.19, raw 18.87 +- 0.35. Only the
raw weights get better. EMA already does the job, so the published model stays the 15,000 EMA.

Full results, all checks and run notes: [docs/guide.md](docs/guide.md).

## Weights

[huggingface.co/Quimera996/ncm-tinystories](https://huggingface.co/Quimera996/ncm-tinystories). Same layout as the
official checkpoints: upstream `generate.py` and `evaluate.py` load it as is.

| File | What |
| --- | --- |
| `generator.pt` | generator, EMA weights at 15,000 |
| `tokenizer.pt` | compressor: 128 tokens -> 12 levels of codes |
| `bpe_*.pickle` | BPE, 8,192 tokens |
| `config.yaml` | model config |
| `generation.yaml` | sampling config for upstream `generate.py` |

```sh
uv run --with huggingface_hub hf download Quimera996/ncm-tinystories --local-dir artifacts/ncm-tinystories
uv run ncm-train generate --checkpoint-dir artifacts/ncm-tinystories --samples 4
```

## Install

Python 3.12 and [uv](https://docs.astral.sh/uv/). A CUDA GPU for real training; tests run on CPU.

```sh
git clone https://github.com/Quimera996/ncm-trainer.git
cd ncm-trainer
uv sync
bash scripts/setup.sh      # clones upstream NCM at the pinned commit into vendor/ncm
uv run --with huggingface_hub hf download hazyresearch/ncm-datasets --repo-type dataset \
  --include "tinystories/*" --local-dir data
```

## Train

```sh
# 1. compressor (paper recipe, 30,000 updates x 4,096 windows)
uv run ncm-train tokenizer --config configs/tinystories/tokenizer.yaml \
  --machine rtx4070-wsl train.lean_quantizer=true
uv run ncm-train export --out artifacts/ours --tokenizer-run runs/tinystories/tokenizer

# 2. generator (paper schedule over 50,000 updates; we stopped at 15,000)
uv run ncm-train generator --config configs/tinystories/generator.yaml --machine rtx4070-wsl \
  train.level_attention=true train.ema.enabled=true tokenizer.path=artifacts/ours/tokenizer.pt
uv run ncm-train export --out artifacts/ours --generator-run runs/tinystories/generator

# 3. score and sample
cd vendor/ncm && uv run --with "transformers>=4.51,<5" python evaluate.py \
  --config config/eval/tinystories.yaml --checkpoint-dir ../../artifacts/ours --out ../../artifacts/ours/genppl
cd ../.. && uv run ncm-train generate --checkpoint-dir artifacts/ours --samples 4
```

Pick your GPU's file in `configs/machines/` for `--machine`, or leave it out. Runs resume with
`--resume`. Options, speed switches and hardware numbers are in [docs/guide.md](docs/guide.md).

## Continuation

A generator that reads one 128-token window (the prompt) and writes the next one. Off by default
(`continuation.enabled`); with it off, training and export are what they were. Not trained on a GPU yet.

```sh
# from the unconditional run (its EMA weights), EMA on; batch 16 (the machine file says 32)
uv run ncm-train generator --config configs/tinystories/generator_continuation.yaml --machine rtx4070-wsl \
  train.batch_size=16 train.level_attention=true
uv run ncm-train export --out artifacts/continuation --generator-run runs/tinystories/generator_continuation
uv run ncm-train continue --checkpoint-dir artifacts/continuation --prompt-file story.txt --samples 3
# many prompts (JSONL with name and prompt, e.g. MultiPL-E) -> JSONL {name, completions} + completions.jsonl.meta.json
uv run ncm-train continue --checkpoint-dir artifacts/continuation --prompts-jsonl prompts.jsonl \
  --out completions.jsonl --samples 20 --batch-size 10 --seed 0
```

Details: [docs/guide.md](docs/guide.md#continuation).

## Tests

```sh
uv run pytest -q
uv run ruff check .
```

## License

Apache 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Upstream NCM is MIT and is cloned, not
included; code that follows it keeps its notice ([licenses/ncm-MIT.txt](licenses/ncm-MIT.txt)).

## Citation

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

Thanks to the NCM authors for the paper, model code, checkpoints and data, and to Ronen Eldan and
Yuanzhi Li for [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories).
