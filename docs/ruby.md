# Ruby

Train NCM on your own Ruby code, sample from it and score it. Start with the [README](../README.md).

Ours: [huggingface.co/Quimera996/ncm-ruby](https://huggingface.co/Quimera996/ncm-ruby). About
2.3B tokens of Ruby code; the data is not released. Configs, code and tools are. Bring your own Ruby.

## Data

The configs in `configs/ruby/` read `data/ruby/`:

| File | What |
| --- | --- |
| `bpe_vocab_8192.pickle` | BPE vocabulary, upstream's format: dict id -> bytes. 0 = `<\|endoftext\|>`, 1 = `<\|pad\|>`. |
| `bpe_merges_8192.pickle` | BPE merges: list of (bytes, bytes) pairs, in merge order. |
| `train_bpe_8192.bin`, `valid_bpe_8192.bin` | Flat uint16 token ids. Files back to back, each ending with id 0. |
| `train_bpe_8192_offsets_pad.npy`, `valid_...` | Compressor windows. int64: start of every 128-token chunk of every file, then the stream length. |
| `train_bpe_8192_offsets_full.npy`, `valid_...` | Generator windows. int64: start of every full 128-token window, then the stream length. |

- BPE: easiest is ours, the `bpe_*.pickle` of the Hugging Face repo (8,192 tokens, trained on Ruby). Any BPE
  in this format works. Other size: change `8192` in the file names and `vqvae.in_vocab_size`.
- Tokens: encode every file with upstream's `tokenization/bpe_tokenizer.py` (in `vendor/ncm`), or anything
  that gives the same ids. Append id 0 to each file.
- Id 1 must never occur in the text. Leave out files that contain `<|endoftext|>` or `<|pad|>` as text.
- Continuation reads no offsets file: it finds the files from their end tokens.

Offsets of both layouts, from the token count of each file (its end token included), in stream order:

```python
import numpy as np

def offsets(lengths, window=128):
    pad, full, pos = [], [], 0
    for n in lengths:
        pad += range(pos, pos + n, window)        # chunks; the last one is short, padded in training
        if n <= window:
            full.append(pos)                      # short file: runs on into the next one
        else:
            full += range(pos, pos + n - window + 1, window)
            if n % window:
                full.append(pos + n - window)     # tail window, aligned to the file's end
        pos += n
    return np.array(pad + [pos], np.int64), np.array(full + [pos], np.int64)
```

Save the two arrays with `np.save` as `*_offsets_pad.npy` and `*_offsets_full.npy`, per split.

## Train

Three runs, one after the other.

| Run | Config | Recipe | Ours |
| --- | --- | --- | --- |
| Compressor | `configs/ruby/compressor.yaml` | 30,000 x 4,096 windows (paper Table 5) | reconstruction 99.889 %, all validation windows |
| Generator | `configs/ruby/generator.yaml` | cosine over 50,000 x 2,048 (paper Table 6), stopped at 15,000, weight EMA | valid cross-entropy 2.0200 (EMA) |
| Continuation | `configs/ruby/generator_continuation.yaml` | 10,000 x 1,024 pairs, from the generator's `step_00015000.pt` (EMA) | continuation cross-entropy 1.60 (generator: 2.11) |

```sh
# 1. compressor
uv run ncm-train tokenizer --config configs/ruby/compressor.yaml --machine <gpu> train.lean_quantizer=true
uv run ncm-train export --out artifacts/ruby-compressor --tokenizer-run runs/ruby/compressor

# 2. generator: stop it (Ctrl-C) once step_00015000.pt is written, then export that checkpoint
#    (checkpoint.keep_milestones: true keeps every 1,000th checkpoint, so it is not pruned)
uv run ncm-train generator --config configs/ruby/generator.yaml --machine <gpu>
uv run ncm-train export --out artifacts/ruby --tokenizer artifacts/ruby-compressor \
  --generator-run runs/ruby/generator/checkpoints/step_00015000.pt

# 3. continuation: starts from runs/ruby/generator/checkpoints/step_00015000.pt (its EMA weights)
uv run ncm-train generator --config configs/ruby/generator_continuation.yaml --machine <gpu>
uv run ncm-train export --out artifacts/ruby-continuation --tokenizer artifacts/ruby-compressor \
  --generator-run runs/ruby/generator_continuation --no-data-samples
```

- Pick your GPU's file in `configs/machines/` for `--machine`, or leave it out. Runs resume with `--resume`.
- Generator: do not set `train.max_steps=15000`. That squeezes the whole cosine into 15,000 updates.
- Windows: the compressor sees every chunk of every file, the last one padded (pad is no target). The
  generator sees full windows only; a file under 128 tokens runs on into the next one.
- Continuation: half the pairs have a short prompt (a file's first 16-127 tokens), as MultiPL-E prompts
  are. Details: [guide.md](guide.md#continuation).
- Ours: generator on one rented RTX 5090, 291 windows/s. 15,000 updates x 2,048 windows = 30.7M windows, about
  3.9B tokens: about 1.7 passes over our 18.0M training windows.
- Continuation export: by default it holds `prompts.pickle` and `references.pickle`, 16 real windows of your
  validation data (readable with the exported BPE), for upstream `generate.py`. The export warns when it writes
  them. `--no-data-samples` leaves them out: use it before you publish an export of private data. Ours is made
  with it. `ncm-train continue` does not need them.

## Generate

```sh
uv run --with huggingface_hub hf download Quimera996/ncm-ruby --local-dir artifacts/ncm-ruby
uv run ncm-train generate --checkpoint-dir artifacts/ncm-ruby --samples 4 --temperature 0.8 --top-p 0.9
```

- Recommended: temp 0.8, top-p 0.9. Lower temperature: lower Gen. PPL, but more repeats and doubled words.
- 128-token windows, no prompt. Windows can start mid-file.
- Continuation model: `uv run ncm-train continue --checkpoint-dir artifacts/ncm-ruby/continuation --prompt-file my.rb`.

## Evaluate

`ncm-train ruby-eval` scores samples next to real held-out windows. A 128-token window is a fragment:
read every number next to the same number on real code.

### Gen. PPL

Any llama.cpp model works as judge, through `llama-perplexity`. Ours: Ternary Bonsai 2.5 27B, context 512.

```sh
# 1,000 samples and 1,000 real validation windows
uv run ncm-train generate --checkpoint-dir artifacts/ruby --samples 1000 --batch-size 100 --seed 0 \
  --temperature 0.8 --top-p 0.9 --format jsonl --out samples.jsonl
uv run ncm-train ruby-eval reference --config configs/ruby/generator.yaml --reference-n 1000 --out reference.jsonl

# one text file each (a blank line between texts); prints distinct 4-grams and doubled words
uv run ncm-train ruby-eval texts samples.jsonl --out samples.txt
uv run ncm-train ruby-eval texts reference.jsonl --out reference.txt

# the judge: "Final estimate: PPL = ..." is the Gen. PPL
llama-perplexity -m judge.gguf -f samples.txt -c 512 -b 512 -ngl 99 -fa on
llama-perplexity -m judge.gguf -f reference.txt -c 512 -b 512 -ngl 99 -fa on
```

- `reference` draws windows as the generator trains on them, with `--seed` (0). It reads the BPE beside
  the config's `tokenizer.path`, or `--vocab FILE`.
- Doubled word: a sample with a word written twice, like "adminadmin".
- Different judges give different numbers. Compare samples and real code on one judge.
- Without llama.cpp: `uv run --with "transformers>=4.56" ncm-train ruby-eval judge-ppl samples.jsonl
  --reference reference.jsonl` scores with a Hugging Face model (default Qwen/Qwen2.5-Coder-0.5B). Not
  comparable with the llama.cpp numbers.

### Syntax

Needs Ruby 3.4 or later (Prism). Nothing is run, only parsed.

```sh
uv run ncm-train ruby-eval syntax samples.jsonl --reference reference.jsonl --out syntax.json
```

| Error class | What |
| --- | --- |
| tail | The text stops too early: a missing `end`, `)`, quote, or an error at the very end. |
| head | The text starts too late: a closer with no opener, or an error on the first line. |
| other | Everything else. |

"Truncation-only": errors, all of them head or tail. Our real validation windows: 11 % parse clean, 81 %
clean or truncation-only.

### pass@k

Continuation model only: MultiPL-E Ruby prompts in, completions out, then the tests run.

```sh
uv run --with huggingface_hub hf download nuprl/MultiPL-E --repo-type dataset \
  --include "humaneval-rb/*" --local-dir data/multipl-e
uv run --with pyarrow ncm-train ruby-eval prompts --dataset humaneval-rb --out humaneval-rb.jsonl
uv run ncm-train continue --checkpoint-dir artifacts/ruby-continuation --prompts-jsonl humaneval-rb.jsonl \
  --out completions.jsonl --samples 20 --batch-size 10 --seed 0
uv run ncm-train ruby-eval passk --dataset humaneval-rb.jsonl --completions completions.jsonl --ks 1,10
```

- As MultiPL-E: completions cut at the stop tokens, `prompt + completion + tests` run with `ruby`, pass =
  exit 0 within 5 s. pass@k: the unbiased estimator of Chen et al. (2021).
- `passk` runs model-written code on your machine. Each program gets its own temp dir, process group and
  limits. Not a sandbox: use a container or VM.
- `mbpp-rb` works the same. Ours, both benchmarks: [README](../README.md#ruby).

### Syntax-guided search

The model writes a window, Prism checks it, the unfinished ones go back in as the prompt. Same output format
as `continue`, so `passk` reads it.

```sh
uv run ncm-train ruby-eval search --checkpoint-dir artifacts/ruby-continuation --dataset humaneval-rb.jsonl \
  --out search.jsonl --trace trace.jsonl --seed 0
uv run ncm-train ruby-eval passk --dataset humaneval-rb.jsonl --completions search.jsonl --ks 1,10 \
  --results results.jsonl
uv run ncm-train ruby-eval search-link --trace trace.jsonl --results results.jsonl --completions search.jsonl \
  --out trace-tested.jsonl
uv run ncm-train ruby-eval search-show trace-tested.jsonl HumanEval_0_has_close_elements
```

Per problem:

1. Round 1: K windows (`--candidates`, 20) from the prompt.
2. Each candidate (all its windows so far) is cut at the stop tokens, then `prompt + candidate` is parsed.
   Head or other errors the prompt alone has do not count.

   | Verdict | When |
   | --- | --- |
   | done | No new error, nothing left open: the function is closed. |
   | alive | Only tail errors (a missing `end`, `)`, ...), and the model can go on. |
   | dead | A new head or other error. Or still open, but cut by a stop token or the end token. |

3. Up to B alive ones (`--keep`, 4) go on: fewest unclosed constructs first (`--keep-rule random`: a seeded
   shuffle). The next round spends K windows again, split over them. A round with nothing alive restarts
   from the prompt (`--no-restart`: stop). At most R rounds (`--rounds`, 3). Stops early once S are done.
4. Exactly S completions out (`--samples`, 20): done ones first, then alive (deepest, fewest unclosed,
   longest), then dead (fewest new errors). Fewer than S candidates: repeated.

- Budget: at most K x R windows per problem, like `continue --samples 20 --windows 3`. Each output line has
  `windows`, the windows really written; `<out>.meta.json` sums them.
- The S completions share windows, and repeated ones are the same sample twice: not independent samples.
- Completions are written already cut at the stop tokens. `passk --no-truncate` cuts nothing more here, but
  does for `continue`'s output: compare the two with the default (cut) only.
- `--trace`: one JSON line per problem. Every round's model input (text and token ids), every candidate's raw
  window (text and token ids), its cut, all Prism errors (class, line, column, already in the prompt or not),
  kept or dropped and why, the final S with a sha256 of each. `search-link` adds each final completion's test
  status; it checks the results and the completions file match the trace. `search-show` prints it all (`--compact`: one
  line per candidate).
## M2.1: fine-tune on chosen pairs

The continuation model, fine-tuned on prompt -> target pairs you give it: function completion, repair of a
broken function, plain continuation. Config: `configs/ruby/generator_m21.yaml`.

### Pairs

`data.pairs_dir` holds `pairs_train.npz`, `pairs_validation.npz` (`numpy.savez`, uncompressed) and `manifest.json`.

| Array | What |
| --- | --- |
| `prompt_tokens`, `target_tokens` | uint16, all prompts (targets) back to back. |
| `prompt_offsets`, `target_offsets` | int64, n + 1: where each one starts, then the length. |
| `kind` | uint8: 0 function, 1 repair, 2 plain continuation. |
| `weight` | float32: sampling weight, >= 0. |
| `target_complete` | uint8, optional: 0 when the text goes on after the target (no end token). Default 1. |

- Prompt: 1-128 tokens. Padded at the end with `<|pad|>` and masked, as a short prompt and as `continue` pads one.
- Target: 0-127 tokens. Then `<|endoftext|>`, then `<|pad|>` to 128 tokens. With `target_complete` 0 (text goes
  on): exactly 128 tokens, no end token, no pad. Anything else is refused.
- Function: prompt = comment lines + `def` line, no final line break; target = `"\n"` + body + `"\nend"`.
- Repair: prompt = `# error: <message> (line N)`, the broken method at column 0, `# fixed:`, no final line
  break; N counts from the `def` line (= 1). Target = `"\n"` + the whole method.
- Ids 0 and 1 never inside a prompt or a target. Longer prompts or targets are refused, not cut.
- `manifest.json` records the SHA-256 of each npz (e.g. `{"files": {"pairs_train.npz": {"sha256": ...}}}`).
  Checked at every start.
- Pairs are drawn with replacement, in proportion to `weight`. The pairs of an update come from (seed, update)
  only, drawn for the whole update and cut into micro-batches. Same pairs at any `train.batch_size`.
- Evaluation: `eval.max_windows` validation pairs spread over the file, `valid_cross_entropy_by_kind` too.
- Best checkpoint: `checkpoint.keep_best_kinds: [function, repair]`. Each evaluation that lowers their validation
  cross-entropy (EMA weights) copies its checkpoint to `best/best.pt`, score in `best/best.json`.

Padding, checked in upstream's code: the compressor has no padding mask, `<|pad|>` is an ordinary token to it.
It was trained on every 128-token chunk of every file, the last one padded: tokens, `<|endoftext|>`, `<|pad|>`.
A target gets exactly that layout. The generator reads its first level from the last real prompt position, so
prompts must be padded at the end, not the start.

### Train

```sh
# 1. codes of the targets, once (CUDA, MPS or CPU); tied to the compressor, each npz's SHA-256 and the fitting rule
uv run ncm-train encode-codes --config configs/ruby/generator_m21.yaml

# 2. on the rented RTX 5090, before the run: memory, speed, and compiled gradients against eager
uv run ncm-train benchmark --config configs/ruby/generator_m21.yaml --check-grads \
  --variant "b64: train.batch_size=64" --variant "b64 compile: train.batch_size=64 train.compile=true" \
  --variant "b32: train.batch_size=32" --variant "b32 compile: train.batch_size=32 train.compile=true"

# 3. rented RTX 5090: start (the largest batch that fit; add train.compile=true only if its row says grads ok
#    and it is faster)
uv run ncm-train generator --config configs/ruby/generator_m21.yaml train.batch_size=64

# 4. before you destroy the rental, copy to the same paths on the 4070:
#    runs/ruby/generator_m21/ (checkpoints/, best/, metrics.jsonl), data/ruby-m21/ (npz, manifest, codes/),
#    artifacts/ruby-compressor/. best/ holds the best checkpoint so far: the run cannot make it again
uv run ncm-train generator --config configs/ruby/generator_m21.yaml --resume train.batch_size=16

# 4. export
uv run ncm-train export --out artifacts/ruby-m21 --tokenizer artifacts/ruby-compressor \
  --generator-run runs/ruby/generator_m21 --no-data-samples
```

- Starts from `artifacts/ruby-continuation` (its EMA). Other source: `train.init_from=...`. Read at a fresh
  start only: the 4070 does not need it.
- 5,000 updates x 1,024 pairs, lr 1e-4 -> 1e-5 cosine, 100 warm-up, weight EMA 0.999, checkpoint every 250.
- Micro-batch: 16 on 12 GB (accumulation 64), 64 on the 5090 (accumulation 16, ~23 GB estimated; 32 if it runs out
  of memory). Estimates, not measured: 768 positions, prompt mask on.
- Moving between GPUs: the checkpoint holds nothing machine-specific (weights, AdamW state, EMA on CPU, the
  config, the best score so far). Global batch, schedule and pairs stay; dropout masks differ. Without best/ the
  resumed run keeps the bar from the checkpoint and warns, but that best.pt is gone. `train.compile`: only after
  the benchmark above says grads ok, and never on native Windows.
- Estimate (not measured): ~110 pairs/s on the 5090 (our M2 continuation run: 10,000 x 1,024 in ~25 h), ~13 h;
  60-78 pairs/s on the 4070, 18-24 h (every prompt carries the padding mask, so no flash kernel).
- Overfits? Stop it and export `--generator-run runs/ruby/generator_m21/best/best.pt`.
- The export loads in `continue`, `continue-eval` (with this config: the validation pairs) and `repair-loop`.

### Repair loop

```sh
uv run ncm-train ruby-eval repair-loop --checkpoint-dir artifacts/ruby-m21 --dataset humaneval-rb.jsonl \
  --out completions.jsonl --samples 20 --batch-size 10 --seed 0 --temperature 0.2 --max-repairs 3
uv run ncm-train ruby-eval passk --dataset humaneval-rb.jsonl --completions completions.jsonl --ks 1,10
```

- Prompts over 128 tokens (`--fit-prompt`, default `comments`): whole comment lines dropped from the top,
  keeping the `def` line and one comment line, as the pairs were made; still too long, the last 128 tokens.
  `continue --prompts-jsonl` keeps its old rule (`tokens`) unless given `--fit-prompt comments`. Compare runs made
  with the same rule: it changes the long prompts' completions.
- The meta file records the Ruby and Prism versions. `--pairs-manifest data/ruby-m21/manifest.json` warns when the
  pairs were made with others (when the manifest records them).

- Per sample: complete the prompt (one window, as `continue`), cut at the stop tokens, parse `prompt + cut`
  with Prism. Nothing is run: not the tests, not the examples in the prompt.
- On an error: the repair prompt of the training pairs. Broken code = the `def` line + the completion, column 0,
  no blank lines; Prism's first error in it (by position), N from the `def` line. Over 128 tokens (training never
  had those): lines between the `def` and the error line dropped, N counts the lines shown. The model writes the
  whole method; its body goes after the problem's own prompt.
- Up to `--max-repairs` repairs (at most 1 + max-repairs windows per sample). Kept: the step with the fewest
  errors, the later one on a tie.
- The first completions are `continue`'s with the same seed and batch size.
- Writes `completions.jsonl` (for `passk`), `completions.jsonl.trace.jsonl` (every step: input text and token
  count, raw output, cut text, Prism errors with message, line, column, type, class, decision) and
  `completions.jsonl.meta.json` (windows per problem; plain `continue --samples S` uses S).
