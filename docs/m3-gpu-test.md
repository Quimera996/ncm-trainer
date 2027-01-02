# M3: first GPU test

A benchmark on one rented RTX 5090, not training. It measures what the M3 plan needs before any long run:

- generator speed and memory, M3 and M3a, at 2k and 8k: tokens/s, windows/s, time per micro-step (data, codes,
  layout and mask, forward, backward, optimizer), peak memory, out of memory;
- checkpointing off / selective / full, micro-batch 1 and 2, compiled vs eager;
- FlexAttention vs the split fallback, the Flex compile time, and the gradients of compile, checkpointing and the
  split kernel against the eager reference;
- runtime inference speed with the KV cache: 2k prompt (no slide) and full 8k prompt (slides), batch 1 and 16;
- the compressor at 32k: windows/s and memory; optionally its first 2,000 updates.

Time: ~3-4.5 h expected, 8 h budget. Scripts: `scripts/m3_gpu_test/`. Results: JSON files plus one `summary.md` with
projected GPU-hours for the M3 plan.

## 1. Before renting (local)

```sh
# a. the dry run: every step on CPU with tiny synthetic data (~1 min, < 0.5 GB)
uv run python scripts/m3_gpu_test/make_dry_run.py --out /tmp/m3-dry
bash scripts/m3_gpu_test/run_all.sh --dry-run /tmp/m3-dry
cat /tmp/m3-dry/results/summary.md   # numbers mean nothing; every step must say ok

# b. the code: one git bundle (the branch, plus a snapshot commit of uncommitted work)
bash scripts/m3_gpu_test/pack_code.sh ncm-trainer.bundle

# c. the data subset (section 4), on the machine that holds the packed output
uv run python scripts/m3_gpu_test/data_subset.py --packed <packed> --out subset.txt
```

- The dry run skips the CUDA-only parts (GPU check, the flex variant fails alone and the others run).
- Tests: `uv run pytest -q tests/test_m3_gpu_test.py tests/test_repo_trainer.py`.

### Staging on Hugging Face first

Everything the host needs goes into a private Hugging Face dataset repo before renting. The host then pulls it at
100+ MB/s. Nothing is installed from PyPI and nothing is uploaded from home while the GPU is billed.

| Path in the repo | What |
|---|---|
| `m3/env/requirements.txt` | `uv export --frozen --all-extras --group dev --no-hashes --no-emit-project` |
| `m3/env/extra.txt` | `huggingface_hub==2.9.0`, `hatchling`, `editables` (the last two: `pip install -e .` builds offline) |
| `m3/env/wheels/` | every wheel for both lists and their dependencies, Linux x86_64, CPython 3.12 |
| `m3/packed/` | the packed data, the layout `run_all.sh --data` reads |
| `m3/code/ncm-trainer.bundle` | `pack_code.sh` output (branch `gpu-test`) |
| `m3/tokenizer/` | the 32k BPE files (`bpe_vocab_32768.pickle`, `bpe_merges_32768.pickle`, ...); linked as `data/m3/tokenizer` in the checkout |
| `m3/code/host_setup_hf.sh` | a copy of `scripts/m3_gpu_test/host_setup_hf.sh`, so the host can fetch it |
| `m3/code/ncm-upstream.bundle` | optional: upstream NCM with the pinned commit; without it `scripts/setup.sh` clones from GitHub |

```sh
# on a Linux x86_64 machine, in the repo: the wheelhouse
mkdir -p staging/m3/env staging/m3/code
uv export --frozen --all-extras --group dev --no-hashes --no-emit-project > staging/m3/env/requirements.txt
printf 'huggingface_hub==2.9.0\nhatchling\neditables\n' > staging/m3/env/extra.txt
uvx --python 3.12 pip wheel --no-deps -r staging/m3/env/requirements.txt -w staging/m3/env/wheels
uvx --python 3.12 pip wheel -r staging/m3/env/extra.txt -c staging/m3/env/requirements.txt -w staging/m3/env/wheels
# code, data, then one upload (resumable)
cp -al <packed> staging/m3/packed    # hard links, no second copy
cp -r <tokenizer dir> staging/m3/tokenizer
bash scripts/m3_gpu_test/pack_code.sh staging/m3/code/ncm-trainer.bundle
cp scripts/m3_gpu_test/host_setup_hf.sh staging/m3/code/
git -C <ncm checkout> bundle create "$PWD/staging/m3/code/ncm-upstream.bundle" --all   # optional
hf upload <repo> staging . --repo-type dataset --private
```

After renting (section 2), this replaces sections 3 and 4. On the host, inside tmux (`tmux new -s setup`):

```sh
read -rsp 'HF token: ' HF_TOKEN; export HF_TOKEN; cd ~
printf 'Authorization: Bearer %s\n' "$HF_TOKEN" | curl -fsSL -H @- -o host_setup_hf.sh \
  https://huggingface.co/datasets/<repo>/resolve/main/m3/code/host_setup_hf.sh
bash host_setup_hf.sh --repo <repo> 2>&1 | tee setup.log     # ~10 min, data included
```

- It installs system tools, uv and Python 3.12, clones the bundle to `~/m3test/ncm-trainer`, builds `.venv` from the
  wheelhouse only (`--offline --no-index`: a missing wheel fails here), checks that `uv run` needs nothing more,
  clones upstream NCM, fetches the data to `~/m3test/hf/m3/packed` (`~/m3test/packed` links to it), then runs the GPU
  check. Times per step at the end.
- Parts: `--code`, `--env`, `--data`. Every file is checked against the Hub's sha256 or git id; a re-run fetches only
  what is missing or changed. A refused request or a full disk stops it at once. `--expect-sm sm_120` refuses a wrong
  GPU. `--dry-run` prints the commands.
- Then section 5.

## 2. Choose the offer

```sh
vastai search offers 'gpu_name=RTX_5090 num_gpus=1 gpu_ram>=32 cuda_vers>=13.0 disk_space>=150 \
  inet_up>=200 inet_down>=500 reliability>0.98 verified=true rentable=true' -o 'dph+'
vastai create instance <offer id> --image <Ubuntu 24.04 CUDA image, e.g. nvidia/cuda 13.x devel> --disk 150 --ssh --direct
vastai show instance <instance id> --raw   # public_ipaddr, ports["22/tcp"][0].HostPort: the DIRECT ip and port
```

- RTX 5090, one GPU, 32 GB.
- `cuda_vers >= 13.0`: the driver's CUDA. The locked torch (2.15) is built with CUDA 13.2; an older driver cannot run it.
- Disk >= 150 GB: the test needs ~30-40 GB (data, wheels, venv); the rest is margin for a later run on the same host.
- Upload speed: good `inet_up` / `inet_down`; the data upload runs at the local upload speed anyway.
- Image: any Ubuntu image with ssh (check the tag exists on the day); uv brings Python and torch. The CUDA toolkit
  in the image is not used.
- Use the direct ip and port everywhere below (HOST, PORT). The provider's ssh proxy is slow.
- ssh still refused ~5 min after "running": destroy it (section 7) and pick another offer.
- ssh warns the host key changed (providers reuse ip:port): `ssh-keygen -R "[$HOST]:$PORT"`, then connect again.

## 3. Set up (~15-25 min)

```sh
ssh -p $PORT root@$HOST 'mkdir -p m3test'
scp -P $PORT ncm-trainer.bundle scripts/m3_gpu_test/host_setup.sh root@$HOST:m3test/
ssh -p $PORT root@$HOST
# on the host: inside tmux, so a dropped connection does not stop it
command -v tmux || (apt-get update -qq && apt-get install -y -qq tmux)
tmux new -s setup 'bash ~/m3test/host_setup.sh 2>&1 | tee ~/m3test/setup.log'
# detach: ctrl-b d. Back: tmux attach -t setup. After: tail ~/m3test/setup.log
```

`host_setup.sh` installs zstd (the packed parts are read through it), git, gcc (Triton), uv; clones the bundle into
`~/m3test/ncm-trainer` (branch `gpu-test`); runs `uv sync --all-extras --group dev` plus `huggingface_hub`, so nothing
is missing later; clones upstream NCM at the pinned commit; checks torch, CUDA (the GPU must be sm_120 and torch must
have sm_120 kernels) and a compiled FlexAttention forward and backward against SDPA (`~/m3test/env-setup.json`).

- Flex check failed: `run_all.sh` skips the flex variants and the gradient check (its reference is flex). The split
  variants still run, and the test is still worth finishing.
- torch sees no GPU: wrong driver or a broken host. Destroy and pick another offer.

## 4. Data (~2 min; ~12 min with the compressor run)

The loaders refuse a partial pass set (`parts_order`: every pass, every part in the manifests). So the host gets
every pass manifest unchanged, and only the part files the test reads. `data_subset.py` computes them with the
loaders' own code: the bench's warm-up + timed updates (one group of `data.buffer_parts` = 4 parts), the compressor
bench's 35 updates (its sliding buffer of 8 parts). Training's checks are untouched: full manifests, so the same part
order, counts and data budget. A part the plan missed is not there and fails loudly.

```sh
# where the packed output is: the list, and a copy of just those files
uv run python scripts/m3_gpu_test/data_subset.py --packed <packed> --out subset.txt
# with the optional compressor run: its 2,000 updates and its evaluation
uv run python scripts/m3_gpu_test/data_subset.py --packed <packed> --out subset.txt \
  --compressor-steps 2000 --compressor-eval

# upload: tar + zstd -3, 100 MB chunks, 4 scp streams to the direct port, SHA-256 checked on the host
bash scripts/m3_gpu_test/upload.sh $HOST $PORT /root/m3test/packed --base <packed> --files-from subset.txt
```

| What | Size | Where it comes from |
|---|---:|---|
| code bundle | ~1 MB | `pack_code.sh` |
| all pass manifests | ~5 MB | the packed output |
| bench parts (4) | ~47 MB | `data_subset.py` |
| compressor bench parts (~9) | ~105 MB | `data_subset.py` |
| + compressor run (~88 train parts + validation parts) | ~1-1.4 GB | `--compressor-steps 2000 --compressor-eval` |
| untrained 32k compressor | 0 (made on the host, 0.3 GB) | `make_untrained_compressor.py` |

Part: 2,048 sequences x 8,192 tokens, ~11.5 MB after zstd. Sizes are printed by `data_subset.py` (from the manifests).

Packing not finished yet (no manifests): option B, a stand-in. `make_standin.py` copies the first parts the packer
has already verified (its `progress.json`) into a one-pass packing of its own, plus a stand-in validation split:

```sh
uv run python scripts/m3_gpu_test/make_standin.py --source <packed>/train/code/pass-0 --seq-len 8192 \
  --train-parts 16 --valid-parts 2 --out standin
uv run python scripts/m3_gpu_test/data_subset.py --packed standin --out subset.txt
```

- Real sequences (tokens, doc boundaries, r_0), so speed and the mask's sparsity are real. One stream only.
- Speed only. Never train on it.

The compressor: speed does not depend on its weights, so an untrained export of the 32k architecture stands in for the
trained one. `run_all.sh` makes it on the host (`make_untrained_compressor.py`, seeded, ~10 s). Nothing in the test
decodes text: no BPE files needed.

## 5. Run (~2.5 h; ~4 h with the compressor run)

```sh
ssh -p $PORT root@$HOST
tmux new -s m3
cd ~/m3test/ncm-trainer
bash scripts/m3_gpu_test/run_all.sh --data ~/m3test/packed --results ~/m3test/results --with-compressor-run
# detach: ctrl-b d. Back: tmux attach -t m3. Progress: tail ~/m3test/results/steps.jsonl
```

Each step has its own time limit; a step that fails, runs out of memory or times out is recorded and the next runs.
The bench and the gradient check run one process per variant, split variants first (they run even when Flex is
broken). In `steps.jsonl` a variant that ran but ended with an error record (out of memory) is `partial`.

| Step | What | Expected | Limit |
|---|---|---:|---:|
| env | versions, GPU, BF16 matmul, compiled Flex vs SDPA | ~2 min | 15 min |
| compressor-export | the untrained 32k compressor | ~1 min | 15 min |
| bench | 11 variants of `configs/m3/bench.yaml`: 3 warm-up + 10 timed updates each | ~70-90 min | 25 min each |
| gradcheck | 6 variants, `--check-grads`, 4-layer cut of M3 (the eager reference has no checkpointing) | ~20-30 min | 25 min each |
| runtime | M3, prompts 2,048 and 8,064, batch 1 and 16, 16 windows each | ~5-10 min | 60 min |
| compressor-bench | 32k compressor, eager and compiled, batch 256, compiled grads checked | ~5-10 min | 60 min |
| compressor-run | optional: first 2,000 updates of the real recipe, eval at 1,000 and 2,000 | ~90 min | 3 h |
| summary | `summary.md` | seconds | 5 min |

Bench variants (`configs/m3/bench.yaml`):

| Variant | Model | Seq | Micro-batch | Attention | Checkpointing | Compile |
|---|---|---:|---:|---|---|---|
| m3-2k-b1-off | M3 | 2,048 | 1 | flex | off | yes |
| m3-2k-b1-selective | M3 | 2,048 | 1 | flex | selective | yes |
| m3-2k-b1-full | M3 | 2,048 | 1 | flex | full | yes |
| m3-2k-b2-selective | M3 | 2,048 | 2 | flex | selective | yes |
| m3-2k-b1-off-eager | M3 | 2,048 | 1 | flex | off | no |
| m3-8k-b1-full | M3 | 8,192 | 1 | flex | full | yes |
| m3-8k-b1-selective | M3 | 8,192 | 1 | flex | selective | yes |
| m3-2k-b1-split | M3 | 2,048 | 1 | split | selective | yes |
| m3-8k-b1-split-full | M3 | 8,192 | 1 | split | full | yes |
| m3a-2k-b2-off | M3a | 2,048 | 2 | flex | off | yes |
| m3a-8k-b1-full | M3a | 8,192 | 1 | flex | full | yes |

- Expected times are estimates: compile of a 22-layer model with FlexAttention ~2-5 min per variant, an 8k update
  of 4 x 8,192 tokens ~15 s at the design's rates.
- Out of memory is a result (m3-2k-b1-off is expected to be tight at ~27 GB; m3-8k-b1-selective may not fit).
- One step again: `run_all.sh ... --only runtime` (names in the table). Results append; the summary takes the last
  record of each variant.
- Split kernel check: run `scripts/m3_gpu_test/split_check.py` once under `compute-sanitizer --tool memcheck` (command
  in its docstring), then rerun the bench and gradcheck of m3-2k-b1-split and m3-8k-b1-split-full.

## 6. Results

```sh
# local, before anything is destroyed
bash scripts/m3_gpu_test/fetch_results.sh $HOST $PORT /root/m3test/results results/
cat results/results/summary.md
```

| File | What |
|---|---|
| `summary.md` | all tables and the projected GPU-hours (`summarise.py`) |
| `env.json` | versions, GPU, BF16 matmul TFLOPS, the Flex check |
| `bench.jsonl` | one record per variant: tokens/s, windows/s, ms per part, micro-step, optimizer and EMA ms, every update's time, compile s, recompiles / graph breaks, peak allocated and reserved GB, or its error |
| `gradcheck.jsonl` | `grad_max_rel` per variant (or `grad_check_error`) |
| `runtime.jsonl` | windows/s, ms per window step, prefill s, slides, peak GB per case |
| `compressor_bench.json` | compressor windows/s, peak GB, compiled grads |
| `compressor-run/metrics.jsonl` | optional: the compressor's losses and evals |
| `steps.jsonl`, `logs/` | status, seconds and output of every step |

- Projection: the bench steps the optimizer every 4 micro-batches; training every G / b (G = 256 sequences at 2k,
  64 at 8k). So a training update is projected as G / b x micro-step + optimizer + one weight-EMA update in host memory
  (all three measured per variant), and hours = tokens / that rate, then +15-25 % overhead. Budgets: M3 G1 15.5B
  tokens at 2k + G2 2.7B at 8k; M3a 3B (split 85 / 15 as M3's); position A/B 2 x 0.5B at 2k on M3a; compressor
  30,000 x 4,096 windows (that one conservative: its benchmark steps the optimizer after every micro-batch).
- Each phase uses the fastest eligible variant: grads passed (its own check, or the check of the variant on the same
  attention / checkpointing / compile path) and peak reserved memory below 93 % of the GPU's. If none is eligible,
  the fastest that ran is used and marked NOT eligible.
- `grad rel` above 0.01: look before trusting that variant.
- Data share (median) above 2 %: the loader needs a look (the bench has no prefetch, so this is an upper bound).
- Recompiles or graph breaks in a compiled variant: note them; a recompile inside training costs minutes each.
- Re-run the summary locally: `uv run python scripts/m3_gpu_test/summarise.py results/results`.

## 7. Teardown

- [ ] `summary.md` and every JSON file are on the local disk and open (`fetch_results.sh`).
- [ ] Nothing else is needed from the host (the test writes no checkpoints worth keeping).
- [ ] Destroy by hand, never from a script left running: `echo y | vastai destroy instance <instance id>`.
- [ ] `vastai show instances` lists nothing.
- [ ] Note the hours used next to the results.
