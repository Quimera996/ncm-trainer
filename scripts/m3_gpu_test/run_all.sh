#!/usr/bin/env bash
# Every measurement of the first GPU test, in order, each with its own time limit; results in one folder
# (docs/m3-gpu-test.md). A step that fails or times out is recorded and the next one runs. Nothing here rents,
# stops or destroys a machine.
#
#   bash scripts/m3_gpu_test/run_all.sh [--data DIR] [--compressor DIR] [--results DIR]
#                                       [--with-compressor-run] [--only a,b,...]
#   bash scripts/m3_gpu_test/run_all.sh --dry-run DIR     # laptop CPU, on the folder make_dry_run.py made
#
# Steps (--only takes these names): env, compressor-export, bench, gradcheck, runtime, compressor-bench,
# compressor-run (only with --with-compressor-run), summary.
# Results: <results>/env.json, bench.jsonl, gradcheck.jsonl, runtime.jsonl, compressor_bench*.json,
# compressor-run/metrics.jsonl, steps.jsonl (status and seconds per step), logs/<step>.log, summary.md.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HERE="$ROOT/scripts/m3_gpu_test"
cd "$ROOT"

DATA="$HOME/m3test/packed"
COMPRESSOR="$HOME/m3test/compressor-untrained"
RESULTS=""
DRY=""
ONLY=""
COMPRESSOR_RUN=0
BENCH_CONFIG="configs/m3/bench.yaml"
COMPRESSOR_CONFIG="configs/m3/compressor_m3.yaml"
MODEL_M3="configs/m3/model_m3.yaml"
MODEL_M3A="configs/m3/model_m3a.yaml"

while [ $# -gt 0 ]; do
  case "$1" in
    --data) DATA="$2"; shift 2 ;;
    --compressor) COMPRESSOR="$2"; shift 2 ;;
    --results) RESULTS="$2"; shift 2 ;;
    --only) ONLY=",$2,"; shift 2 ;;
    --with-compressor-run) COMPRESSOR_RUN=1; shift ;;
    --dry-run) DRY="$(cd "$2" && pwd)"; shift 2 ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "run_all.sh: unknown argument $1" >&2; exit 2 ;;
  esac
done

# Per-step limits (seconds). The bench and the gradient check get one limit per variant.
T_ENV=900; T_EXPORT=900; T_VARIANT=1500; T_GRAD=1500; T_RUNTIME=3600; T_CBENCH=3600; T_CRUN=10800; T_SUMMARY=300
BENCH_ARGS=()
GRAD_ARGS=(--warmup 1 --steps 1 model.n_layer=4)   # the eager reference has no checkpointing: 4 layers fit at 8k
GRAD_VARIANTS=(m3-2k-b1-off m3-2k-b1-selective m3-2k-b1-full m3-2k-b1-split m3-8k-b1-full m3-8k-b1-split-full)
RUNTIME_ARGS=(--model-file "$MODEL_M3" --prompts 2048,8064 --batches 1,16 --windows 16)
CBENCH_VARIANTS=("eager b256: " "compiled b256: train.compile=true")
CBENCH_ARGS=(--check-grads)
CRUN_ARGS=(train.max_steps=2000 checkpoint.every_steps=1000 checkpoint.keep=1 eval.every_steps=1000)

if [ -n "$DRY" ]; then
  DATA="$DRY/packed"; COMPRESSOR="$DRY/compressor-untrained"
  BENCH_CONFIG="$DRY/configs/bench.yaml"; COMPRESSOR_CONFIG="$DRY/configs/compressor.yaml"
  MODEL_M3="$DRY/configs/model_m3.yaml"
  T_VARIANT=600; T_GRAD=600; T_RUNTIME=600; T_CBENCH=600; T_CRUN=600
  GRAD_ARGS=(--warmup 1 --steps 1 model.n_layer=1)
  RUNTIME_ARGS=(--model-file "$MODEL_M3" --prompts 64,240 --batches 1,4 --windows 8 --max-context 256
                --slide-tokens 64 --device cpu)
  CBENCH_VARIANTS=("eager b8: ")
  CBENCH_ARGS=(--warmup 1 --steps 2 --profile-steps 1)
  CRUN_ARGS=(train.max_steps=20 checkpoint.every_steps=10 checkpoint.keep=1 eval.every_steps=10)
  COMPRESSOR_RUN=1
fi
if [ -n "$DRY" ]; then RESULTS="${RESULTS:-$DRY/results}"; fi
RESULTS="${RESULTS:-$HOME/m3test/results-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$RESULTS/logs" "$RESULTS/scratch/bench" "$RESULTS/scratch/gradcheck" "$RESULTS/scratch/compressor-bench"
STEPS="$RESULTS/steps.jsonl"

# `timeout` is GNU coreutils (the Linux host); macOS may only have gtimeout, else a perl alarm does it.
run_limited() {
  local limit="$1"; shift
  if command -v timeout >/dev/null 2>&1; then timeout --kill-after=60 "$limit" "$@"
  elif command -v gtimeout >/dev/null 2>&1; then gtimeout --kill-after=60 "$limit" "$@"
  else perl -e '$SIG{ALRM} = sub { kill "TERM", -$$; exit 124 }; alarm shift; setpgrp; system @ARGV; exit($? >> 8)' \
         "$limit" "$@"
  fi
}

wanted() { [ -z "$ONLY" ] || [[ "$ONLY" == *",$1,"* ]]; }

# step NAME LIMIT COMMAND...: runs it with its limit, output in logs/NAME.log (and on screen), one line in steps.jsonl
step() {
  local name="$1" limit="$2"; shift 2
  local log="$RESULTS/logs/${name//[^A-Za-z0-9._-]/_}.log" start end rc status
  STEP_OUT_LINES=0
  if [ -n "${STEP_OUT:-}" ] && [ -f "$STEP_OUT" ]; then STEP_OUT_LINES=$(wc -l < "$STEP_OUT"); fi
  echo "=== $(date +%H:%M:%S) $name (limit ${limit}s)"
  start=$(date +%s)
  run_limited "$limit" "$@" 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  end=$(date +%s)
  case "$rc" in 0) status=ok ;; 124|137|142|143) status=timeout ;; *) status=failed ;; esac
  # STEP_OUT: a JSONL file the step appends records to; a record with an error makes the step "partial"
  if [ "$status" = ok ] && [ -n "${STEP_OUT:-}" ] && [ -f "$STEP_OUT" ] \
     && [ "$(wc -l < "$STEP_OUT")" -gt "${STEP_OUT_LINES:-0}" ] \
     && tail -n +"$(( ${STEP_OUT_LINES:-0} + 1 ))" "$STEP_OUT" | grep -q '"error"'; then
    status=partial
  fi
  printf '{"step": "%s", "status": "%s", "exit": %d, "seconds": %d, "log": "%s"}\n' \
    "$name" "$status" "$rc" "$((end - start))" "$log" >> "$STEPS"
  echo "=== $(date +%H:%M:%S) $name: $status in $((end - start)) s"
  return 0
}

skip() {
  printf '{"step": "%s", "status": "skipped", "why": "%s"}\n' "$1" "$2" >> "$STEPS"
  echo "=== $1: skipped ($2)"
}

[ -d "$DATA/train" ] || { echo "run_all.sh: no packed data at $DATA (train/, validation/)" >&2; exit 2; }
BENCH_DATA=("data.train=[$DATA/train]" "data.valid=[$DATA/validation]" "tokenizer.path=$COMPRESSOR/tokenizer.pt")
TRAIN_PASSES=$(ls -d "$DATA"/train/*/pass-* | paste -sd, -)
VALID_PASSES=$(ls -d "$DATA"/validation/*/pass-* | paste -sd, -)
COMPRESSOR_DATA=("data.packed.train=[$TRAIN_PASSES]" "data.packed.valid=[$VALID_PASSES]")
git rev-parse HEAD > "$RESULTS/commit.txt" 2>/dev/null || echo unknown > "$RESULTS/commit.txt"
git status --short > "$RESULTS/worktree.txt" 2>/dev/null || true
echo "results: $RESULTS"

# 1. the host: versions, GPU, BF16 matmul, compiled FlexAttention against SDPA (exit 1 = Flex broken)
if wanted env; then step env "$T_ENV" uv run python "$HERE/gpu_check.py" --out "$RESULTS/env.json"; fi

# 2. the untrained 32k compressor (speed only), made on the host: nothing to upload
if wanted compressor-export; then
  if [ -f "$COMPRESSOR/tokenizer.pt" ]; then skip compressor-export "$COMPRESSOR/tokenizer.pt exists"
  else step compressor-export "$T_EXPORT" uv run python "$HERE/make_untrained_compressor.py" \
         --config "$COMPRESSOR_CONFIG" --out "$COMPRESSOR"; fi
fi

# Flex on this host (env.json from step 1): ok, broken (CUDA but the compiled Flex check failed) or unknown
FLEX=$(python3 -c "
import json, sys
try:
    env = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    print('unknown'); sys.exit()
flex = env.get('flex')
print('unknown' if not isinstance(flex, dict) else ('ok' if flex.get('ok') else 'broken'))" "$RESULTS/env.json")
echo "FlexAttention on this host: $FLEX"

# The variants with their attention, split ones first (they run even when Flex is broken)
list_variants() {   # NAMES...: "name attention" lines of the bench config's variants (all when no names)
  uv run python -c "
import sys
from ncm_train.repo_benchmark import variant_config, variant_list
config, names, overrides = sys.argv[1], [n for n in sys.argv[2].split(',') if n], sys.argv[3:]
def attention(variant):
    try:
        return str(variant_config(config, variant, overrides).train.attention)
    except Exception:  # a bad variant still runs: its m3-bench process records the error
        return 'unknown'
rows = [(v['name'], attention(v)) for v in variant_list(config, names or None)]
for name, attention in sorted(rows, key=lambda r: r[1] != 'split'):
    print(name, attention)" "$BENCH_CONFIG" "$1" "${BENCH_DATA[@]}"
}

# run_variants STEP_PREFIX LIMIT OUT NAMES -- EXTRA ARGS...: one m3-bench process per variant
run_variants() {
  local prefix="$1" limit="$2" out="$3" names="$4"; shift 4
  local listing
  if ! listing=$(list_variants "$names"); then
    printf '{"step": "%s", "status": "failed", "why": "listing the variants of %s failed"}\n' \
      "$prefix" "$BENCH_CONFIG" >> "$STEPS"
    echo "=== $prefix: listing the variants failed"
    return 0
  fi
  while read -r variant attention; do
    [ -n "$variant" ] || continue
    if [ "$FLEX" = broken ] && { [ "$attention" = flex ] || [ "$prefix" = gradcheck ]; }; then
      skip "$prefix-$variant" "FlexAttention failed its check on this host (env.json)"
      continue
    fi
    STEP_OUT="$out" step "$prefix-$variant" "$limit" uv run ncm-train m3-bench --config "$BENCH_CONFIG" \
      --variant "$variant" --run-dir "$RESULTS/scratch/$prefix" --out "$out" "$@" "${BENCH_DATA[@]}"
  done <<< "$listing"
}

# 3. the bench: every variant of the bench config, one process and one time limit each
if wanted bench; then
  run_variants bench "$T_VARIANT" "$RESULTS/bench.jsonl" "" ${BENCH_ARGS[@]+"${BENCH_ARGS[@]}"}
fi

# 4. gradients of compile / checkpointing / the split fallback (its CUDA kernel) against the eager reference
#    (compiled FlexAttention on CUDA: broken Flex = nothing to compare with), on a 4-layer cut of M3 so the
#    reference (no checkpointing) fits at 8k
if wanted gradcheck; then
  run_variants gradcheck "$T_GRAD" "$RESULTS/gradcheck.jsonl" "$(IFS=,; echo "${GRAD_VARIANTS[*]}")" \
    --check-grads "${GRAD_ARGS[@]}"
fi

# 5. runtime inference speed: KV cache, 2k prompt (no slide) and full 8,064 prompt (slides), batch 1 and 16
if wanted runtime; then
  step runtime "$T_RUNTIME" uv run python "$HERE/runtime_speed.py" "${RUNTIME_ARGS[@]}" \
    --tokenizer "$COMPRESSOR/tokenizer.pt" --out "$RESULTS/runtime.jsonl"
fi

# 6. compressor at 32k: windows/s and memory, eager and compiled (compiled gradients checked against eager)
if wanted compressor-bench; then
  CBENCH_LIST=()
  for v in "${CBENCH_VARIANTS[@]}"; do CBENCH_LIST+=(--variant "$v"); done
  step compressor-bench "$T_CBENCH" uv run ncm-train benchmark --config "$COMPRESSOR_CONFIG" "${CBENCH_LIST[@]}" \
    "${CBENCH_ARGS[@]}" --run-dir "$RESULTS/scratch/compressor-bench" --out "$RESULTS/compressor_bench.json" \
    "${COMPRESSOR_DATA[@]}"
fi

# 7. optional: the compressor's first 2,000 updates of the real recipe (~1.5 h), for its metrics at update 2,000
if wanted compressor-run; then
  if [ "$COMPRESSOR_RUN" = 1 ]; then
    step compressor-run "$T_CRUN" uv run ncm-train tokenizer --config "$COMPRESSOR_CONFIG" \
      run_dir="$RESULTS/compressor-run" "${CRUN_ARGS[@]}" "${COMPRESSOR_DATA[@]}"
    rm -rf "$RESULTS/compressor-run/checkpoints"   # ~0.7 GB each, not needed: the metrics are the result
  else skip compressor-run "not asked (--with-compressor-run)"; fi
fi

# 8. the summary: one markdown table per measurement, and projected GPU-hours
if wanted summary; then
  step summary "$T_SUMMARY" uv run python "$HERE/summarise.py" "$RESULTS" --out "$RESULTS/summary.md"
fi
rm -rf "$RESULTS/scratch"
echo "done: $RESULTS"
