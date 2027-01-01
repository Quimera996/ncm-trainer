#!/usr/bin/env bash
# The trainer code for the GPU host as one git bundle (docs/m3-gpu-test.md, "Code").
#
#   bash scripts/m3_gpu_test/pack_code.sh [OUT.bundle]      # default: ncm-trainer.bundle in the current folder
#
# The bundle holds the current branch and, when the working tree has changes (committed or not, untracked files
# included, .gitignore respected), one snapshot commit on top of it made with a temporary index: the branch, the
# index and the working tree are not touched. The host checks out `gpu-test`. The snapshot's id is printed and
# written next to the bundle (.commit); run_all.sh records the id it runs on.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$(cd "$(dirname "${1:-ncm-trainer.bundle}")" && pwd)/$(basename "${1:-ncm-trainer.bundle}")"
cd "$ROOT"

ref="refs/heads/gpu-test"
if git show-ref --verify --quiet "$ref"; then
  echo "pack_code.sh: a branch gpu-test already exists here; rename it first (this script makes and deletes it)" >&2
  exit 1
fi
index=$(mktemp)
made_ref=0
cleanup() { rm -f "$index"; if [ "$made_ref" = 1 ]; then git update-ref -d "$ref" 2>/dev/null || true; fi; }
trap cleanup EXIT
trap 'exit 130' INT TERM   # runs the EXIT trap: the temporary branch never stays behind

head_commit=$(git rev-parse HEAD)
commit="$head_commit"
# never the script's own outputs (also in .gitignore), wherever they were written
EXCLUDE=(':(exclude,glob)**/*.bundle' ':(exclude,glob)**/*.bundle.commit' ':(exclude,glob)**/subset*.txt')
if [ -n "$(git status --porcelain -- . "${EXCLUDE[@]}")" ]; then
  cp "$(git rev-parse --git-path index)" "$index"
  GIT_INDEX_FILE="$index" git add -A -- . "${EXCLUDE[@]}"
  tree=$(GIT_INDEX_FILE="$index" git write-tree)
  commit=$(git commit-tree "$tree" -p "$head_commit" -m "GPU test snapshot of the working tree on $head_commit")
  echo "working tree has changes: snapshot commit $commit on top of $head_commit"
fi
made_ref=1
git update-ref "$ref" "$commit"
git bundle create "$OUT" "$ref" >/dev/null 2>&1
git update-ref -d "$ref"
made_ref=0
git bundle verify "$OUT" >/dev/null
echo "$commit" > "$OUT.commit"
echo "bundle: $OUT ($(du -h "$OUT" | cut -f1)), branch gpu-test at $commit"
