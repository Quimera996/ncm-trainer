#!/usr/bin/env bash
# Copy a results folder back from the host (docs/m3-gpu-test.md, "Results"). Small (JSON, logs, markdown), so one
# ssh stream is enough. Run it before anything is destroyed.
#
#   bash scripts/m3_gpu_test/fetch_results.sh HOST PORT REMOTE_RESULTS_DIR [LOCAL_DIR]   # default LOCAL_DIR: results/
# Environment: SSH_USER (root), SSH_KEY (optional).
set -euo pipefail

[ $# -ge 3 ] || { sed -n '2,7p' "$0"; exit 2; }
HOST="$1"; PORT="$2"; REMOTE="${3%/}"; LOCAL="${4:-results}"
if ! [[ "$REMOTE" =~ ^[A-Za-z0-9._/-]+$ ]] || [[ "$REMOTE" == *..* ]]; then
  echo "fetch_results.sh: REMOTE_RESULTS_DIR must be a plain path (letters, digits, . _ - /, no ..): $REMOTE" >&2
  exit 2
fi
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ConnectTimeout=20)
[ -n "${SSH_KEY:-}" ] && SSH_OPTS+=(-i "$SSH_KEY" -o IdentitiesOnly=yes)
mkdir -p "$LOCAL"
ssh -p "$PORT" "${SSH_OPTS[@]}" "${SSH_USER:-root}@$HOST" \
  "tar -C '$(dirname "$REMOTE")' -czf - '$(basename "$REMOTE")'" | tar -C "$LOCAL" -xzf -
echo "copied into $LOCAL/$(basename "$REMOTE"):"
ls -la "$LOCAL/$(basename "$REMOTE")"
