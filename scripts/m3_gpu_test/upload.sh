#!/usr/bin/env bash
# Upload files to the rented host fast (docs/m3-gpu-test.md, "Data"): one tar, zstd -T0 -3, split into chunks,
# the chunks sent by several scp streams at once to the host's DIRECT ip and port (the provider's ssh proxy is
# slow), then checked (SHA-256) and unpacked on the host. Nothing secret is stored here: the key is your ssh config's
# or SSH_KEY's.
#
#   bash scripts/m3_gpu_test/upload.sh HOST PORT REMOTE_DIR --base DIR --files-from LIST
#   bash scripts/m3_gpu_test/upload.sh HOST PORT REMOTE_DIR --base DIR PATH [PATH ...]
#
#   HOST, PORT   the instance's direct public ip and its port mapped to 22 (vastai show instance ID --raw:
#                public_ipaddr, ports["22/tcp"][0].HostPort)
#   REMOTE_DIR   where the files land on the host (made), keeping their paths relative to --base
#   --files-from a list of paths relative to --base (data_subset.py --out)
# Environment: SSH_USER (root), SSH_KEY (a private key file, optional), STREAMS (4), CHUNK (100m), KEEP=1 keeps
# the local archive in $WORK (default: a temporary folder).
set -euo pipefail

[ $# -ge 4 ] || { sed -n '2,17p' "$0"; exit 2; }
HOST="$1"; PORT="$2"; REMOTE="$3"; shift 3
BASE=""; LIST=""; ITEMS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --base) BASE="$2"; shift 2 ;;
    --files-from) LIST="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; shift 2 ;;
    *) ITEMS+=("$1"); shift ;;
  esac
done
# REMOTE goes into commands run on the host: plain path characters only, no "..", no "~" (give /root/... or a path
# relative to the login's home)
if ! [[ "$REMOTE" =~ ^[A-Za-z0-9._/-]+$ ]] || [[ "$REMOTE" == *..* ]]; then
  echo "upload.sh: REMOTE_DIR must be a plain path (letters, digits, . _ - /, no ..): $REMOTE" >&2; exit 2
fi
[ -n "$BASE" ] || { echo "upload.sh: --base is required" >&2; exit 2; }
[ -n "$LIST" ] || [ ${#ITEMS[@]} -gt 0 ] || { echo "upload.sh: nothing to upload" >&2; exit 2; }
USER_AT="${SSH_USER:-root}@$HOST"
STREAMS="${STREAMS:-4}"
CHUNK="${CHUNK:-100m}"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ConnectTimeout=20)
[ -n "${SSH_KEY:-}" ] && SSH_OPTS+=(-i "$SSH_KEY" -o IdentitiesOnly=yes)
WORK="${WORK:-$(mktemp -d)}"
mkdir -p "$WORK"
[ "${KEEP:-0}" = 1 ] || trap 'rm -rf "$WORK"' EXIT

TAR_FLAGS=()   # macOS tar: no AppleDouble files or extended attributes in the archive (the host's tar warns)
if tar --version 2>/dev/null | grep -q bsdtar; then TAR_FLAGS=(--no-mac-metadata --no-xattrs); fi
export COPYFILE_DISABLE=1
echo "packing $([ -n "$LIST" ] && wc -l < "$LIST" | tr -d ' ' || echo ${#ITEMS[@]}) path(s) from $BASE"
if [ -n "$LIST" ]; then
  tar ${TAR_FLAGS[@]+"${TAR_FLAGS[@]}"} -C "$BASE" -cf - -T "$LIST" | zstd -T0 -3 -q -o "$WORK/payload.tar.zst"
else
  tar ${TAR_FLAGS[@]+"${TAR_FLAGS[@]}"} -C "$BASE" -cf - "${ITEMS[@]}" | zstd -T0 -3 -q -o "$WORK/payload.tar.zst"
fi
SUM=$( (command -v sha256sum >/dev/null && sha256sum "$WORK/payload.tar.zst" || shasum -a 256 "$WORK/payload.tar.zst") \
      | cut -d' ' -f1)
(cd "$WORK" && split -b "$CHUNK" payload.tar.zst chunk.)   # macOS split has no -n: sizes, not counts
CHUNKS=("$WORK"/chunk.*)
echo "archive $(du -h "$WORK/payload.tar.zst" | cut -f1), ${#CHUNKS[@]} chunk(s), $STREAMS streams -> $USER_AT:$PORT"
ssh -p "$PORT" "${SSH_OPTS[@]}" "$USER_AT" "mkdir -p '$REMOTE/.upload' && rm -f '$REMOTE/.upload/'chunk.*"
# send, then ask the host for every chunk's size, and resend only the missing or short ones (up to 3 rounds)
start=$(date +%s)
pending=("${CHUNKS[@]}")
for round in 1 2 3; do
  printf '%s\n' "${pending[@]}" | xargs -P "$STREAMS" -I{} \
    scp -q -P "$PORT" "${SSH_OPTS[@]}" {} "$USER_AT:$REMOTE/.upload/" || true
  remote_sizes=$(ssh -p "$PORT" "${SSH_OPTS[@]}" "$USER_AT" \
    "cd '$REMOTE/.upload' && for f in chunk.*; do [ -f \"\$f\" ] && echo \"\$f \$(wc -c < \"\$f\" | tr -d ' ')\"; done" \
    || true)
  pending=()
  for chunk in "${CHUNKS[@]}"; do
    size=$(wc -c < "$chunk" | tr -d ' ')
    echo "$remote_sizes" | grep -qx "$(basename "$chunk") $size" || pending+=("$chunk")
  done
  [ ${#pending[@]} -eq 0 ] && break
  echo "round $round: ${#pending[@]} chunk(s) missing or short on the host, sending them again"
done
[ ${#pending[@]} -eq 0 ] || { echo "upload.sh: ${#pending[@]} chunk(s) failed after 3 rounds" >&2; exit 1; }
echo "sent in $(( $(date +%s) - start )) s; checking and unpacking on the host"
ssh -p "$PORT" "${SSH_OPTS[@]}" "$USER_AT" bash -s <<REMOTE_SCRIPT
set -euo pipefail
cd '$REMOTE/.upload'
cat chunk.* > payload.tar.zst
echo '$SUM  payload.tar.zst' | sha256sum -c --quiet
zstd -d -q -c payload.tar.zst | tar -C '$REMOTE' -xf -
cd ..
rm -rf .upload
echo "unpacked into $REMOTE"
REMOTE_SCRIPT
