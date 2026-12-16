#!/usr/bin/env bash
# Clone the upstream NCM model code (HazyResearch/ncm, MIT) at the pinned commit into vendor/ncm.
# vendor/ is git-ignored. The checkout is used as a library and is never edited.
#
#   bash scripts/setup.sh                      # clone from GitHub
#   NCM_UPSTREAM_SOURCE=/path/to/ncm bash scripts/setup.sh   # clone from an existing local checkout
#
# To skip this step and use a checkout that already exists somewhere else, set NCM_UPSTREAM=/path/to/ncm
# when running the tools instead (it must be at the same commit; ncm-train warns when it is not).
set -euo pipefail

PINNED_COMMIT="d1acbf2acbac25a790b6c178a9aad1a7e32580a4"
SOURCE="${NCM_UPSTREAM_SOURCE:-https://github.com/HazyResearch/ncm.git}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${NCM_UPSTREAM_TARGET:-$ROOT/vendor/ncm}"   # the override exists for the tests
MARKER="models/quant.py"                            # a file the checkout must contain

if [ -d "$TARGET/.git" ]; then
  current="$(git -C "$TARGET" rev-parse HEAD 2>/dev/null || echo none)"
  if [ "$current" = "$PINNED_COMMIT" ] && [ -f "$TARGET/$MARKER" ]; then
    echo "$TARGET is already at $PINNED_COMMIT"
    exit 0
  fi
  if [ "$current" = "$PINNED_COMMIT" ]; then
    echo "$TARGET is at $PINNED_COMMIT but its files are missing, checking them out"
  else
    # Fetch from the source named now, not from the clone's origin: an earlier attempt may have
    # cloned a source that does not hold the pinned commit.
    echo "$TARGET is at $current, moving it to $PINNED_COMMIT (fetching from $SOURCE)"
    git -C "$TARGET" fetch --quiet "$SOURCE" '+refs/heads/*:refs/remotes/source/*' || true
  fi
else
  mkdir -p "$(dirname "$TARGET")"
  git clone --quiet --no-checkout "$SOURCE" "$TARGET"
fi

if ! git -C "$TARGET" cat-file -e "$PINNED_COMMIT^{commit}" 2>/dev/null; then
  echo "setup failed: $SOURCE does not hold the pinned commit $PINNED_COMMIT." >&2
  echo "Run the script again with a source that holds it (it is fetched into $TARGET), or delete $TARGET first." >&2
  exit 1
fi

# --force also restores files that are missing although HEAD already is the pinned commit.
git -C "$TARGET" -c advice.detachedHead=false checkout --quiet --force --detach "$PINNED_COMMIT"
if [ "$(git -C "$TARGET" rev-parse HEAD)" != "$PINNED_COMMIT" ] || [ ! -f "$TARGET/$MARKER" ]; then
  echo "setup failed: $TARGET is not a complete checkout of $PINNED_COMMIT" >&2
  exit 1
fi
echo "$TARGET checked out at $PINNED_COMMIT"
