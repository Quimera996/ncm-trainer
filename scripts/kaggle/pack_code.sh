#!/usr/bin/env bash
# Build the files of the Kaggle dataset <your-kaggle-user>/ncm-trainer-code from this checkout
# (replace <your-kaggle-user> here and in the kernels' kernel-metadata.json with your Kaggle user name):
#   ncm-trainer.tgz   this repo's code; the Kaggle kernels unpack it into /kaggle/working/ncm-trainer
#   ncm-upstream.tgz  the upstream checkout vendor/ncm (pinned commit, with its .git so runs record
#                     the commit); unpacked into ncm-trainer/vendor/ncm
# and a dataset-metadata.json when OUT_DIR has none. A new dataset version replaces all its files, so
# both archives are always built.
#
#   bash scripts/kaggle/pack_code.sh OUT_DIR
#   kaggle datasets version -p OUT_DIR -m "code at $(git rev-parse --short HEAD)"
set -euo pipefail
out=${1:?usage: bash scripts/kaggle/pack_code.sh OUT_DIR}
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$out"
[ -f "$root/vendor/ncm/models/quant.py" ] || { echo "no upstream checkout in $root/vendor/ncm (bash scripts/setup.sh)" >&2; exit 1; }
export COPYFILE_DISABLE=1  # macOS tar: no ._* AppleDouble files
tar czf "$out/ncm-trainer.tgz" -C "$root" --exclude __pycache__ --exclude '*.pyc' --exclude .DS_Store \
  src tests configs scripts licenses docs pyproject.toml README.md LICENSE NOTICE .python-version cloud
tar czf "$out/ncm-upstream.tgz" -C "$root/vendor/ncm" --exclude __pycache__ --exclude .DS_Store .
if [ ! -f "$out/dataset-metadata.json" ]; then
  cat > "$out/dataset-metadata.json" <<'JSON'
{
  "title": "ncm-trainer-code",
  "id": "<your-kaggle-user>/ncm-trainer-code",
  "licenses": [{"name": "other"}]
}
JSON
fi
ls -l "$out"
