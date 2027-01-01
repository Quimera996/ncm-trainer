#!/usr/bin/env bash
# Set up the rented GPU host for the first GPU test (docs/m3-gpu-test.md, "Set up"). Run ON THE HOST, after the
# bundle from pack_code.sh has been copied to <work>/ncm-trainer.bundle:
#
#   bash host_setup.sh [WORK]   # default WORK: ~/m3test; the code goes to WORK/ncm-trainer
#
# Run it inside tmux (docs/m3-gpu-test.md, section 3): a dropped ssh connection must not stop it.
#
# System packages (zstd: the packed parts are read through the zstd tool; git; a C compiler for Triton), uv, the
# code from the bundle (branch gpu-test), every dependency group the trainer uses (a missing package must fail here,
# not hours later), the upstream NCM checkout, and a check of torch, CUDA and FlexAttention (gpu_check.py).
set -euo pipefail

WORK="${1:-$HOME/m3test}"
mkdir -p "$WORK"
cd "$WORK"

need=()
for tool in zstd git gcc tmux curl; do command -v "$tool" >/dev/null 2>&1 || need+=("$tool"); done
if [ ${#need[@]} -gt 0 ]; then
  packages=("${need[@]/gcc/build-essential}")
  echo "installing ${packages[*]}"
  SUDO=""; [ "$(id -u)" = 0 ] || SUDO="sudo"
  $SUDO apt-get update -qq && $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${packages[@]}"
fi

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

[ -f "$WORK/ncm-trainer.bundle" ] || {
  echo "host_setup.sh: $WORK/ncm-trainer.bundle not found: copy the bundle pack_code.sh made there first" >&2; exit 1; }
if [ -d "$WORK/ncm-trainer/.git" ]; then
  git -C "$WORK/ncm-trainer" fetch -q "$WORK/ncm-trainer.bundle" "+gpu-test:refs/remotes/bundle/gpu-test"
  git -C "$WORK/ncm-trainer" checkout -q --force --detach refs/remotes/bundle/gpu-test
else
  git clone -q -b gpu-test "$WORK/ncm-trainer.bundle" "$WORK/ncm-trainer"
fi
cd "$WORK/ncm-trainer"
echo "code at $(git rev-parse HEAD)"

uv sync --all-extras --group dev
uv pip install -q huggingface_hub     # not used by the test, but a later run on this host will want it
bash scripts/setup.sh                 # upstream NCM at the pinned commit into vendor/ncm
uv run python -c "
import importlib
for name in ('torch', 'triton', 'numpy', 'omegaconf', 'hydra', 'regex', 'pyarrow', 'huggingface_hub', 'pytest'):
    module = importlib.import_module(name)
    print(f'{name} {getattr(module, \"__version__\", \"?\")}')
import torch
assert torch.cuda.is_available(), 'torch sees no CUDA device: check the driver (nvidia-smi) and the offer'
print('GPU', torch.cuda.get_device_name(), torch.cuda.get_device_capability(), 'arch list', torch.cuda.get_arch_list())
major, minor = torch.cuda.get_device_capability()
wanted = f'sm_{major}{minor}'
assert wanted in torch.cuda.get_arch_list(), f'this torch has no kernels for {wanted} (an RTX 5090 is sm_120)'
assert wanted == 'sm_120', f'the GPU is {wanted}, not an RTX 5090 (sm_120): check the offer'
"
zstd --version
uv run python scripts/m3_gpu_test/gpu_check.py --out "$WORK/env-setup.json" \
  || echo "WARNING: the FlexAttention check failed (see $WORK/env-setup.json): the bench's flex variants will fail"
df -h "$WORK" | tail -1
echo "setup done: $WORK/ncm-trainer"
