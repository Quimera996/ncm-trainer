#!/usr/bin/env bash
# Set up a rented GPU host from a private Hugging Face dataset repo (docs/m3-gpu-test.md, "Staging on Hugging Face
# first"). The fast replacement for host_setup.sh: nothing comes from PyPI and nothing is uploaded from home.
#
#   bash host_setup_hf.sh --repo OWNER/NAME [--code] [--env] [--data] [options]
#
#   --repo ID          the dataset repo (or NCM_HF_REPO)
#   --code             fetch <root>/code and clone or update the checkout from ncm-trainer.bundle
#   --env              system packages, uv, Python 3.12, fetch <root>/env, the venv from the wheelhouse only,
#                      upstream NCM at the pinned commit, the GPU check
#   --data             fetch <root>/packed; WORK/packed links to it (run_all.sh's default --data)
#                      none of the three: all three
#   --work DIR         default ~/m3test; the checkout is WORK/ncm-trainer
#   --dir DIR          where the repo's files go, default WORK/hf (so the data is WORK/hf/m3/packed)
#   --checkout DIR     use this checkout (default WORK/ncm-trainer); without a bundle it must already exist
#   --branch NAME      the branch to check out from the bundle, default gpu-test (pack_code.sh makes it)
#   --revision REV     the repo revision, default main
#   --root PREFIX      the folder in the repo, default m3
#   --token-file PATH  read the token from PATH (default: HF_TOKEN, else ~/.cache/huggingface/token)
#   --jobs N           parallel downloads, default 16
#   --python PATH      a Python 3 for the downloader (default: uv's 3.12; --data alone then needs no uv)
#   --expect-sm SM     fail unless the GPU is SM (e.g. sm_120 for an RTX 5090)
#   --no-check         skip the GPU check
#   --dry-run          print the commands, run nothing
#
# Downloads: plain curl to the repo's resolve URLs, driven by a small stdlib Python step that lists the files (the
# Hub's tree API) and runs 16 curls at a time. No hf CLI: bootstrapping it would mean installing it from PyPI first.
# A file already there with the right size is skipped; a partial one (.part) is resumed with `curl -C -`. So a
# re-run only fetches what is missing. The token goes to curl through a 0600 header file, never on a command line
# and never printed; curl does not forward it when the Hub redirects to its CDN.
set -euo pipefail

REPO="${NCM_HF_REPO:-}"
REVISION="main"
HF_ROOT="m3"
WORK="$HOME/m3test"
DIR=""
CHECKOUT=""
BRANCH="gpu-test"
TOKEN_FILE="${HF_TOKEN_FILE:-}"
JOBS=16
PY=""
EXPECT_SM=""
CHECK=1
DRY=0
DO_CODE=0
DO_ENV=0
DO_DATA=0
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"

die() { echo "host_setup_hf.sh: $*" >&2; exit 1; }
while [ $# -gt 0 ]; do
  case "$1" in
    --repo) REPO="$2"; shift 2 ;;
    --code) DO_CODE=1; shift ;;
    --env) DO_ENV=1; shift ;;
    --data) DO_DATA=1; shift ;;
    --work) WORK="$2"; shift 2 ;;
    --dir) DIR="$2"; shift 2 ;;
    --checkout) CHECKOUT="$2"; shift 2 ;;
    --branch) BRANCH="$2"; shift 2 ;;
    --revision) REVISION="$2"; shift 2 ;;
    --root) HF_ROOT="$2"; shift 2 ;;
    --token-file) TOKEN_FILE="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --python) PY="$2"; shift 2 ;;
    --expect-sm) EXPECT_SM="$2"; shift 2 ;;
    --no-check) CHECK=0; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) die "unknown argument $1 (--help lists them)" ;;
  esac
done
[ -n "$REPO" ] || die "no repo: pass --repo OWNER/NAME or set NCM_HF_REPO"
if [ "$DO_CODE$DO_ENV$DO_DATA" = 000 ]; then DO_CODE=1; DO_ENV=1; DO_DATA=1; fi
DIR="${DIR:-$WORK/hf}"
CHECKOUT="${CHECKOUT:-$WORK/ncm-trainer}"
ENV_DIR="$DIR/$HF_ROOT/env"
CODE_DIR="$DIR/$HF_ROOT/code"
[ "$DRY" = 1 ] || mkdir -p "$WORK" "$DIR"

# --- the token: into a 0600 header file for curl; printf is a shell builtin, so it never shows up in ps -------------
token="${HF_TOKEN:-}"
if [ -z "$token" ] && [ -n "$TOKEN_FILE" ]; then
  [ -f "$TOKEN_FILE" ] || die "token file $TOKEN_FILE not found"
  token="$(tr -d '[:space:]' < "$TOKEN_FILE")"
fi
default_token="${HF_HOME:-$HOME/.cache/huggingface}/token"
if [ -z "$token" ] && [ -f "$default_token" ]; then token="$(tr -d '[:space:]' < "$default_token")"; fi
if [ -z "$token" ]; then
  [ "$DRY" = 1 ] || die "no token: set HF_TOKEN or pass --token-file (the repo is private)"
  echo "(dry run: no token)"
fi
HDR="$(mktemp "${TMPDIR:-/tmp}/hf-header.XXXXXX")"
trap 'rm -f "$HDR"' EXIT
chmod 600 "$HDR"
printf 'Authorization: Bearer %s\n' "$token" > "$HDR"
unset token

# --- helpers --------------------------------------------------------------------------------------------------------
run() { printf '+ %s\n' "$*"; if [ "$DRY" = 0 ]; then "$@"; fi; }
TIMES=""
T_ALL=$(date +%s)
step() { STEP_NAME="$1"; STEP_T0=$(date +%s); echo; echo "== $1"; }
step_done() {
  local s=$(( $(date +%s) - STEP_T0 ))
  TIMES="$TIMES$(printf '  %-9s %5d s' "$STEP_NAME" "$s")"$'\n'
  echo "== $STEP_NAME: ${s} s"
}

# The downloader: lists every file under one prefix (tree API, paginated by Link headers) and fetches the missing
# ones with curl. All network traffic goes through curl (system CA store, the header file). Exit 2: token refused,
# 3: nothing at that prefix.
read -r -d '' FETCH_PY <<'PY' || true
import concurrent.futures, os, re, subprocess, sys, tempfile, threading, time, json
from urllib.parse import quote
endpoint, repo, rev, prefix, dest, jobs, header = sys.argv[1:8]
rev_q = quote(rev, safe="")

def listing():
    url, files = f"{endpoint}/api/datasets/{repo}/tree/{rev_q}/{quote(prefix)}?recursive=true", []
    with tempfile.TemporaryDirectory() as tmp:
        body, heads = os.path.join(tmp, "body"), os.path.join(tmp, "heads")
        while url:
            done = subprocess.run(["curl", "-sS", "--retry", "3", "-H", "@" + header, "-D", heads, "-o", body,
                                   "-w", "%{http_code}", url], capture_output=True, text=True)
            code = done.stdout.strip()
            if done.returncode:
                sys.exit(f"fetch: listing {prefix} failed: {done.stderr.strip()}")
            if code in ("401", "403"):
                print(f"fetch: the token was refused ({code}) for {repo}: check HF_TOKEN and its read access",
                      file=sys.stderr)
                sys.exit(2)
            if code == "404":
                print(f"fetch: nothing at {prefix} in {repo}@{rev}", file=sys.stderr)
                sys.exit(3)
            if code != "200":
                sys.exit(f"fetch: listing {prefix} answered HTTP {code}")
            with open(body, encoding="utf-8") as stream:
                files += [e for e in json.load(stream) if e.get("type") == "file"]
            with open(heads, encoding="latin-1") as stream:
                link = re.search(r'^link:.*<([^>]+)>;\s*rel="next"', stream.read(), re.I | re.M)
            url = link.group(1) if link else None
    return files

def size_of(entry):
    return int((entry.get("lfs") or {}).get("size", entry["size"]))

def have(path):
    return os.path.getsize(path) if os.path.isfile(path) else 0

lock, fetched = threading.Lock(), [0]

def download(entry):
    path, size = entry["path"], size_of(entry)
    final = os.path.join(dest, path)
    part = final + ".part"
    os.makedirs(os.path.dirname(final), exist_ok=True)
    url = f"{endpoint}/datasets/{repo}/resolve/{rev_q}/{quote(path)}"
    error = ""
    for attempt in range(5):  # on top of curl's own --retry (it honours a 429's Retry-After)
        start = have(part)
        if start > size:
            os.remove(part)
            start = 0
        if start < size:
            done = subprocess.run(["curl", "-fsSL", "--retry", "5", "--retry-delay", "2", "-C", "-",
                                   "-H", "@" + header, "-o", part, url], capture_output=True, text=True)
            error = done.stderr.strip()
            if done.returncode == 33:  # the server ignored the range: start again
                os.remove(part)
        elif size == 0:
            open(part, "wb").close()
        with lock:
            fetched[0] += max(have(part) - start, 0)
        if have(part) == size:
            os.replace(part, final)
            return
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"{path}: {error or 'wrong size'} ({have(part)} of {size} bytes)")

entries = listing()
if not entries:
    print(f"fetch: nothing at {prefix} in {repo}@{rev}", file=sys.stderr)
    sys.exit(3)
todo = [e for e in entries if have(os.path.join(dest, e["path"])) != size_of(e)
        or not os.path.isfile(os.path.join(dest, e["path"]))]
gb = lambda n: f"{n / 1e9:.2f} GB"
total, missing = sum(map(size_of, entries)), sum(map(size_of, todo))
print(f"{prefix}: {len(entries)} files, {gb(total)}; {len(entries) - len(todo)} already here, "
      f"{len(todo)} to fetch ({gb(missing)})", flush=True)
t0, errors, last = time.time(), [], time.time()
with concurrent.futures.ThreadPoolExecutor(int(jobs)) as pool:
    for future in concurrent.futures.as_completed([pool.submit(download, e) for e in todo]):
        if future.exception():
            errors.append(str(future.exception()))
        if time.time() - last > 15:
            last = time.time()
            print(f"  {gb(fetched[0])} of {gb(missing)}, {fetched[0] / 1e6 / (last - t0):.0f} MB/s", flush=True)
seconds = max(time.time() - t0, 1e-3)
print(f"{prefix}: fetched {gb(fetched[0])} in {seconds:.0f} s ({fetched[0] / 1e6 / seconds:.0f} MB/s)", flush=True)
for error in errors:
    print(f"fetch: {error}", file=sys.stderr)
sys.exit(1 if errors else 0)
PY

fetch() {  # fetch SUBFOLDER: every file under <root>/SUBFOLDER of the repo into $DIR, same paths
  printf '+ fetch %s/%s -> %s (%s jobs)\n' "$HF_ROOT" "$1" "$DIR/$HF_ROOT/$1" "$JOBS"
  [ "$DRY" = 0 ] || return 0
  "$PY" -I -c "$FETCH_PY" "$HF_ENDPOINT" "$REPO" "$REVISION" "$HF_ROOT/$1" "$DIR" "$JOBS" "$HDR"
}

install_packages() {  # apt-get install the tools that are missing (gcc -> build-essential)
  local need="" tool
  for tool in "$@"; do command -v "$tool" >/dev/null 2>&1 || need="$need $tool"; done
  [ -n "$need" ] || return 0
  local packages="${need/gcc/build-essential}" sudo=""
  [ "$(id -u)" = 0 ] || sudo="sudo"
  # shellcheck disable=SC2086  # the list splits on purpose
  run $sudo apt-get update -qq
  # shellcheck disable=SC2086
  run $sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq $packages
}

ensure_uv() {
  if ! command -v uv >/dev/null 2>&1 && [ -x "$HOME/.local/bin/uv" ]; then export PATH="$HOME/.local/bin:$PATH"; fi
  if ! command -v uv >/dev/null 2>&1; then
    if [ "$DRY" = 1 ]; then echo "+ curl -LsSf https://astral.sh/uv/install.sh | sh"
    else curl -LsSf https://astral.sh/uv/install.sh | sh; fi
    export PATH="$HOME/.local/bin:$PATH"
  fi
}

# --- 1. tools, uv, Python ---------------------------------------------------------------------------------------------
step tools
tools="curl"
[ "$DO_CODE" = 0 ] || tools="$tools git"
[ "$DO_ENV" = 0 ] || tools="$tools git gcc zstd tmux"
# shellcheck disable=SC2086
install_packages $tools
if [ "$DO_ENV" = 1 ] || [ -z "$PY" ]; then
  ensure_uv
  run uv python install 3.12   # python-build-standalone from GitHub, ~30 MB
  if [ -z "$PY" ]; then
    if [ "$DRY" = 1 ]; then PY="python3.12"; else PY="$(uv python find 3.12)"; fi
  fi
fi
step_done

# --- 2. code ------------------------------------------------------------------------------------------------------------
if [ "$DO_CODE" = 1 ]; then
  step code
  status=0
  fetch code || status=$?
  [ "$status" = 0 ] || [ "$status" = 3 ] || die "fetching the code failed"
  BUNDLE="$CODE_DIR/ncm-trainer.bundle"
  if [ -f "$BUNDLE" ] || [ "$DRY" = 1 ]; then
    if [ -d "$CHECKOUT/.git" ]; then
      run git -C "$CHECKOUT" fetch -q "$BUNDLE" "+$BRANCH:refs/remotes/bundle/$BRANCH"
      run git -C "$CHECKOUT" checkout -q --force --detach "refs/remotes/bundle/$BRANCH"
    else
      run git clone -q -b "$BRANCH" "$BUNDLE" "$CHECKOUT"
    fi
  elif [ -d "$CHECKOUT/.git" ] || [ -f "$CHECKOUT/pyproject.toml" ]; then
    echo "no bundle in the repo: using the checkout at $CHECKOUT"
  else
    die "no $HF_ROOT/code/ncm-trainer.bundle in the repo and no checkout at $CHECKOUT"
  fi
  [ "$DRY" = 1 ] || echo "code at $(git -C "$CHECKOUT" rev-parse HEAD 2>/dev/null || echo "$CHECKOUT (not a git checkout)")"
  step_done
fi

# --- 3. environment: the wheelhouse only --------------------------------------------------------------------------------
if [ "$DO_ENV" = 1 ]; then
  step env
  [ "$DRY" = 1 ] || [ -f "$CHECKOUT/pyproject.toml" ] || die "no checkout at $CHECKOUT: run with --code first"
  fetch env
  REQ="$ENV_DIR/requirements.txt"
  WHEELS="$ENV_DIR/wheels"
  [ "$DRY" = 1 ] || [ -f "$REQ" ] || die "$REQ missing: stage $HF_ROOT/env/requirements.txt in the repo"
  VENV_PY="$CHECKOUT/.venv/bin/python"
  # --offline + --no-index: a package (or a build dependency such as hatchling) missing from the wheelhouse fails
  # here, loudly, instead of being fetched from PyPI
  # uv's own Python, not the system's (Ubuntu's has no headers, and Triton compiles against them)
  export UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never UV_PYTHON_PREFERENCE=only-managed
  if [ "$DRY" = 1 ] || [ ! -x "$VENV_PY" ]; then run uv venv -q --python 3.12 "$CHECKOUT/.venv"; fi
  run uv pip install --offline --no-index --find-links "$WHEELS" --python "$VENV_PY" -r "$REQ"
  run uv pip install --offline --no-index --find-links "$WHEELS" --python "$VENV_PY" --no-deps -e "$CHECKOUT"
  # run_all.sh calls `uv run`, which syncs with uv.lock first: it must find nothing to install
  run uv run --offline --directory "$CHECKOUT" python -c "
import importlib
for name in ('torch', 'triton', 'numpy', 'omegaconf', 'hydra', 'regex', 'pyarrow', 'huggingface_hub', 'pytest',
             'ncm_train'):
    module = importlib.import_module(name)
    print(f'{name} {getattr(module, \"__version__\", \"\")}')
"
  unset UV_OFFLINE UV_PYTHON_DOWNLOADS UV_PYTHON_PREFERENCE
  # upstream NCM at the pinned commit: from a staged bundle when there is one, else from GitHub
  if [ -f "$CODE_DIR/ncm-upstream.bundle" ]; then
    run env NCM_UPSTREAM_SOURCE="$CODE_DIR/ncm-upstream.bundle" bash "$CHECKOUT/scripts/setup.sh"
  else
    run bash "$CHECKOUT/scripts/setup.sh"
  fi
  step_done
fi

# --- 4. data --------------------------------------------------------------------------------------------------------
if [ "$DO_DATA" = 1 ]; then
  step data
  fetch packed
  if [ ! -e "$WORK/packed" ] && [ "$WORK/packed" != "$DIR/$HF_ROOT/packed" ]; then
    run ln -s "$DIR/$HF_ROOT/packed" "$WORK/packed"
  fi
  echo "data: $DIR/$HF_ROOT/packed (run_all.sh --data $WORK/packed)"
  step_done
fi

# --- 5. GPU check ---------------------------------------------------------------------------------------------------
gpu="not run"
if [ "$DO_ENV" = 1 ] && [ "$CHECK" = 1 ]; then
  step gpu
  export UV_OFFLINE=1
  run env EXPECT_SM="$EXPECT_SM" uv run --directory "$CHECKOUT" python -c "
import os, torch
assert torch.cuda.is_available(), 'torch sees no CUDA device: check the driver (nvidia-smi) and the offer'
major, minor = torch.cuda.get_device_capability()
have = f'sm_{major}{minor}'
arch = torch.cuda.get_arch_list()
print('GPU', torch.cuda.get_device_name(), have, 'arch list', arch)
# a cubin for sm_XY also runs on sm_XZ with Z >= Y (same major), e.g. sm_86 kernels on an sm_89 GPU
assert any(f'sm_{major}{m}' in arch for m in range(minor + 1)), f'this torch has no kernels for {have}'
want = os.environ.get('EXPECT_SM')
assert not want or have == want, f'the GPU is {have}, not {want}: check the offer'
"
  [ "$DRY" = 1 ] || zstd --version
  if ! run uv run --directory "$CHECKOUT" python scripts/m3_gpu_test/gpu_check.py --out "$WORK/env-setup.json"; then
    gpu="FlexAttention check FAILED (see $WORK/env-setup.json): the bench's flex variants will fail"
  elif [ "$DRY" = 1 ]; then
    gpu="dry run"
  else
    gpu="ok ($WORK/env-setup.json)"
  fi
  [ "$DRY" = 1 ] || df -h "$WORK" | tail -1
  step_done
fi

echo
echo "times:"
printf '%s' "$TIMES"
echo "  total     $(( $(date +%s) - T_ALL )) s"
echo "gpu check: $gpu"
echo "setup done: $CHECKOUT"
