#!/usr/bin/env bash
# Set up a rented GPU host from a private Hugging Face dataset repo (docs/m3-gpu-test.md, "Staging on Hugging Face
# first"). The fast replacement for host_setup.sh: nothing comes from PyPI and nothing is uploaded from home.
#
#   bash host_setup_hf.sh --repo OWNER/NAME [--code] [--env] [--data] [options]
#
#   --repo ID          the dataset repo (or NCM_HF_REPO)
#   --code             fetch <root>/code and clone or update the checkout from ncm-trainer.bundle; fetch
#                      <root>/tokenizer, linked as <checkout>/data/m3/tokenizer (the compressor config reads it)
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
#   --token-file PATH  read the token from PATH (wins over HF_TOKEN; else ~/.cache/huggingface/token)
#   --jobs N           parallel downloads, default 16
#   --python PATH      a Python 3 for the downloader (default: uv's 3.12; --data alone then needs no uv)
#   --expect-sm SM     fail unless the GPU is SM (e.g. sm_120 for an RTX 5090)
#   --no-check         skip the GPU check
#   --dry-run          print the commands, run nothing
#
# Downloads: plain curl to the repo's resolve URLs, driven by a small stdlib Python step that lists the files (the
# Hub's tree API) and runs --jobs curls at a time. No hf CLI: bootstrapping it would mean installing it from PyPI
# first. Every file is checked against the Hub's id for it (sha256 for LFS files, the git blob sha1 otherwise) and
# recorded in DIR/.fetched.jsonl; a re-run skips a file whose size and recorded id match the listing, so it fetches
# only what is missing or changed, without hashing everything again. A partial download is resumed with `curl -C -`
# from a .part file named after the file's id, so a part of an older version is never resumed. A refused request
# (4xx other than 408/429) or a full disk stops every download at once; 429, 5xx and network errors are retried.
# The token goes to curl through a 0600 header file, never on a command line, never printed, never in a child's
# environment; curl does not forward it when the Hub redirects to its CDN.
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
UV_VERSION="0.12.0"   # the uv installer is pinned to the version the lock was made with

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
    -h|--help) sed -n '2,34p' "$0"; exit 0 ;;
    *) die "unknown argument $1 (--help lists them)" ;;
  esac
done
[ -n "$REPO" ] || die "no repo: pass --repo OWNER/NAME or set NCM_HF_REPO"
case "$JOBS" in ''|*[!0-9]*) die "--jobs takes a positive integer, not '$JOBS'" ;; esac
[ "$JOBS" -gt 0 ] || die "--jobs takes a positive integer, not '$JOBS'"
if [ "$DO_CODE$DO_ENV$DO_DATA" = 000 ]; then DO_CODE=1; DO_ENV=1; DO_DATA=1; fi
DIR="${DIR:-$WORK/hf}"
CHECKOUT="${CHECKOUT:-$WORK/ncm-trainer}"
ENV_DIR="$DIR/$HF_ROOT/env"
CODE_DIR="$DIR/$HF_ROOT/code"
[ "$DRY" = 1 ] || mkdir -p "$WORK" "$DIR"

# --- the token: into a 0600 header file for curl; printf is a shell builtin, so it never shows up in ps -------------
token=""
if [ -n "$TOKEN_FILE" ]; then
  [ -f "$TOKEN_FILE" ] || die "token file $TOKEN_FILE not found"
  token="$(tr -d '[:space:]' < "$TOKEN_FILE")"
fi
[ -n "$token" ] || token="${HF_TOKEN:-}"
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
unset token HF_TOKEN   # no child (uv installer, apt, setup.sh, the downloader) inherits it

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

# The downloader: lists every file under one prefix (tree API, paginated by Link headers) and fetches the missing or
# changed ones with curl. All network traffic goes through curl (system CA store, the header file). Exit 2: token
# refused, 3: nothing at that prefix, 4: not enough disk, 1: any other failure. NCM_FETCH_BACKOFF (seconds, default
# 5, doubled per retry) and NCM_FETCH_MARGIN_GB (free disk kept, default 2) exist for the tests.
read -r -d '' FETCH_PY <<'PY' || true
import concurrent.futures, hashlib, json, os, re, shutil, subprocess, sys, tempfile, threading, time
from urllib.parse import quote
endpoint, repo, rev, prefix, dest, jobs, header = sys.argv[1:8]
rev_q = quote(rev, safe="")
BACKOFF = float(os.environ.get("NCM_FETCH_BACKOFF", "5"))
MARGIN = float(os.environ.get("NCM_FETCH_MARGIN_GB", "2")) * 1e9
ATTEMPTS = 5
# resolve, connect, HTTP/2, partial, timeout, TLS, empty reply, send, recv, HTTP/2 stream: retried
NETWORK = {6, 7, 16, 18, 28, 35, 52, 55, 56, 92}
# curl retries 408/429/5xx itself first and honours Retry-After (no --retry-delay, which would override it)
CURL_RETRY = ["--retry", os.environ.get("NCM_CURL_RETRY", "5"), "--retry-max-time", "900"]
RECORD = os.path.join(dest, ".fetched.jsonl")   # one {"path", "oid"} per verified file; the last line wins

class Fatal(Exception):
    pass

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

def oid_of(entry):
    """The id the Hub gives the content: sha256 for LFS (and Xet) files, the git blob sha1 for the others."""
    lfs = entry.get("lfs") or {}
    return ("sha256", lfs["oid"]) if lfs.get("oid") else ("blob", entry.get("oid", ""))

def digest(path, kind, size):
    h = hashlib.sha256() if kind == "sha256" else hashlib.sha1(b"blob %d\0" % size)
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()

def have(path):
    return os.path.getsize(path) if os.path.isfile(path) else 0

recorded = {}
if os.path.isfile(RECORD):
    with open(RECORD, encoding="utf-8") as stream:
        for line in stream:
            try:
                item = json.loads(line)
                recorded[item["path"]] = item["oid"]
            except (ValueError, KeyError):
                pass   # a line cut by a crash

lock, stop, fetched, procs = threading.Lock(), threading.Event(), [0], set()
record_stream = None

def remember(path, oid):
    with lock:
        record_stream.write(json.dumps({"path": path, "oid": oid}) + "\n")
        record_stream.flush()

def curl(url, part):
    proc = subprocess.Popen(["curl", "-fsSL", *CURL_RETRY, "-C", "-", "-H", "@" + header, "-o", part,
                             "-w", "%{http_code}", url], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    with lock:
        procs.add(proc)
        if stop.is_set():
            proc.terminate()
    out, err = proc.communicate()
    with lock:
        procs.discard(proc)
    code = out.strip()[-3:]
    return proc.returncode, int(code) if code.isdigit() else 0, err.strip()

def download(entry):
    path, size = entry["path"], size_of(entry)
    kind, oid = oid_of(entry)
    final = os.path.join(dest, path)
    os.makedirs(os.path.dirname(final), exist_ok=True)
    if oid and have(final) == size and os.path.isfile(final) and digest(final, kind, size) == oid:
        remember(path, oid)   # already there (an earlier run without a record): checked, not fetched
        return
    part = f"{final}.{(oid or 'noid')[:16]}.part"
    folder, base = os.path.split(final)
    for name in os.listdir(folder):   # a part of another version is never resumed
        if (name != os.path.basename(part)
                and re.fullmatch(re.escape(base) + r"\.(?:[0-9a-f]{16}|noid)\.part", name)):
            os.remove(os.path.join(folder, name))
    url = f"{endpoint}/datasets/{repo}/resolve/{rev_q}/{quote(path)}"
    error = "?"
    for attempt in range(ATTEMPTS):
        if stop.is_set():
            return
        start = have(part)
        if start > size:
            os.remove(part)
            start = 0
        if size == 0:
            open(part, "wb").close()
        elif start < size:
            status, code, err = curl(url, part)
            with lock:
                fetched[0] += max(have(part) - start, 0)
            if stop.is_set():
                return
            error = f"curl exit {status}, HTTP {code}: {err}" if status else ""
            if status == 33:   # the server ignored the range: start this file again
                os.remove(part)
                continue
            if status == 23:
                raise Fatal(f"{path}: cannot write {part} (disk full?): {err}")
            if status == 22 and code not in (408, 429) and not 500 <= code < 600:
                raise Fatal(f"{path}: HTTP {code}: {err}")
            if status and status != 22 and status not in NETWORK:
                raise Fatal(f"{path}: curl exit {status}: {err}")
        if have(part) == size:
            if not oid or digest(part, kind, size) == oid:
                os.replace(part, final)
                if oid:
                    remember(path, oid)
                return
            error = f"{kind} mismatch (expected {oid})"
            os.remove(part)
        if attempt < ATTEMPTS - 1:
            stop.wait(BACKOFF * 2 ** attempt)
    raise Fatal(f"{path}: gave up after {ATTEMPTS} attempts: {error}")

entries = listing()
if not entries:
    print(f"fetch: nothing at {prefix} in {repo}@{rev}", file=sys.stderr)
    sys.exit(3)
done_already = lambda e: (os.path.isfile(os.path.join(dest, e["path"]))
                          and have(os.path.join(dest, e["path"])) == size_of(e)
                          and oid_of(e)[1] != "" and recorded.get(e["path"]) == oid_of(e)[1])
# present at the right size but never recorded (an earlier run without a record): hashed, fetched only if it differs
to_verify = lambda e: (not done_already(e) and oid_of(e)[1] != ""
                       and have(os.path.join(dest, e["path"])) == size_of(e)
                       and os.path.isfile(os.path.join(dest, e["path"])))
todo = [e for e in entries if not done_already(e)]
verify = [e for e in todo if to_verify(e)]
gb = lambda n: f"{n / 1e9:.2f} GB"
total = sum(map(size_of, entries))
missing = sum(map(size_of, todo)) - sum(map(size_of, verify))
print(f"{prefix}: {len(entries)} files, {gb(total)}; {len(entries) - len(todo)} already here, "
      f"{len(verify)} to verify, {len(todo) - len(verify)} to fetch ({gb(missing)})", flush=True)
os.makedirs(dest, exist_ok=True)
free = shutil.disk_usage(dest).free
if missing + MARGIN > free:
    print(f"fetch: not enough disk at {dest}: {gb(missing)} to fetch + {gb(MARGIN)} margin, {gb(free)} free",
          file=sys.stderr)
    sys.exit(4)
cut = False
if os.path.getsize(RECORD) if os.path.isfile(RECORD) else 0:
    with open(RECORD, "rb") as stream:
        stream.seek(-1, os.SEEK_END)
        cut = stream.read(1) != b"\n"
record_stream = open(RECORD, "a", encoding="utf-8")
if cut:
    record_stream.write("\n")   # a line cut by a crash stays alone on its line
t0, errors, last = time.time(), [], time.time()
pool = concurrent.futures.ThreadPoolExecutor(int(jobs))
try:
    for future in concurrent.futures.as_completed([pool.submit(download, e) for e in todo]):
        if future.exception():
            errors.append(str(future.exception()))
            stop.set()   # one fatal error stops every download: no point in fetching the rest
            pool.shutdown(wait=False, cancel_futures=True)
            with lock:
                for proc in procs:
                    proc.terminate()
            break
        if time.time() - last > 15:
            last = time.time()
            print(f"  {gb(fetched[0])} of {gb(missing)}, {fetched[0] / 1e6 / (last - t0):.0f} MB/s", flush=True)
except KeyboardInterrupt:
    errors.append("interrupted")
finally:   # also on Ctrl-C: no worker may start another request or wait out another retry
    stop.set()
    with lock:
        for proc in procs:
            proc.terminate()
    pool.shutdown(wait=True, cancel_futures=True)
    record_stream.close()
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

link_fetched() {  # link_fetched TARGET LINK HINT: LINK points at the fetched TARGET; a real folder there is kept
  local target="$1" link="$2"
  if [ "$link" = "$target" ]; then
    :
  elif [ -L "$link" ]; then
    run ln -sfn "$target" "$link"
  elif [ -e "$link" ]; then
    echo "WARNING: $link is a real folder, not the fetched data: $3"
  else
    run mkdir -p "$(dirname "$link")"
    run ln -s "$target" "$link"
  fi
}

ensure_uv() {
  if ! command -v uv >/dev/null 2>&1 && [ -x "$HOME/.local/bin/uv" ]; then export PATH="$HOME/.local/bin:$PATH"; fi
  if ! command -v uv >/dev/null 2>&1; then
    if [ "$DRY" = 1 ]; then echo "+ curl -LsSf https://astral.sh/uv/$UV_VERSION/install.sh | sh"
    else curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | sh; fi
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
  status=0
  fetch tokenizer || status=$?
  if [ "$status" = 3 ]; then
    echo "WARNING: no $HF_ROOT/tokenizer in the repo: the compressor config reads data/m3/tokenizer"
  elif [ "$status" != 0 ]; then
    die "fetching the tokenizer failed"
  else
    link_fetched "$DIR/$HF_ROOT/tokenizer" "$CHECKOUT/data/m3/tokenizer" \
      "check it holds the same files as $DIR/$HF_ROOT/tokenizer"
  fi
  [ "$DRY" = 1 ] || echo "code at $(git -C "$CHECKOUT" rev-parse HEAD 2>/dev/null || echo "$CHECKOUT (not a git checkout)")"
  step_done
fi

# --- 3. environment: the wheelhouse only --------------------------------------------------------------------------------
if [ "$DO_ENV" = 1 ]; then
  step env
  [ "$DRY" = 1 ] || [ -f "$CHECKOUT/pyproject.toml" ] || die "no checkout at $CHECKOUT: run with --code first"
  fetch env
  WHEELS="$ENV_DIR/wheels"
  [ "$DRY" = 1 ] || [ -f "$ENV_DIR/requirements.txt" ] || die "$ENV_DIR/requirements.txt missing: stage it first"
  REQS=(-r "$ENV_DIR/requirements.txt")
  # extra.txt: what the host needs beyond the lock (huggingface_hub, and hatchling + editables for `-e .`)
  if [ -f "$ENV_DIR/extra.txt" ]; then REQS+=(-r "$ENV_DIR/extra.txt"); fi
  VENV_PY="$CHECKOUT/.venv/bin/python"
  # --offline + --no-index: a package (or a build dependency such as hatchling) missing from the wheelhouse fails
  # here, loudly, instead of being fetched from PyPI
  # uv's own Python, not the system's (Ubuntu's has no headers, and Triton compiles against them)
  export UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never UV_PYTHON_PREFERENCE=only-managed
  if [ "$DRY" = 1 ] || [ ! -x "$VENV_PY" ]; then run uv venv -q --python 3.12 "$CHECKOUT/.venv"; fi
  run uv pip install --offline --no-index --find-links "$WHEELS" --python "$VENV_PY" "${REQS[@]}"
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
  link_fetched "$DIR/$HF_ROOT/packed" "$WORK/packed" "pass run_all.sh --data $DIR/$HF_ROOT/packed"
  echo "data: $DIR/$HF_ROOT/packed"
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
assert torch.ones(8, device='cuda').add_(1).sum().item() == 16, 'a kernel ran but gave a wrong result'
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
