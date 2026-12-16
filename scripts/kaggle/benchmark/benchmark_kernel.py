"""Kaggle T4: what do the speed options buy? One session, every option, one table.

1. Encode the training windows of the generator once with the official tokenizer (`ncm-train
   encode-codes`): first PROBE_WINDOWS windows to measure the rate; the whole split when that projects
   to at most FULL_ENCODE_MAX_MINUTES, otherwise only the stories of the first SUBSET_WINDOWS windows
   (all variants then train on that subset, so the comparison stays fair; the full time is projected).
2. Check that the cached codes are the codes training would compute (encoded again at batch 16).
3. `ncm-train benchmark` (FP16, as `--machine t4`): generator {compile off, on} x {cache off, on} at
   batch 16; tokenizer {lean quantizer off, on} x {compile off, on} at batch 64; then the fastest generator
   combination at the largest batch that its batch-16 peak memory says fits, and the faster lean tokenizer
   variant at the largest batch that its batch-64 peak says fits.
4. Print the tables, the encode time and the agreement; write everything to /kaggle/working/benchmark/.

Expected runtime on a T4: about 35 min plus the encode (at most FULL_ENCODE_MAX_MINUTES), so 40 to 80 min;
see docs/dev-notes.md, "Speed options".
"""

import glob
import json
import os
import subprocess
import sys
import tarfile
import textwrap
import time

STARTED = time.perf_counter()
W = "/kaggle/working"
REPO = f"{W}/ncm-trainer"
UP = f"{REPO}/vendor/ncm"
OUT = f"{W}/benchmark"
CODES = "/tmp/ncm-codes"          # not under /kaggle/working: 3.3 GB that need not be saved as output
SUBSET = "/tmp/ncm-subset"

GEN_CONFIG = "configs/tinystories/generator_ablation.yaml"
TOK_CONFIG = "configs/tinystories/tokenizer.yaml"
TOKENIZER = "artifacts/official-tinystories/tokenizer.pt"
PROBE_WINDOWS = 20_000
FULL_ENCODE_MAX_MINUTES = 45
SUBSET_WINDOWS = 100_000
AGREEMENT_WINDOWS = 4096
TIMING = ["--warmup", "5", "--steps", "20", "--profile-steps", "10"]
LARGER_BATCHES = (64, 48, 32)     # tried from the top: the first whose projected peak fits 90 % of the GPU
TOKENIZER_BATCH = 64
TOKENIZER_LARGER_BATCHES = (512, 384, 256, 192, 128)


def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        sys.exit(f"missing input file {name}")
    return hits[0]


def stamp(text):
    print(f"\n=== [{(time.perf_counter() - STARTED) / 60:5.1f} min] {text}", flush=True)


def run(*args, check=True):
    """Run `python -m ncm_train.cli ARGS` in the repo, echo its output, return (seconds, output lines)."""
    command = [sys.executable, "-m", "ncm_train.cli", *args]
    print("$", " ".join(command), flush=True)
    started = time.perf_counter()
    process = subprocess.Popen(command, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in process.stdout:
        print(line, end="", flush=True)
        lines.append(line.rstrip("\n"))
    process.wait()
    if check and process.returncode != 0:
        sys.exit(f"command failed ({process.returncode}): {' '.join(command)}")
    return time.perf_counter() - started, lines


def last_json(lines):
    for line in reversed(lines):
        if line.startswith("{"):
            return json.loads(line)
    return None


def encode_plan(probe, max_minutes):
    """What to do after the probe encode (the `splits` entry `ncm-train encode-codes` printed): "done" when
    the probe covered the whole split, "continue" when the rest projects to at most `max_minutes`,
    else "subset". Returns {"action", "rate" (windows/s, None when unknown), "projected_minutes"}."""
    rate = probe["windows"] / probe["seconds"] if probe["windows"] and probe["seconds"] > 0 else None
    projected = probe["count"] / rate / 60 if rate else None
    if probe["status"] in ("done", "already done"):
        return {"action": "done", "rate": rate, "projected_minutes": projected}
    return {"action": "continue" if projected <= max_minutes else "subset", "rate": rate,
            "projected_minutes": projected}


def largest_fitting_batch(peak_gb, measured_batch, gpu_gb, candidates):
    """The first of `candidates` (largest first) whose peak, scaled linearly from `peak_gb` at `measured_batch`,
    fits 90 % of the GPU; the last candidate when none does. Linear scaling also scales the weights and the
    optimizer state, which do not grow with the batch, so the projection errs on the safe side."""
    return next((b for b in candidates if peak_gb * b / measured_batch <= 0.9 * gpu_gb), candidates[-1])


def write_subset(offsets_path, tokens_path, out_dir, windows, window_length):
    """Cut the training stream after the story of its `windows`-th window and write it with its offsets.

    One window per story of at least `window_length` tokens: the rule of the generator configs
    (`window: story_start`, `short_stories: skip`), so the subset's windows are the first `windows`
    windows of the full stream (all of them when it has fewer). Returns the two paths."""
    import numpy as np

    offsets = np.load(offsets_path)
    tokens = np.memmap(tokens_path, dtype=np.uint16, mode="r")
    long_stories = np.flatnonzero(np.diff(offsets) >= window_length)
    last = int(long_stories[min(windows, len(long_stories)) - 1])
    os.makedirs(out_dir, exist_ok=True)
    np.asarray(tokens[: offsets[last + 1]]).tofile(f"{out_dir}/train.bin")
    np.save(f"{out_dir}/train_offsets.npy", offsets[: last + 2])
    return f"{out_dir}/train.bin", f"{out_dir}/train_offsets.npy"


def agreement_code(overrides, codes_dir):
    """Python code (for `python -c`) that encodes AGREEMENT_WINDOWS random cached training windows again at
    batch 16, as training does, and prints how many codes differ from the cache, as JSON."""
    code = f"""
    import json, numpy as np, torch
    from ncm_train.config import load_config
    from ncm_train.upstream import use_upstream, encode_codes
    use_upstream()
    from ncm_train.codes_cache import open_codes
    from ncm_train.data import open_windows
    from ncm_train.generator_trainer import load_frozen_tokenizer
    from ncm_train.runtime import no_autocast
    config = load_config({GEN_CONFIG!r}, {overrides!r})
    device = torch.device("cuda")
    vqvae, _, fingerprint = load_frozen_tokenizer(config.tokenizer.path, device)
    windows = open_windows(config.data, "train", int(vqvae.context_length))
    cache = open_codes({codes_dir!r}, "train", vqvae, fingerprint, windows, config.data.train_bin)
    indices = np.random.default_rng(0).integers(0, len(windows), {AGREEMENT_WINDOWS})
    wrong = wrong_windows = 0
    for start in range(0, len(indices), 16):
        part = indices[start:start + 16]
        with no_autocast("cuda"):
            fresh = encode_codes(vqvae, torch.from_numpy(windows.get(part)).to(device)).cpu()
        differs = fresh != torch.from_numpy(cache.get(part))
        wrong += int(differs.sum())
        wrong_windows += int(differs.any(dim=1).sum())
    print(json.dumps({{"windows": len(indices), "codes": int(len(indices) * cache.array.shape[1]),
                      "mismatching_codes": wrong, "mismatching_windows": wrong_windows}}))
    """
    return textwrap.dedent(code)


def main():
    # --- set-up, as the profiling kernel does it ------------------------------------------------------
    os.makedirs(UP, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    tarfile.open(find("ncm-trainer.tgz")).extractall(REPO)
    tarfile.open(find("ncm-upstream.tgz")).extractall(UP)
    subprocess.run(f"{sys.executable} -m pip install -q omegaconf hydra-core regex", shell=True, check=True)
    subprocess.run(f"{sys.executable} -m pip install -q --no-deps -e {REPO}", shell=True, check=True)
    sys.path.insert(0, f"{REPO}/src")
    d = f"{REPO}/data/tinystories"
    a = f"{REPO}/artifacts/official-tinystories"
    os.makedirs(d, exist_ok=True)
    os.makedirs(a, exist_ok=True)
    for f in ["train_bpe_8192.bin", "valid_bpe_8192.bin", "train_bpe_8192_offsets.npy", "bpe_vocab_8192.pickle",
              "bpe_merges_8192.pickle"]:
        os.symlink(find(f), f"{d}/{f}")
    os.symlink(find("official_tokenizer.pt"), f"{a}/tokenizer.pt")
    os.environ["NCM_UPSTREAM"] = UP
    os.environ["PYTHONUTF8"] = "1"
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    gpu_name, gpu_mib = [part.strip() for part in gpu.split(",")]
    gpu_gb = int(gpu_mib) * 1024 * 1024 / 1e9
    torch_version = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"],
                                   capture_output=True, text=True, check=True).stdout.strip()
    stamp(f"set up: torch {torch_version}, {gpu_name} {gpu_gb:.1f} GB")
    base = [f"tokenizer.path={TOKENIZER}"]
    summary = {"gpu": gpu_name, "gpu_gb": gpu_gb, "torch": torch_version}

    # --- 1. encode the training codes -----------------------------------------------------------------
    stamp(f"encode: probe of {PROBE_WINDOWS:,} windows")
    _, lines = run("encode-codes", "--config", GEN_CONFIG, "--split", "train", "--out", CODES,
                   "--limit", str(PROBE_WINDOWS), *base)
    probe = last_json(lines)["splits"][0]
    plan = encode_plan(probe, FULL_ENCODE_MAX_MINUTES)
    summary["encode"] = {"probe_windows": probe["windows"], "probe_seconds": probe["seconds"],
                         "windows_per_s": plan["rate"], "train_windows": probe["count"],
                         "projected_full_minutes": plan["projected_minutes"]}
    if plan["rate"]:
        print(f"encode rate {plan['rate']:,.0f} windows/s: the {probe['count']:,} training windows would take "
              f"{plan['projected_minutes']:.1f} min (projection)", flush=True)
    data_overrides = []
    codes_dir = CODES
    if plan["action"] == "done":  # the probe already covered the whole split
        summary["encode"].update(mode="full", full_minutes=probe["seconds"] / 60)
    elif plan["action"] == "continue":
        stamp("encode: the whole training split (continuing after the probe)")
        _, lines = run("encode-codes", "--config", GEN_CONFIG, "--split", "train", "--out", CODES, *base)
        rest = last_json(lines)["splits"][0]
        summary["encode"].update(mode="full", full_minutes=(probe["seconds"] + rest["seconds"]) / 60)
    else:
        stamp(f"encode: too slow for this session; subset of the first {SUBSET_WINDOWS:,} windows")
        subset_bin, subset_offsets = write_subset(f"{d}/train_bpe_8192_offsets.npy", f"{d}/train_bpe_8192.bin", SUBSET,
                                                  SUBSET_WINDOWS, probe["window_length"])
        data_overrides = [f"data.train_bin={subset_bin}", f"data.train_offsets={subset_offsets}"]
        codes_dir = f"{SUBSET}/codes"
        _, lines = run("encode-codes", "--config", GEN_CONFIG, "--split", "train", "--out", codes_dir,
                       *base, *data_overrides)
        subset = last_json(lines)["splits"][0]
        summary["encode"].update(mode=f"subset of {subset['count']:,} windows", subset_seconds=subset["seconds"])

    # --- 2. are the cached codes the codes training computes? ---------------------------------------------
    stamp(f"agreement: {AGREEMENT_WINDOWS} cached windows encoded again at batch 16")
    agreement = subprocess.run([sys.executable, "-c", agreement_code([*base, *data_overrides], codes_dir)], cwd=REPO,
                               capture_output=True, text=True)
    print(agreement.stdout, agreement.stderr[-3000:], flush=True)
    try:
        summary["agreement"] = json.loads(agreement.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        summary["agreement"] = {"error": agreement.stderr.strip().splitlines()[-1] if agreement.stderr.strip() else "?"}

    # --- 3. benchmarks ------------------------------------------------------------------------------------
    cache = f"data.codes_dir={codes_dir}"
    generator_variants = {
        "gen eager": ["train.compile=false"],
        "gen eager + cache": ["train.compile=false", cache],
        "gen compile": ["train.compile=true"],
        "gen compile + cache": ["train.compile=true", cache],
    }


    def benchmark(config, variants, overrides, name):
        arguments = ["benchmark", "--config", config, "--machine", "t4", *TIMING, "--out", f"{OUT}/{name}.json"]
        for variant, variant_overrides in variants.items():
            arguments += ["--variant", f"{variant}: {' '.join(variant_overrides)}"]
        run(*arguments, *overrides, check=False)
        try:
            with open(f"{OUT}/{name}.json") as stream:
                return json.load(stream)
        except FileNotFoundError:
            died = "the benchmark process died"
            return [{"variant": v, "stage": "?", "batch_size": 0, "error": died} for v in variants]


    stamp("generator benchmark, batch 16")
    results = benchmark(GEN_CONFIG, generator_variants, [*base, *data_overrides, "train.batch_size=16"], "generator")
    tokenizer_variants = {
        "tok eager": ["train.compile=false", "train.lean_quantizer=false"],
        "tok eager + lean": ["train.compile=false", "train.lean_quantizer=true"],
        "tok compile": ["train.compile=true", "train.lean_quantizer=false"],
        "tok compile + lean": ["train.compile=true", "train.lean_quantizer=true"],
    }
    stamp(f"tokenizer benchmark, batch {TOKENIZER_BATCH}")
    results += benchmark(TOK_CONFIG, tokenizer_variants, [f"train.batch_size={TOKENIZER_BATCH}"], "tokenizer")

    working = [r for r in results if r.get("stage") == "generator" and not r.get("error")]
    if working:
        best = max(working, key=lambda r: r["windows_per_s"])
        peak = best["peak_memory_gb"] or gpu_gb
        batch = largest_fitting_batch(peak, 16, gpu_gb, LARGER_BATCHES)
        stamp(f"larger batch: {best['variant']} at batch {batch} (batch 16 peak {peak:.1f} GB)")
        larger = {f"{best['variant']} b{batch}": [*generator_variants[best["variant"]], f"train.batch_size={batch}"]}
        results += benchmark(GEN_CONFIG, larger, [*base, *data_overrides], "generator_larger")

    lean = [r for r in results if r.get("stage") == "tokenizer" and not r.get("error")
            and "train.lean_quantizer=true" in r.get("overrides", [])]
    if lean:
        best = max(lean, key=lambda r: r["windows_per_s"])
        peak = best["peak_memory_gb"] or gpu_gb
        batch = largest_fitting_batch(peak, TOKENIZER_BATCH, gpu_gb, TOKENIZER_LARGER_BATCHES)
        stamp(f"larger batch: {best['variant']} at batch {batch} (batch {TOKENIZER_BATCH} peak {peak:.1f} GB)")
        larger = {f"{best['variant']} b{batch}": [*tokenizer_variants[best["variant"]], f"train.batch_size={batch}"]}
        results += benchmark(TOK_CONFIG, larger, [], "tokenizer_larger")

    # --- 4. report ------------------------------------------------------------------------------------
    from ncm_train.benchmark import format_table

    summary["results"] = results
    summary["minutes"] = (time.perf_counter() - STARTED) / 60
    with open(f"{OUT}/summary.json", "w") as stream:
        json.dump(summary, stream, indent=2)
    stamp("results")
    print(format_table(results))
    e = summary["encode"]
    print(f"\nencode (official tokenizer, FP32, chunks of the 128 MB budget): {e['windows_per_s']:,.0f} windows/s; "
          f"{e['train_windows']:,} training windows: "
          + (f"{e['full_minutes']:.1f} min (measured)" if e["mode"] == "full"
             else f"{e['projected_full_minutes']:.1f} min (projected; benchmark ran on {e['mode']})"))
    print(f"agreement of cached codes with codes encoded at batch 16: {summary['agreement']}")
    print(f"session: {summary['minutes']:.1f} min; details in {OUT}/summary.json", flush=True)


if __name__ == "__main__":
    main()
