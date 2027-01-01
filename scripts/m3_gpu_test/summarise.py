"""The first GPU test's results folder (run_all.sh) as markdown: the host, the bench (tokens/s, windows/s, memory,
compile time, recompiles, out of memory), the gradient checks, the runtime, the compressor, the steps, and the
GPU-hours the measured rates give for the M3 plan's token budgets.

    uv run python scripts/m3_gpu_test/summarise.py <results dir> [--out summary.md]

Eligible variant (the ones a projection may use): it ran, its gradients passed (grad rel <= 0.01, its own check or the
check of a variant on the same path: attention, checkpointing, compile; an uncompiled variant without checkpointing on
the reference attention is the reference itself), and its peak reserved memory is below 93 % of the GPU's memory
(training runs for days: no variant at the edge). Without a GPU (the dry run) the memory rule is left out.

Projection per phase: the bench updates 4 micro-batches per optimizer step; training accumulates G / b (G = 256
sequences at 2k, 64 at 8k: configs/m3/train_m3*.yaml). So a training update is projected as
    G / b x micro_step + optimizer + EMA
(micro_step: the bench's median update without its optimizer step and host batch, per micro-batch; the host batch is
prefetched in training; EMA: one weight-EMA update in host memory), tokens/s = G x seq_len / that, at the fastest
eligible variant of the phase's model and length; hours = tokens / tokens/s / 3,600, then +15 % and +25 % for overhead
(data, evaluation, checkpoints, compile, restarts), as the design counts it. Token budgets (the M3 trainer design,
sections 6 and 7):
  M3 generator   G1 15.5B tokens at 2k, G2 2.7B at 8k
  M3a pilot      3B tokens, 2k then 8k; split here as M3's (85 % / 15 %) - an assumption
  position A/B   2 x 0.5B tokens at 2k on M3a
  compressor     30,000 updates x 4,096 windows (128 tokens); conservative: ncm-train benchmark steps the optimizer
                 after every micro-batch, training after 4,096 windows
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PHASES = {  # plan -> [(phase, tokens, seq_len)]
    "m3": [("G1 (2k)", 15.5e9, 2048), ("G2 (8k)", 2.7e9, 8192)],
    "m3a": [("pilot 2k (85 %)", 0.85 * 3e9, 2048), ("pilot 8k (15 %)", 0.15 * 3e9, 8192)],
    "m3a-ab": [("position A/B, 2 x 0.5B (2k)", 1.0e9, 2048)],
}
TRAIN_GLOBAL_BATCH = {2048: 256, 8192: 64}  # sequences per update (configs/m3/train_m3.yaml and train_m3a.yaml)
DESIGN_HOURS = {"m3": "~2,220-3,830", "m3a": "~125", "m3a-ab": "~30", "compressor": "~22"}
COMPRESSOR_WINDOWS = 30_000 * 4_096
OVERHEAD = (1.15, 1.25)
GRAD_FLAG = 1e-2  # a rule of thumb for BF16: compiled / split gradients within 1 % of the largest eager gradient
MEMORY_SHARE = 0.93  # of the GPU's memory, peak reserved
LENGTH_TAGS = {"2k": 2048, "8k": 8192}


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def last_by(records: list[dict], key: str) -> dict[str, dict]:
    """The last record of each `key` value (a re-run variant replaces its earlier record), in first-seen order."""
    out: dict[str, dict] = {}
    for record in records:
        out.pop(record.get(key), None)
        out[record.get(key)] = record
    return out


def fmt(value, digits: int = 1, unit: str = "") -> str:
    if value is None:
        return "-"
    if isinstance(value, str):
        return value
    return f"{value:,.{digits}f}{unit}"


def plan_key(variant: str, record: dict) -> tuple[str, int]:
    """(model, plan length) of a bench variant: its name's first two parts (m3-2k-..., m3a-8k-...), else the
    record's sequence length (the dry run's scaled lengths carry the real names)."""
    parts = variant.split("-")
    length = LENGTH_TAGS.get(parts[1]) if len(parts) > 1 else None
    return parts[0], int(length or record["seq_len"])


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def short_error(error: str) -> str:
    text = error.replace("|", "/").replace("\n", " ")
    return "OOM" if text.lower().startswith("out of memory") else text[:90]


def path_of(record: dict) -> tuple[str, str, bool]:
    return str(record.get("attention")), str(record.get("checkpointing")), bool(record.get("compile"))


def grad_status(record: dict, grads: dict[str, dict]) -> tuple[bool, str]:
    """(passed, text) of a bench variant's gradients (module docstring)."""
    own = grads.get(record["variant"])
    if own is not None and "grad_max_rel" in own:
        value = own["grad_max_rel"]
        return value <= GRAD_FLAG, f"{value:.1e}"
    reference = "flex" if str(record.get("device", "")).startswith("cuda") else "dense"
    if path_of(record) == (reference, "off", False):
        return True, "reference"
    same = [g for g in grads.values() if "grad_max_rel" in g and path_of(g) == path_of(record)]
    if same:
        value = max(g["grad_max_rel"] for g in same)
        return value <= GRAD_FLAG, f"{value:.1e} (path)"
    if own is not None:
        return False, short_error(own.get("grad_check_error") or own.get("error") or "no check")
    return False, "not checked"


def eligibility(record: dict, grads: dict[str, dict], vram_gb: float | None) -> tuple[bool, str]:
    if "error" in record:
        return False, "failed"
    passed, _ = grad_status(record, grads)
    if not passed:
        return False, "grads"
    reserved = record.get("peak_reserved_gb")
    if vram_gb and reserved is not None and reserved >= MEMORY_SHARE * vram_gb:
        return False, f"memory {reserved / vram_gb:.0%}"
    return True, "yes"


def training_tokens_per_s(record: dict) -> float:
    """Projected training tokens/s of a variant (module docstring)."""
    length = int(plan_key(record["variant"], record)[1])
    sequences = TRAIN_GLOBAL_BATCH[length]
    batch = int(record["batch_size"])
    accumulation = max(sequences // batch, 1)
    seconds = (accumulation * record["micro_step_ms"] + record.get("optimizer_ms", 0.0)
               + (record.get("ema_ms") or 0.0)) / 1000
    scale = length / int(record["seq_len"])  # the dry run's scaled lengths: tokens at the plan's length
    return sequences * int(record["seq_len"]) * scale / seconds if seconds > 0 else 0.0


def env_section(env: dict) -> list[str]:
    if not env:
        return ["## Host", "", "- env.json missing.", ""]
    flex = env.get("flex") or {}
    if isinstance(flex, dict) and flex:
        flex_text = (f"ok, compile {fmt(flex.get('compile_s'))} s, grad err {fmt(flex.get('grad_max_rel_err'), 4)}"
                     if flex.get("ok") else f"FAILED: {short_error(str(flex.get('error', flex)))}")
    else:
        flex_text = "skipped (no CUDA)"
    return ["## Host", "",
            (f"- GPU: {env['gpu']} {env.get('capability', '')}, {fmt(env.get('vram_gb'))} GB; nvidia-smi: "
             f"{env.get('nvidia_smi') or '-'}" if "gpu" in env else f"- GPU: {env.get('cuda', '-')}"),
            f"- torch {env.get('torch')} (CUDA {env.get('torch_cuda')}), Python {env.get('python')}",
            f"- BF16 matmul: {fmt(env.get('bf16_matmul_tflops'))} TFLOPS",
            f"- FlexAttention check: {flex_text}", ""]


def bench_section(bench: dict[str, dict], grads: dict[str, dict], vram_gb: float | None) -> list[str]:
    rows = []
    for name, r in bench.items():
        r = {**r, "variant": name}
        if "error" in r:
            rows.append([name, *["-"] * 14, "no", short_error(r["error"])])
            continue
        _, grad_text = grad_status(r, grads)
        ok, why = eligibility(r, grads, vram_gb)
        memory = r.get("peak_allocated_gb", r.get("peak_rss_gb"))
        setting = f"{r['attention']}/{r['checkpointing']}{'/compiled' if r.get('compile') else ''}"
        compiles = f"{r.get('recompiles', '-')}/{r.get('graph_breaks', '-')}" if r.get("compile") else "-"
        rows.append([name, f"{r['model']} @ {r['seq_len']}", f"{r['batch_size']} x {r['accumulation']}", setting,
                     fmt(r["tokens_per_s"], 0), fmt(training_tokens_per_s(r), 0) if "micro_step_ms" in r else "-",
                     fmt(r["windows_per_s"]), fmt(r["update_s"], 2), fmt(r["compile_s"]), compiles,
                     fmt(100 * r["data_share"], 1, " %"), fmt(r["layout_ms"]), fmt(memory, 2),
                     fmt(r.get("peak_reserved_gb"), 2), grad_text, why, ""])
    header = ["variant", "model @ seq", "batch x acc", "attention/ckpt", "bench tokens/s", "train tokens/s",
              "windows/s", "update s", "compile s", "recompiles/breaks", "data", "layout ms", "peak GB",
              "reserved GB", "grad rel", "eligible", "error"]
    lines = ["## Bench (ncm-train m3-bench)", ""] + table(header, rows)
    lines += ["", "- bench tokens/s: median update of the bench (4 micro-batches per optimizer step). train tokens/s: "
                  "projected at the training accumulation (module docstring of summarise.py). compile s: first "
                  "update minus the median. data: median host batch share of an update (no prefetch here). peak "
                  "GB: CUDA max allocated (CPU: peak RSS); reserved GB: CUDA max reserved.",
              f"- grad rel: largest gradient difference against the eager reference, relative to each parameter's "
              f"largest gradient, on a 4-layer cut of the model; \"(path)\": taken from the checked variant on the "
              f"same attention / checkpointing / compile path. Eligible: grads <= {GRAD_FLAG:g} and reserved < "
              f"{MEMORY_SHARE:.0%} of the GPU's memory.", ""]
    flagged = [n for n, g in grads.items() if g.get("grad_max_rel") is not None and g["grad_max_rel"] > GRAD_FLAG]
    if flagged:
        lines += [f"- **Gradient check above {GRAD_FLAG:g}: {', '.join(flagged)}.**", ""]
    return lines


def chosen_variants(bench: dict[str, dict], grads: dict[str, dict], vram_gb: float | None) -> dict:
    """(model, plan length) -> the variant a projection uses: the fastest eligible one by projected training tokens/s,
    else the fastest that ran, marked."""
    best: dict[tuple[str, int], dict] = {}
    for name, r in bench.items():
        r = {**r, "variant": name}
        if "error" in r or "micro_step_ms" not in r:
            continue
        ok, why = eligibility(r, grads, vram_gb)
        rate = training_tokens_per_s(r)
        key = plan_key(name, r)
        rank = (ok, rate)
        if key not in best or rank > best[key]["rank"]:
            best[key] = {"record": r, "rate": rate, "eligible": ok, "why": why, "rank": rank}
    return best


def projections(bench: dict[str, dict], grads: dict[str, dict], compressor: list[dict],
                vram_gb: float | None) -> tuple[list[str], dict]:
    best = chosen_variants(bench, grads, vram_gb)
    rows, totals = [], {}
    for plan, phases in PHASES.items():
        model = "m3a" if plan.startswith("m3a") else "m3"
        hours, missing, unchecked = 0.0, [], False
        for phase, tokens, length in phases:
            pick = best.get((model, length))
            if pick is None:
                missing.append(phase)
                rows.append([plan, phase, f"{tokens / 1e9:.2f}B", "not measured", "-", "-"])
                continue
            h = tokens / pick["rate"] / 3600
            hours += h
            unchecked |= not pick["eligible"]
            mark = "" if pick["eligible"] else f", **NOT eligible: {pick['why']}**"
            rows.append([plan, phase, f"{tokens / 1e9:.2f}B",
                         f"{pick['rate']:,.0f} ({pick['record']['variant']}{mark})", fmt(h, 0), ""])
        totals[plan] = None if missing else hours
        note = "" if not unchecked else " - uses a variant that is not eligible"
        rows.append([f"**{plan}**", "**total**", "", "", f"**{fmt(totals[plan], 0)}**",
                     "-" if missing else f"{hours * OVERHEAD[0]:,.0f}-{hours * OVERHEAD[1]:,.0f} "
                                         f"(design {DESIGN_HOURS[plan]}){note}"])
    runs = [r for r in compressor if not r.get("error") and r.get("windows_per_s")]
    if runs:
        fastest = max(runs, key=lambda r: r["windows_per_s"])
        h = COMPRESSOR_WINDOWS / fastest["windows_per_s"] / 3600
        totals["compressor"] = h
        rows.append(["compressor", "30,000 x 4,096 windows", f"{COMPRESSOR_WINDOWS / 1e6:.0f}M windows",
                     f"{fastest['windows_per_s']:,.0f} windows/s ({fastest['variant']})", fmt(h, 1),
                     f"{h * OVERHEAD[0]:,.1f}-{h * OVERHEAD[1]:,.1f} (design {DESIGN_HOURS['compressor']})"])
    else:
        rows.append(["compressor", "30,000 x 4,096 windows", "", "not measured", "-", "-"])
    lines = ["## Projected GPU-hours (one GPU like this one)", ""]
    lines += table(["plan", "phase", "tokens", "train tokens/s used (variant)", "compute h", "with +15-25 %"], rows)
    lines += ["", "- Each phase at the fastest eligible variant of its model and length, projected at the training "
                  "accumulation (G / b micro-steps + optimizer + CPU weight EMA per update). M3a's 2k / 8k split is "
                  "assumed as M3's. The compressor figure is conservative (optimizer step after every micro-batch).",
              ""]
    return lines, totals


def runtime_section(records: list[dict]) -> list[str]:
    if not records:
        return ["## Runtime (inference)", "", "- runtime.jsonl missing.", ""]
    rows = []
    for r in records:
        if "error" in r:
            rows.append([r.get("model", "-"), str(r.get("prompt_tokens")), str(r.get("batch")), "-", "-", "-", "-",
                         "-", short_error(r["error"])])
            continue
        memory = r.get("peak_allocated_gb", r.get("peak_rss_gb"))
        rows.append([r["model"], str(r["prompt_tokens"]), str(r["batch"]), fmt(r["windows_per_s"], 2),
                     fmt(r["window_ms"], 0), fmt(r["prefill_s"], 2), str(r["slides"]), fmt(memory, 2), ""])
    lines = ["## Runtime (KV cache, windows written per second)", ""]
    lines += table(["model", "prompt", "batch", "windows/s", "ms per window step", "prefill s", "slides", "peak GB",
                    "error"], rows)
    return lines + ["", "- windows/s counts every row (batch x windows / s). A full 8,064 prompt slides: each "
                        "append drops 1,024 tokens and rebuilds the cache.", ""]


def compressor_section(compressor: list[dict], run: list[dict]) -> list[str]:
    lines = ["## Compressor at 32k (ncm-train benchmark)", ""]
    if compressor:
        rows = []
        for r in compressor:
            if r.get("error"):
                rows.append([r["variant"], str(r.get("batch_size")), "-", "-", "-", short_error(r["error"])])
                continue
            check = r.get("grad_check")
            grads = "-" if check is None else ("ok" if check.get("ok") else f"MISMATCH/{check.get('error', '')}")
            rows.append([r["variant"], str(r["batch_size"]), fmt(r["windows_per_s"], 0), fmt(r["peak_memory_gb"], 2),
                         grads, ""])
        lines += table(["variant", "batch", "windows/s", "peak GB", "compiled grads", "error"], rows) + [""]
    else:
        lines += ["- compressor_bench.json missing.", ""]
    evals = [r for r in run if r.get("event") == "eval"]
    if evals:
        last = evals[-1]
        shown = ", ".join(f"{k} {v:.4f}" for k, v in last.items() if isinstance(v, float))
        lines += [f"- Compressor run: eval at update {last.get('step')}: {shown}. Compare with M2's compressor log "
                  f"at the same update.", ""]
    return lines


def steps_section(steps: list[dict]) -> list[str]:
    rows = [[s["step"], s["status"], fmt(s.get("seconds"), 0), s.get("why", "")] for s in steps]
    hours = sum(s.get("seconds", 0) for s in steps) / 3600
    return ["## Steps", ""] + table(["step", "status", "seconds", "note"], rows) + [
        "", f"- Wall time of all steps: {hours:.2f} h.", ""]


def summarise(results: str | Path) -> tuple[str, dict]:
    results = Path(results)
    env = json.loads((results / "env.json").read_text()) if (results / "env.json").is_file() else {}
    bench = last_by(read_jsonl(results / "bench.jsonl"), "variant")
    grads = last_by(read_jsonl(results / "gradcheck.jsonl"), "variant")
    compressor_path = results / "compressor_bench.json"
    compressor = json.loads(compressor_path.read_text()) if compressor_path.is_file() else []
    run = read_jsonl(results / "compressor-run" / "metrics.jsonl")
    vram_gb = env.get("vram_gb") if isinstance(env.get("vram_gb"), (int, float)) else None
    projected, totals = projections(bench, grads, compressor, vram_gb)
    lines = [f"# First GPU test: {results.name}", ""]
    commit = results / "commit.txt"
    if commit.is_file():
        lines += [f"- Code: {commit.read_text().strip()}", ""]
    if env and "gpu" not in env:
        lines += ["- **No CUDA device: a dry run. These numbers are not GPU numbers.**", ""]
    lines += env_section(env) + projected + bench_section(bench, grads, vram_gb)
    lines += runtime_section(read_jsonl(results / "runtime.jsonl")) + compressor_section(compressor, run)
    lines += steps_section(read_jsonl(results / "steps.jsonl"))
    return "\n".join(lines), totals


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", help="the results folder run_all.sh wrote")
    parser.add_argument("--out", help="also write the markdown here")
    args = parser.parse_args(argv)
    text, _ = summarise(args.results)
    print(text, flush=True)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
