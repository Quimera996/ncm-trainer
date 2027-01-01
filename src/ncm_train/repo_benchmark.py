"""`ncm-train m3-bench`: speed and memory of the ncm-repo trainer, variant by variant (design section 7, "First GPU
test").

A bench config is an ncm-repo training config (configs/m3/bench.yaml) whose `bench.variants` each name a list of
overrides (model file, sequence length, micro-batch, checkpointing, attention flex / split, compile). For every variant
a trainer is built in a fresh run directory (nothing is saved or evaluated), its first phase is run for
`bench.warmup_steps` + `bench.steps` updates (the phase is cut to that many, later phases dropped: the
trainer's data budget check sees only what the bench reads), and per update it times, the device synchronised
between the parts:

    data      the host batch (packed sequences, pieces, corruption draws) and its copy to the device; prefetching is
              off here, so this is the loader's cost that prefetching hides in training (it must stay well below one
              update: data wait < 2 %)
    codes     the frozen compressor's codes and the code inputs
    layout    the layout and its FlexAttention block mask (or the split plan), built outside compiled code
    forward   the model forward and the chunked loss
    backward
    optimizer unscale, clip, AdamW step

and reports per micro-step means (ms), the median update time, tokens/s, windows/s and sequences/s over the timed
updates, the first update's time (with compile or FlexAttention it holds their compile time: `compile_s` = first update
- median update), and the peak memory (CUDA: max allocated and reserved; CPU: the process's peak RSS). Also: every
update's time (`update_times_s`, warm-up included), the median data time, `micro_step_ms` (the median update without
its optimizer step and host batch, per micro-batch: what a training update of another accumulation repeats),
`ema_ms` (one weight-EMA update in host memory, as the M3 configs train), and with compile dynamo's graph breaks,
recompiles and eager frames (`benchmark._CompileCounts`).

Each variant runs in its own Python process (`isolate`, the default), so a CUDA fault, a fragmented allocator or memory
a failed variant leaked cannot spoil the variants after it; a variant whose process fails, runs out of memory or dies
gets a record with its error, and the others still run.

`--check-grads` adds, per variant, the gradients of one micro-batch by the variant's path against the eager reference
(FlexAttention on CUDA, the dense mask elsewhere; no compile, no checkpointing): `grad_max_rel` is the largest
difference relative to each parameter's largest gradient. It is how compile, checkpointing and the split fallback are
checked on the GPU. A gradient check that fails (the eager reference runs without checkpointing, so at 8k or on a
full-size model it may not fit) leaves the variant's timing in place and adds `grad_check_error`."""

from __future__ import annotations

import json
import resource
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

from ncm_train.data import batch_to
from ncm_train.repo_data import RepoBatch

SECTIONS = ("data", "codes", "layout", "forward", "backward", "optimizer")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_memory(device: torch.device) -> dict:
    if device.type == "cuda":
        return {"peak_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9,
                "peak_reserved_gb": torch.cuda.max_memory_reserved(device) / 1e9}
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"peak_rss_gb": rss / (1e9 if sys.platform == "darwin" else 1e6)}


def variant_list(config_path: str | Path, names: list[str] | None = None) -> list[dict]:
    """{name, overrides} of every bench variant of the file (the config as it is when it lists none); `names` keeps
    only those. Nothing is built or checked here: each variant's config is made where it runs."""
    content = OmegaConf.load(config_path)
    variants = list(OmegaConf.to_container(content.get("bench", {}).get("variants", []) or [], resolve=True))
    if not variants:
        variants = [{"name": "config", "overrides": []}]
    known = [v["name"] for v in variants]
    if names:
        missing = [name for name in names if name not in known]
        if missing:
            raise ValueError(f"no bench variant {', '.join(missing)}; the config has {', '.join(known)}")
        variants = [v for v in variants if v["name"] in names]
    return variants


def variant_config(config_path: str | Path, variant: dict, overrides: list[str] | None = None):
    """The finalized config of one variant: the file, the variant's overrides, then the command line's."""
    from ncm_train.config import load_config

    return load_config(config_path, [*(variant.get("overrides") or []), *(overrides or [])])


def bench_variant(name: str, config, run_dir: Path, warmup: int, steps: int, check_grads: bool = False) -> dict:
    from ncm_train.repo_trainer import RepoTrainer

    config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    config.run_dir = str(run_dir)
    config.log.every_steps = 0
    config.eval.every_steps = 0
    config.checkpoint.every_steps = 0
    config.checkpoint.every_minutes = 0
    config.train.ema.enabled = False
    # the bench runs the first phase's first warmup + steps updates and nothing else: the trainer's data budget
    # check (and the schedule) see that run, so a small packed set (the GPU test's subset) passes the check
    config.train.phases = config.train.phases[:1]
    config.train.phases[0].steps = max(warmup + steps, 1)
    config.train.max_steps = config.train.phases[0].steps
    phase = config.train.phases[0]
    started = time.perf_counter()
    trainer = RepoTrainer(config)
    build_s = time.perf_counter() - started
    device = trainer.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    batch_size, accumulation = trainer.batch_plan(0)
    checkpointing = str(phase.checkpointing)
    trainable = [p for p in trainer.model.parameters() if p.requires_grad]
    trainer.model.train()
    updates, losses = [], []
    compile_counts = None
    if config.train.compile:
        import torch._dynamo as dynamo

        from ncm_train.benchmark import _CompileCounts

        dynamo.reset()
        compile_counts = _CompileCounts()
        compile_counts.start()
    try:
        _timed_updates(trainer, config, device, warmup + steps, batch_size, accumulation, checkpointing, trainable,
                       updates, losses)
    finally:
        counts = compile_counts.stop() if compile_counts is not None else {}
    timed = updates[warmup:] or updates
    median = statistics.median(u["update"] for u in timed)
    sequences = int(phase.global_batch_size)
    length = int(phase.seq_len)
    micro_steps = accumulation
    # one micro-step of model work: the update without its optimizer step and without the host batch (prefetched in
    # training), per micro-batch; a training update is accumulation x this + optimizer + EMA (summarise.py)
    micro = statistics.median((u["update"] - u["optimizer"] - u["data"]) / micro_steps for u in timed)
    result = {
        "variant": name,
        "device": str(device),
        "model": f"{config.model.n_layer}x{config.model.n_embd}",
        "seq_len": length,
        "batch_size": batch_size,
        "accumulation": accumulation,
        "global_batch_size": sequences,
        "attention": trainer.attention,
        "checkpointing": checkpointing,
        "compile": bool(config.train.compile),
        "precision": trainer.precision.name,
        "updates_timed": len(timed),
        "update_s": median,
        "update_times_s": [u["update"] for u in updates],
        "first_update_s": updates[0]["update"],
        "compile_s": max(updates[0]["update"] - median, 0.0),
        "build_s": build_s,
        "tokens_per_s": sequences * length / median,
        "windows_per_s": sequences * length / trainer.window / median,
        "sequences_per_s": sequences / median,
        **{f"{section}_ms": 1000 * statistics.mean(u[section] for u in timed) / micro_steps
           for section in SECTIONS if section not in ("optimizer", "data")},
        "data_ms": 1000 * statistics.median(u["data"] for u in timed) / micro_steps,
        "micro_step_ms": 1000 * micro,
        "optimizer_ms": 1000 * statistics.median(u["optimizer"] for u in timed),
        "data_share": statistics.median(u["data"] for u in timed) / median,
        "last_loss": losses[-1],
        **counts,
        **_peak_memory(device),
    }
    result["ema_ms"] = ema_update_ms(trainer.model)
    if check_grads:
        try:
            result["grad_max_rel"] = gradient_check(trainer, checkpointing)
        except Exception as error:  # noqa: BLE001 - the timing above stays the variant's result
            kind = "out of memory" if "out of memory" in str(error).lower() else type(error).__name__
            result["grad_check_error"] = f"{kind}: {error}"[:2000]
            trainer.optimizer.zero_grad(set_to_none=True)
    return result


def ema_update_ms(model) -> float | None:
    """One weight-EMA update as training runs it (`train.ema.device: cpu`, the M3 configs): the average in host
    memory, updated from the device weights after every optimizer step. Its time is added to each projected update.
    None when it cannot run (host memory)."""
    from ncm_train.weight_ema import WeightEma

    try:
        ema = WeightEma(model, 0.999, True, "cpu")
        ema.update(model)  # the first one may allocate
        _sync(next(model.parameters()).device)
        start = time.perf_counter()
        ema.update(model)
        _sync(next(model.parameters()).device)
        elapsed = time.perf_counter() - start
    except (RuntimeError, MemoryError):
        return None
    del ema
    return 1000 * elapsed


def _timed_updates(trainer, config, device, count, batch_size, accumulation, checkpointing, trainable, updates,
                   losses) -> None:
    """`count` updates, each timed by parts (module docstring), appended to `updates` (and their losses)."""
    with trainer.training_settings():
        for step in range(count):
            times = dict.fromkeys(SECTIONS, 0.0)
            timings: dict = {}
            _sync(device)
            update_start = time.perf_counter()
            trainer.optimizer.zero_grad(set_to_none=True)
            for micro in range(accumulation):
                mark = time.perf_counter()
                batch = batch_to(trainer.host_batch(step, micro, batch_size), device)
                _sync(device)
                times["data"] += time.perf_counter() - mark
                prepared = trainer.prepare(RepoBatch.from_tensors(batch), timings=timings)
                mark = time.perf_counter()
                hidden = trainer.forward_hidden(prepared, checkpointing)
                loss, _ = trainer.loss_of(prepared, hidden)
                _sync(device)
                times["forward"] += time.perf_counter() - mark
                mark = time.perf_counter()
                trainer.scaler.scale(loss / accumulation).backward()
                _sync(device)
                times["backward"] += time.perf_counter() - mark
                losses.append(float(loss.detach()))
            mark = time.perf_counter()
            trainer.scaler.unscale_(trainer.optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, float(config.train.grad_clip) or float("inf"))
            trainer.scaler.step(trainer.optimizer)
            trainer.scaler.update()
            _sync(device)
            times["optimizer"] = time.perf_counter() - mark
            times["codes"], times["layout"] = timings.get("codes_s", 0.0), timings.get("layout_s", 0.0)
            times["update"] = time.perf_counter() - update_start
            updates.append(times)


def gradient_check(trainer, checkpointing: str) -> float:
    """The largest gradient difference (relative to each parameter's largest gradient) of one micro-batch between the
    trainer's path (its forward model, attention and checkpointing) and the eager reference (the model itself, flex on
    CUDA, dense elsewhere, no checkpointing)."""
    reference = "flex" if trainer.device.type == "cuda" else "dense"
    if reference == "flex":
        # the compiled FlexAttention kernel for the uncompiled reference model; `RepoTrainer.build` installs it only
        # for flex variants, and without it a split variant's reference would materialise every score (N^2)
        from ncm_train import repo_trainer

        repo_trainer._use_compiled_flex()
    batch_size, _ = trainer.batch_plan(0)
    batch = RepoBatch.from_tensors(batch_to(trainer.host_batch(0, 0, batch_size), trainer.device))
    gradients = []
    for model, attention, mode in ((trainer.forward_model, trainer.attention, checkpointing),
                                   (trainer.model, reference, "off")):
        trainer.optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(0)
        prepared = trainer.prepare(batch, attention=attention)
        hidden = trainer.forward_hidden(prepared, mode, attention=attention, model=model)
        loss, _ = trainer.loss_of(prepared, hidden)
        loss.backward()
        gradients.append({n: p.grad.detach().float().clone() for n, p in trainer.model.named_parameters()
                          if p.grad is not None})
    worst = 0.0
    for name, ref in gradients[1].items():
        scale = float(ref.abs().max()) or 1e-12
        worst = max(worst, float((gradients[0][name] - ref).abs().max()) / scale)
    trainer.optimizer.zero_grad(set_to_none=True)
    return worst


def run_one(config_path: str | Path, variant: dict, overrides: list[str] | None, warmup: int | None,
            steps: int | None, check_grads: bool, run_dir: Path) -> dict:
    """One variant in this process: its config is made and checked here, so a bad override fails this variant only.
    Any error becomes the variant's record."""
    name = variant["name"]
    try:
        config = variant_config(config_path, variant, overrides)
        first = int(config.bench.warmup_steps) if warmup is None else int(warmup)
        count = int(config.bench.steps) if steps is None else int(steps)
        return bench_variant(name, config, run_dir, first, count, check_grads)
    except Exception as error:  # noqa: BLE001 - every failure is the variant's result (out of memory included)
        kind = "out of memory" if "out of memory" in str(error).lower() else type(error).__name__
        return {"variant": name, "error": f"{kind}: {error}"[:2000]}
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_isolated(config_path, variant, overrides, warmup, steps, check_grads, run_dir: Path) -> dict:
    """`run_one` in a child Python process; its record comes back through a JSON file. A child that dies (a CUDA
    fault, the kernel's out-of-memory killer) gets a record with its exit code and the end of its output."""
    import os
    import subprocess

    run_dir.mkdir(parents=True, exist_ok=True)
    result = run_dir / "bench-result.json"
    request = run_dir / "bench-request.json"
    request.write_text(json.dumps({"config": str(Path(config_path).resolve()), "variant": variant,
                                   "overrides": list(overrides or []), "warmup": warmup, "steps": steps,
                                   "check_grads": check_grads, "run_dir": str(run_dir / "run"),
                                   "result": str(result)}))
    process = subprocess.run([sys.executable, "-m", "ncm_train.repo_benchmark", str(request)], env=dict(os.environ),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    sys.stdout.write(process.stdout)
    if result.is_file():
        return json.loads(result.read_text())
    tail = process.stdout.strip().splitlines()[-5:]
    return {"variant": variant["name"], "error": f"the variant's process ended with code {process.returncode}: "
                                                 + " | ".join(tail)[:2000]}


def run_repo_benchmark(config_path: str | Path, overrides: list[str] | None = None, names: list[str] | None = None,
                       warmup: int | None = None, steps: int | None = None, check_grads: bool = False,
                       run_root: str | Path | None = None, out: str | Path | None = None,
                       isolate: bool = True) -> list[dict]:
    """Bench every variant (module docstring), each in its own process unless `isolate` is false; one JSON line per
    variant in `out` when given. A variant that fails gets a record with its error, and the others still run."""
    results = []
    with tempfile.TemporaryDirectory(prefix="ncm-m3-bench-") as scratch:
        root = Path(run_root) if run_root else Path(scratch)
        for index, variant in enumerate(variant_list(config_path, names)):
            run_dir = root / f"{index:02d}-{variant['name']}"
            if isolate:
                record = _run_isolated(config_path, variant, overrides, warmup, steps, check_grads, run_dir)
            else:
                record = run_one(config_path, variant, overrides, warmup, steps, check_grads, run_dir)
            results.append(record)
            print(format_row(record), flush=True)
            if out:
                with open(out, "a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record) + "\n")
    return results


def format_row(record: dict) -> str:
    if "error" in record:
        return f"[m3-bench] {record['variant']}: {record['error']}"
    memory = record.get("peak_allocated_gb", record.get("peak_rss_gb"))
    grads = f" | grads {record['grad_max_rel']:.1e}" if "grad_max_rel" in record else ""
    if record.get("recompiles") or record.get("graph_breaks"):
        grads += f" | recompiles {record['recompiles']} graph breaks {record['graph_breaks']}"
    if "grad_check_error" in record:
        grads = f" | grad check failed: {record['grad_check_error'][:80]}"
    return (f"[m3-bench] {record['variant']}: {record['model']} seq {record['seq_len']} b{record['batch_size']}"
            f"x{record['accumulation']} {record['attention']}/{record['checkpointing']}"
            f"{'/compiled' if record['compile'] else ''} | {record['tokens_per_s']:,.0f} tok/s "
            f"{record['windows_per_s']:,.1f} win/s | update {record['update_s']:.3f}s (first "
            f"{record['first_update_s']:.1f}s) | data {record['data_ms']:.1f} codes {record['codes_ms']:.1f} layout "
            f"{record['layout_ms']:.1f} fwd {record['forward_ms']:.1f} bwd {record['backward_ms']:.1f} opt "
            f"{record['optimizer_ms']:.1f} ms | mem {memory:.2f} GB{grads}")


def _child(request_path: str) -> None:
    """The child process of `_run_isolated`: run the variant, write its record."""
    request = json.loads(Path(request_path).read_text())
    record = run_one(request["config"], request["variant"], request["overrides"], request["warmup"], request["steps"],
                     request["check_grads"], Path(request["run_dir"]))
    Path(request["result"]).write_text(json.dumps(record))


if __name__ == "__main__":
    _child(sys.argv[1])
