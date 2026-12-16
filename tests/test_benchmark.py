"""`ncm-train benchmark` on CPU with the tiny models: it measures, reports every part, leaves nothing behind."""

import json

import pytest
import torch
from omegaconf import OmegaConf

import ncm_train.conditioning as conditioning
from conftest import generator_config, tokenizer_config
from ncm_train.benchmark import Variant, parse_variant, run_benchmark
from ncm_train.cli import main
from ncm_train.codes_cache import encode_for_config


def write(config, path):
    OmegaConf.save(config, path)
    return str(path)


def test_variants_are_a_name_and_overrides():
    assert parse_variant("compile on: train.compile=true train.batch_size=32") == Variant(
        "compile on", ["train.compile=true", "train.batch_size=32"])
    assert parse_variant("train.compile=false") == Variant("train.compile=false", ["train.compile=false"])
    assert parse_variant("baseline") == Variant("baseline", [])  # no `=`: a name, no overrides
    assert parse_variant("as is:") == Variant("as is", [])
    # the name ends at the first colon before any `=`; a colon inside a value is part of the value
    assert parse_variant("data.codes_dir=C:/codes") == Variant("data.codes_dir=C:/codes", ["data.codes_dir=C:/codes"])
    assert parse_variant("win: data.codes_dir=C:/codes") == Variant("win", ["data.codes_dir=C:/codes"])
    assert parse_variant("cache: data.codes_dir='/a b/c:d'") == Variant("cache", ["data.codes_dir=/a b/c:d"])


def test_generator_benchmark_with_and_without_the_codes_cache(dataset, trained_tokenizer, tmp_path, capsys):
    config = generator_config(dataset, tmp_path / "configured-run", trained_tokenizer["path"])
    encode_for_config(config, ("train",), out=tmp_path / "codes", device="cpu")
    path = write(config, tmp_path / "generator.yaml")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    originals = (torch.Tensor.backward, torch.nn.utils.clip_grad_norm_, conditioning.encode_codes,
                 conditioning.corrupt_codes, conditioning.inputs_from_codes)
    main(["benchmark", "--config", path, "--warmup", "1", "--steps", "3", "--profile-steps", "2",
          "--run-dir", str(scratch), "--out", str(tmp_path / "bench.json"),
          "--variant", "plain: train.batch_size=4",
          "--variant", f"cache: train.batch_size=4 data.codes_dir={tmp_path / 'codes'}",
          "--variant", "bigger: train.batch_size=6", "train.precision=fp32"])
    table = capsys.readouterr().out
    results = {r["variant"]: r for r in json.loads((tmp_path / "bench.json").read_text())}
    plain, cached = results["plain"], results["cache"]
    for result in (plain, cached):
        assert result["error"] is None and result["batch_size"] == 4 and result["windows_per_s"] > 0
        assert result["peak_memory_gb"] is None  # CPU
        assert {"data", "corrupt", "level inputs", "forward", "backward", "grad clip", "optimizer", "other"} \
            <= set(result["parts_ms"])
        assert all(value > 0 for name, value in result["parts_ms"].items() if name != "other")
    assert "encode" in plain["parts_ms"] and "encode" not in cached["parts_ms"]
    assert cached["codes_dir"] == str(tmp_path / "codes")
    assert results["bigger"]["error"] is None and results["bigger"]["batch_size"] == 6
    assert "plain" in table and "bigger" in table and "setup GB" in table
    assert "windows/s" in table and "ms per update" in table
    # nothing left behind: no run directory, no checkpoint, no log of the configured run
    assert list(scratch.iterdir()) == []
    assert not (tmp_path / "configured-run").exists()
    # every wrapper is gone again
    assert originals == (torch.Tensor.backward, torch.nn.utils.clip_grad_norm_, conditioning.encode_codes,
                         conditioning.corrupt_codes, conditioning.inputs_from_codes)


def test_tokenizer_benchmark_times_the_parts_of_the_forward(dataset, tmp_path):
    path = write(tokenizer_config(dataset, tmp_path / "run"), tmp_path / "tokenizer.yaml")
    [result] = run_benchmark(path, [], warmup=1, steps=2, profile_steps=2, run_dir=tmp_path)
    assert result["variant"] == "as configured" and result["error"] is None
    assert result["batch_size"] == 8 and result["windows_per_s"] > 0
    parts = result["parts_ms"]
    assert {"  encoder", "  quantizer", "  decoder", "forward", "backward"} <= set(parts)
    assert "encode" not in parts
    assert parts["  encoder"] + parts["  quantizer"] + parts["  decoder"] <= parts["forward"]


def test_without_profiled_updates_there_is_no_breakdown(dataset, tmp_path):
    path = write(tokenizer_config(dataset, tmp_path / "run"), tmp_path / "tokenizer.yaml")
    [result] = run_benchmark(path, [], warmup=1, steps=2, profile_steps=0, run_dir=tmp_path)
    assert result["error"] is None and result["parts_ms"] == {} and result["profiled_step_ms"] is None


def test_a_config_error_in_any_variant_stops_before_anything_runs(dataset, tmp_path, capsys):
    path = write(tokenizer_config(dataset, tmp_path / "run"), tmp_path / "tokenizer.yaml")
    with pytest.raises(SystemExit, match="Unknown config keys"):
        main(["benchmark", "--config", path, "--variant", "fine: train.batch_size=4",
              "--variant", "typo: train.batchsize=4"])
    assert "[benchmark] fine" not in capsys.readouterr().out
    with pytest.raises(SystemExit, match="--steps must be at least 1"):
        main(["benchmark", "--config", path, "--steps", "0"])


def test_compiled_and_eager_variants_follow_each_other(dataset, tmp_path, monkeypatch):
    """The compile cache is reset before a compiled variant; the variants after it still run. (torch.compile
    is replaced by the identity here: the test is about the benchmark, not about the compiler.)"""
    compiled = []
    monkeypatch.setattr(torch, "compile", lambda model, **options: compiled.append(model) or model)
    path = write(tokenizer_config(dataset, tmp_path / "run"), tmp_path / "tokenizer.yaml")
    variants = [parse_variant(text) for text in ("compile: train.compile=true", "eager: train.compile=false",
                                                 "compile again: train.compile=true")]
    results = run_benchmark(path, variants, warmup=1, steps=2, profile_steps=2, run_dir=tmp_path)
    assert [r["error"] for r in results] == [None, None, None] and len(compiled) == 2
    assert [r["compile"] for r in results] == [True, False, True]
    assert [r["compile_mode"] for r in results] == ["default", None, "default"]
    # the compiler's counts: none for the eager variant, zero for a "compile" that never reaches dynamo
    assert [r["graph_breaks"] for r in results] == [0, None, 0]
    assert [r["recompile_limit_hits"] for r in results] == [0, None, 0]
    # inside a compiled model the forward's parts are not timed
    assert "  encoder" not in results[0]["parts_ms"] and "  encoder" in results[1]["parts_ms"]


def test_a_variant_batch_that_does_not_divide_the_configs_global_batch_runs(dataset, tmp_path):
    """The config's global batch is 16; batch 6 (from a variant) and 12 (from the base overrides) do not
    divide it. The benchmark sets the global batch to the physical batch before the config is checked."""
    path = write(tokenizer_config(dataset, tmp_path / "run"), tmp_path / "tokenizer.yaml")
    results = run_benchmark(path, [parse_variant("six: train.batch_size=6"), Variant("as given")],
                            base_overrides=["train.batch_size=12"], warmup=1, steps=2, profile_steps=0,
                            run_dir=tmp_path)
    assert [(r["error"], r["batch_size"]) for r in results] == [(None, 6), (None, 12)]


def test_the_machine_batch_counts_when_no_override_gives_one(dataset, tmp_path):
    from ncm_train.benchmark import variant_config

    machine = tmp_path / "odd.yaml"
    machine.write_text("tokenizer:\n  train:\n    batch_size: 5\n")
    path = write(tokenizer_config(dataset, tmp_path / "run"), tmp_path / "tokenizer.yaml")
    config = variant_config(path, Variant("m"), [], tmp_path / "scratch", 3, machine=str(machine))
    assert config.train.batch_size == config.train.global_batch_size == 5
    config = variant_config(path, Variant("m", ["train.batch_size=7"]), [], tmp_path / "scratch", 3,
                            machine=str(machine))
    assert config.train.batch_size == config.train.global_batch_size == 7


def test_a_missing_config_or_cache_file_is_a_clean_command_line_error(tmp_path):
    with pytest.raises(SystemExit, match="ncm-train benchmark: .*nothing.yaml"):
        main(["benchmark", "--config", str(tmp_path / "nothing.yaml")])


def test_a_wrong_codes_dir_in_any_variant_stops_before_anything_runs(dataset, trained_tokenizer, tmp_path, capsys):
    config = generator_config(dataset, tmp_path / "run", trained_tokenizer["path"])
    encode_for_config(config, ("train",), out=tmp_path / "codes", device="cpu")
    encode_for_config(config, ("train",), out=tmp_path / "partial", device="cpu", limit=10)
    path = write(config, tmp_path / "generator.yaml")
    good = f"good: data.codes_dir={tmp_path / 'codes'}"
    for bad, message in ((f"missing: data.codes_dir={tmp_path / 'nothing'}", "No train codes"),
                         (f"unfinished: data.codes_dir={tmp_path / 'partial'}", "not finished"),
                         (f"other windows: data.codes_dir={tmp_path / 'codes'} data.window.short_stories=continue",
                          "window short_stories")):
        capsys.readouterr()
        with pytest.raises(SystemExit, match=f"ncm-train benchmark: .*{message}"):
            main(["benchmark", "--config", path, "--warmup", "1", "--steps", "1", "--variant", "plain",
                  "--variant", good, "--variant", bad])
        assert "[benchmark] plain" not in capsys.readouterr().out


def test_the_reported_peak_is_the_training_peak_not_the_set_up(dataset, tmp_path, monkeypatch):
    """On a device without peak statistics the peak is the largest sample; samples before the first
    timed update (build, warm-up) go to the set-up peak. Faked here on CPU."""
    import ncm_train.benchmark as benchmark

    samples = iter([9e9, 8e9] + [2e9, 3e9, 2e9, 2e9, 2e9])  # warm-up boundaries, then timed and the end
    monkeypatch.setattr(benchmark, "_memory_now", lambda device: next(samples))
    path = write(tokenizer_config(dataset, tmp_path / "run"), tmp_path / "tokenizer.yaml")
    [result] = run_benchmark(path, [], warmup=2, steps=2, profile_steps=2, run_dir=tmp_path)
    assert result["setup_peak_memory_gb"] == 9.0 and result["peak_memory_gb"] == 3.0


def test_compiled_variants_report_graph_breaks_recompiles_and_eager_fallbacks(dataset, tmp_path, capsys):
    """A real compile (inductor, CPU). With dynamo's limit at 1, the variant that keeps it there hits the limit
    and falls back to eager; the one with the default `train.compile_cache_limit` (64) does not. The limit is
    put back after each variant."""
    import torch._dynamo as dynamo
    import torch._dynamo.config as dynamo_config

    path = write(tokenizer_config(dataset, tmp_path / "run"), tmp_path / "tokenizer.yaml")
    try:
        with dynamo_config.patch(recompile_limit=1, accumulated_recompile_limit=256):
            main(["benchmark", "--config", path, "--warmup", "2", "--steps", "1", "--profile-steps", "0",
                  "--run-dir", str(tmp_path), "--out", str(tmp_path / "bench.json"),
                  "--variant", "eager", "--variant", "compile: train.compile=true",
                  "--variant", "limit 1: train.compile=true train.compile_cache_limit=1",
                  "--variant", "no graphs: train.compile=true train.compile_mode=max-autotune-no-cudagraphs"])
            assert (dynamo_config.recompile_limit, dynamo_config.accumulated_recompile_limit) == (1, 256)
    finally:
        dynamo.reset()
    table = capsys.readouterr().out
    results = {r["variant"]: r for r in json.loads((tmp_path / "bench.json").read_text())}
    assert all(r["error"] is None for r in results.values())
    eager, compiled, limited = results["eager"], results["compile"], results["limit 1"]
    for key in ("graph_breaks", "recompiles", "eager_frames", "recompile_limit_hits", "compile_mode"):
        assert eager[key] is None
    # upstream's quantizer reads numbers back to Python (graph breaks) and runs once per level (recompiles)
    assert compiled["graph_breaks"] > 0 and compiled["recompiles"] > 0
    assert compiled["recompile_limit_hits"] == 0
    assert limited["recompile_limit_hits"] > 0 and limited["eager_frames"] >= limited["recompile_limit_hits"]
    assert limited["eager_frames"] > compiled["eager_frames"]
    assert results["no graphs"]["compile_mode"] == "max-autotune-no-cudagraphs"
    header = next(line for line in table.splitlines() if line.startswith("variant"))
    assert all(column in header for column in ("breaks", "recompiles", "eager frames", "limit hits"))
    assert "limit hits = those that reached the recompile limit" in table


def test_the_gradient_check_passes_for_every_compile_mode_on_cpu(dataset, tmp_path, capsys):
    """`--check-grads` after each compiled variant: one update of 2 micro-batches, eager vs compiled (real
    inductor on CPU, where no CUDA graph is recorded). Eager variants are not checked."""
    import torch._dynamo as dynamo

    from ncm_train.config import COMPILE_MODES

    path = write(tokenizer_config(dataset, tmp_path / "run"), tmp_path / "tokenizer.yaml")
    modes = [f"--variant={mode}: train.compile=true train.compile_mode={mode}" for mode in COMPILE_MODES]
    try:
        main(["benchmark", "--config", path, "--warmup", "1", "--steps", "1", "--profile-steps", "0",
              "--run-dir", str(tmp_path), "--out", str(tmp_path / "bench.json"), "--check-grads",
              "--variant", "eager", *modes])
    finally:
        dynamo.reset()
    table = capsys.readouterr().out
    results = {r["variant"]: r for r in json.loads((tmp_path / "bench.json").read_text())}
    assert results["eager"]["grad_check"] is None
    for mode in COMPILE_MODES:
        check = results[mode]["grad_check"]
        assert check["ok"] and check["error"] is None, (mode, check)
        assert check["max_rel_err_grads"] <= check["tolerance"] == 1e-3  # FP32 on CPU
        assert (check["micro_batches"], check["dropout"], check["fallback_random"]) == (2, "off", True)
    rows = [line for line in table.splitlines() if line.startswith(COMPILE_MODES)]
    assert len(rows) == 4 and all(row.endswith("grads ok") for row in rows)
    assert "grads: one update of 2 micro-batches, eager vs compiled, dropout off" in table
    assert "NOT PASSED" not in table
    assert list(tmp_path.glob("ncm-benchmark-*")) == []  # the check's run directories are gone too


def test_the_gradient_check_flags_gradients_that_differ(dataset, tmp_path, monkeypatch, capsys):
    """A "compiled" model whose backward doubles the gradient of its logits (the loss is unchanged): the kind
    of error a CUDA-graph replay overwriting an earlier micro-batch's gradients would make."""
    def broken_compile(model, **options):
        def forward(*args, **kwargs):
            logits, *rest = model(*args, **kwargs)
            if logits.requires_grad:
                logits.register_hook(lambda grad: grad * 2)
            return (logits, *rest)
        return forward

    monkeypatch.setattr(torch, "compile", broken_compile)
    path = write(tokenizer_config(dataset, tmp_path / "run"), tmp_path / "tokenizer.yaml")
    main(["benchmark", "--config", path, "--warmup", "1", "--steps", "1", "--profile-steps", "0",
          "--run-dir", str(tmp_path), "--out", str(tmp_path / "bench.json"), "--check-grads",
          "--variant", "broken: train.compile=true train.compile_mode=reduce-overhead"])
    table = capsys.readouterr().out
    [result] = json.loads((tmp_path / "bench.json").read_text())
    check = result["grad_check"]
    assert not check["ok"] and check["max_rel_err_loss"] == 0.0 and check["max_rel_err_grads"] > 0.5
    assert "[benchmark] broken gradient check: grads MISMATCH (max rel err" in table
    row = next(line for line in table.splitlines() if line.startswith("broken "))
    assert "grads MISMATCH (max rel err" in row
    assert "!!! GRADIENT CHECK NOT PASSED: broken." in table


def test_a_gradient_check_that_fails_to_run_is_not_a_pass(dataset, tmp_path, monkeypatch, capsys):
    import ncm_train.benchmark as benchmark

    def fail(config, run_dir):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(torch, "compile", lambda model, **options: model)
    monkeypatch.setattr(benchmark, "check_gradients", fail)
    path = write(tokenizer_config(dataset, tmp_path / "run"), tmp_path / "tokenizer.yaml")
    [result] = run_benchmark(path, [parse_variant("c: train.compile=true")], warmup=1, steps=1, profile_steps=0,
                             run_dir=tmp_path, check_grads=True)
    assert result["error"] is None  # the timed run itself is fine
    assert result["grad_check"] == {"ok": False, "error": "RuntimeError: CUDA out of memory"}
    table = benchmark.format_table([result])
    assert "CHECK FAILED (RuntimeError: CUDA out of memory)" in table and "NOT PASSED: c." in table


def test_compare_gradients_uses_the_precision_tolerance_and_a_floor_for_tiny_gradients():
    from ncm_train.benchmark import compare_gradients

    eager = ([2.0, 2.0], {"big": torch.tensor([3.0, 4.0]), "tiny": torch.tensor([1e-9])})
    close = ([2.02, 2.0], {"big": torch.tensor([3.03, 4.0]), "tiny": torch.tensor([2e-9])})
    # the tiny gradient differs by 100 % of itself, but only by 2e-10 of the total norm (5): not counted as error
    assert compare_gradients(eager, close, "bf16")["ok"]
    assert not compare_gradients(eager, close, "fp32")["ok"]  # 1 % is above FP32's 1e-3
    result = compare_gradients(eager, (eager[0], {"big": torch.tensor([6.0, 8.0]), "tiny": torch.tensor([1e-9])}),
                               "bf16")
    assert not result["ok"] and result["worst_parameter"] == "big" and result["max_rel_err_grads"] == 1.0
    one_only = compare_gradients(eager, (eager[0], {"big": torch.tensor([3.0, 4.0])}), "bf16")
    assert not one_only["ok"] and one_only["parameters_with_gradient_in_one_only"] == ["tiny"]
    nan = compare_gradients(eager, ([float("nan"), 2.0], eager[1]), "bf16")
    assert not nan["ok"]


def test_eager_frames_count_failed_compiles_not_frames_skipped_on_purpose():
    """A function with no tensor operation is skipped by dynamo on purpose and counts as compiled; a graph
    break inside a loop makes dynamo run the frame eagerly and counts."""
    import torch._dynamo as dynamo

    from ncm_train.benchmark import _CompileCounts

    def python_only(n):
        return [i for i in range(n)]

    def break_in_loop(x):
        for _ in range(3):
            x = x + 1
            if x.sum().item() > 100:
                x = x * 2
        return x

    def counted(function, argument):
        dynamo.reset()
        counts = _CompileCounts()
        counts.start()
        try:
            torch.compile(function, backend="eager")(argument)
        finally:
            found = counts.stop()
            dynamo.reset()
        return found["eager_frames"]

    assert counted(python_only, 3) == 0
    assert counted(break_in_loop, torch.ones(3)) == 1


def test_a_variant_whose_build_fails_leaves_dynamo_as_it_was(dataset, tmp_path, monkeypatch):
    import torch._dynamo as dynamo
    import torch._dynamo.config as dynamo_config

    from ncm_train.tokenizer_trainer import TokenizerTrainer

    def broken_start(self):  # runs in the trainer's constructor after the model is compiled (limits raised)
        raise RuntimeError("no model today")

    monkeypatch.setattr(TokenizerTrainer, "on_fresh_start", broken_start)
    callbacks = list(dynamo.callback_handler.start_callbacks)
    limits = (dynamo_config.recompile_limit, dynamo_config.accumulated_recompile_limit)
    path = write(tokenizer_config(dataset, tmp_path / "run"), tmp_path / "tokenizer.yaml")
    [result] = run_benchmark(path, [parse_variant("c: train.compile=true train.compile_cache_limit=999")],
                             warmup=1, steps=1, profile_steps=0, run_dir=tmp_path)
    assert result["error"] == "RuntimeError: no model today"
    assert dynamo.callback_handler.start_callbacks == callbacks
    assert (dynamo_config.recompile_limit, dynamo_config.accumulated_recompile_limit) == limits
