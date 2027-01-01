"""The first GPU test's helpers (scripts/m3_gpu_test/, docs/m3-gpu-test.md), on CPU with tiny synthetic data: the
untrained compressor export, the data subset (the bench runs on it alone), the bench's phase cut and its non-fatal
gradient check, the runtime speed script and the summariser's projection."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

from ncm_train.upstream import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts" / "m3_gpu_test"))

import data_subset  # noqa: E402
import make_dry_run  # noqa: E402
import runtime_speed  # noqa: E402
import summarise  # noqa: E402
from make_untrained_compressor import write_untrained_compressor  # noqa: E402


@pytest.fixture(scope="module")
def dry(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("dry") / "run"
    make_dry_run.main(["--out", str(out)])
    return out


def test_untrained_compressor_loads_and_is_deterministic(dry, tmp_path):
    from ncm_train.checkpoint import load_checkpoint, state_fingerprint
    from ncm_train.generator_trainer import load_frozen_tokenizer

    vqvae, config, fingerprint = load_frozen_tokenizer(dry / "compressor-untrained" / "tokenizer.pt",
                                                       torch.device("cpu"))
    assert config["vqvae"]["in_vocab_size"] == make_dry_run.VOCAB and not vqvae.training
    info = json.loads((dry / "compressor-untrained" / "untrained.json").read_text())
    assert info["fingerprint"] == fingerprint and "UNTRAINED" in info["what"]
    again = write_untrained_compressor(dry / "configs" / "compressor.yaml", tmp_path / "again")
    assert state_fingerprint(load_checkpoint(again)["model"]) == fingerprint
    other = write_untrained_compressor(dry / "configs" / "compressor.yaml", tmp_path / "other", seed=1)
    assert state_fingerprint(load_checkpoint(other)["model"]) != fingerprint


def test_untrained_compressor_refuses_a_generator_config(tmp_path):
    with pytest.raises(ValueError, match="not a compressor"):
        write_untrained_compressor(REPO_ROOT / "configs" / "m3" / "bench.yaml", tmp_path / "x")


def test_subset_holds_every_manifest_and_only_the_planned_parts(dry):
    full, packed = dry / "full", dry / "packed"
    manifests = sorted(p.relative_to(full) for p in full.rglob("manifest.json"))
    assert sorted(p.relative_to(packed) for p in packed.rglob("manifest.json")) == manifests
    all_parts = list(full.rglob("part-*.tokens.bin.zst"))
    kept = list(packed.rglob("part-*.tokens.bin.zst"))
    assert 0 < len(kept) < len(all_parts)
    listed = (dry / "subset.txt").read_text().split()
    assert len(listed) == len(manifests) + 3 * len(kept)
    # the bench alone needs one group of buffer_parts (4) parts of the train split
    bench = data_subset.bench_parts(dry / "configs" / "bench.yaml", full)
    assert len(bench) == 4 and all("train" in str(folder) for folder, _ in bench)


def test_bench_runs_on_the_subset_alone(dry):
    """The bench reads nothing outside the subset (a missing part would fail it), and its phase is cut to the updates
    it runs: 1,000 updates would be more than the tiny data hold (the data budget check refuses that)."""
    from ncm_train.repo_benchmark import run_repo_benchmark

    results = run_repo_benchmark(dry / "configs" / "bench.yaml", names=["m3-2k-b1-selective", "m3-8k-b1-full"],
                                 isolate=False)
    assert all("error" not in r for r in results), results
    assert [r["seq_len"] for r in results] == [4 * make_dry_run.WINDOW, 16 * make_dry_run.WINDOW]


def test_a_failing_gradient_check_keeps_the_timing(dry, monkeypatch):
    import ncm_train.repo_benchmark as repo_benchmark

    def broken(*args, **kwargs):
        raise RuntimeError("CUDA out of memory. Tried to allocate 9 GiB")

    monkeypatch.setattr(repo_benchmark, "gradient_check", broken)
    [record] = repo_benchmark.run_repo_benchmark(dry / "configs" / "bench.yaml", names=["m3-2k-b1-off"],
                                                 check_grads=True, isolate=False)
    assert record["tokens_per_s"] > 0 and "grad_max_rel" not in record
    assert record["grad_check_error"].startswith("out of memory")
    assert "grad check failed" in repo_benchmark.format_row(record)


def test_runtime_speed_writes_one_record_per_case(dry, tmp_path):
    out = tmp_path / "runtime.jsonl"
    runtime_speed.main(["--model-file", str(dry / "configs" / "model_m3.yaml"), "--tokenizer",
                        str(dry / "compressor-untrained" / "tokenizer.pt"), "--prompts", "64,240,300",
                        "--batches", "1,3", "--windows", "4", "--max-context", "256", "--slide-tokens", "64",
                        "--device", "cpu", "--out", str(out)])
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(records) == 6
    short, full = records[0], records[2]
    assert short["slides"] == 0 and short["final_stream"] == 64 + 3 * make_dry_run.WINDOW
    assert full["slides"] == 1 and full["final_stream"] == 240 - 64 + 3 * make_dry_run.WINDOW
    assert full["windows_per_s"] > 0
    assert all("capacity" in r["error"] for r in records[4:])  # 300 > 256 - 16


def test_summary_projects_gpu_hours(tmp_path):
    def record(variant, seq, micro_ms, batch=1, checkpointing="off", attention="flex", reserved=20.0):
        return {"variant": variant, "device": "cuda:0", "model": "22x1536", "seq_len": seq, "batch_size": batch,
                "accumulation": 4 // batch, "attention": attention, "checkpointing": checkpointing, "compile": True,
                "tokens_per_s": 1000.0, "windows_per_s": 8.0, "update_s": 1.0, "compile_s": 60.0,
                "data_share": 0.01, "layout_ms": 5.0, "peak_allocated_gb": reserved - 1, "peak_reserved_gb": reserved,
                "micro_step_ms": micro_ms, "optimizer_ms": 100.0, "ema_ms": 50.0, "recompiles": 0, "graph_breaks": 0}

    bench = [
        record("m3-2k-b1-off", 2048, 500.0, reserved=31.0),          # fastest at 2k, but 31 / 32 GB reserved
        record("m3-2k-b1-selective", 2048, 700.0, checkpointing="selective"),  # grads 0.05: not eligible
        record("m3-2k-b1-full", 2048, 900.0, checkpointing="full"),  # eligible
        record("m3-8k-b1-full", 8192, 3000.0, checkpointing="full"),  # eligible by its path (m3-2k-b1-full's check)
        {"variant": "m3-8k-b1-selective", "error": "out of memory: x"},
        record("m3a-2k-b2-sel", 2048, 400.0, batch=2, checkpointing="selective"),  # its path failed: not eligible
    ]
    (tmp_path / "bench.jsonl").write_text("".join(json.dumps(r) + "\n" for r in bench))
    grads = [{**record("m3-2k-b1-off", 2048, 1.0), "grad_max_rel": 0.001},
             {**record("m3-2k-b1-selective", 2048, 1.0, checkpointing="selective"), "grad_max_rel": 0.05},
             {**record("m3-2k-b1-full", 2048, 1.0, checkpointing="full"), "grad_max_rel": 0.002}]
    (tmp_path / "gradcheck.jsonl").write_text("".join(json.dumps(r) + "\n" for r in grads))
    (tmp_path / "env.json").write_text(json.dumps({"gpu": "RTX 5090", "vram_gb": 32.0}))
    (tmp_path / "compressor_bench.json").write_text(json.dumps([{"variant": "eager b256", "batch_size": 256,
                                                                 "windows_per_s": 1600.0, "peak_memory_gb": 9.0}]))
    text, totals = summarise.summarise(tmp_path)

    def rate(length, micro_ms, batch=1):  # G / b micro-steps + optimizer (100 ms) + EMA (50 ms) per update
        sequences = summarise.TRAIN_GLOBAL_BATCH[length]
        return sequences * length / ((sequences // batch * micro_ms + 150.0) / 1000)

    assert totals["m3"] == pytest.approx(15.5e9 / rate(2048, 900.0) / 3600 + 2.7e9 / rate(8192, 3000.0) / 3600)
    assert totals["m3a"] is None  # M3a at 8k was not measured
    # M3a at 2k: no eligible variant, so the fastest that ran is used and marked
    assert totals["m3a-ab"] == pytest.approx(1e9 / rate(2048, 400.0, batch=2) / 3600)
    assert "NOT eligible: grads" in text
    assert totals["compressor"] == pytest.approx(30_000 * 4_096 / 1600 / 3600)
    assert "OOM" in text and "above 0.01" in text and "memory 97%" in text and "(path)" in text


def test_training_batches_match_the_m3_configs():
    from ncm_train.config import load_config

    for name in ("train_m3.yaml", "train_m3a.yaml"):
        config = load_config(REPO_ROOT / "configs" / "m3" / name)
        assert {int(p.seq_len): int(p.global_batch_size) for p in config.train.phases} == summarise.TRAIN_GLOBAL_BATCH


def test_gradient_check_installs_compiled_flex_for_a_flex_reference(monkeypatch):
    """On CUDA the reference is flex, also for a split variant (whose build never installs the compiled kernel):
    the check must install it before the reference runs, or the reference materialises every score."""
    import ncm_train.repo_benchmark as repo_benchmark
    import ncm_train.repo_trainer as repo_trainer

    calls = []
    monkeypatch.setattr(repo_trainer, "_use_compiled_flex", lambda: calls.append("installed"))

    class Stop(Exception):
        pass

    class SplitTrainerOnCuda:
        device = torch.device("cuda")
        attention = "split"

        def batch_plan(self, step):
            calls.append("batch")
            raise Stop

    with pytest.raises(Stop):
        repo_benchmark.gradient_check(SplitTrainerOnCuda(), "selective")
    assert calls == ["installed", "batch"]
    SplitTrainerOnCuda.device = torch.device("cpu")  # the dense reference needs no kernel
    calls.clear()
    with pytest.raises(Stop):
        repo_benchmark.gradient_check(SplitTrainerOnCuda(), "selective")
    assert calls == ["batch"]


def test_default_subset_is_all_the_bench_and_the_compressor_bench_read(dry, tmp_path):
    """The default subset (no --compressor-eval), and the bench's parts alone: each run reads only its planned parts
    (a part outside the copy is missing and would fail the run)."""
    from ncm_train.benchmark import parse_variant, run_benchmark
    from ncm_train.repo_benchmark import run_repo_benchmark

    full, configs = dry / "full", dry / "configs"
    bench_only = tmp_path / "bench-only"
    data_subset.main(["--packed", str(full), "--out", str(tmp_path / "bench.txt"), "--bench-config",
                      str(configs / "bench.yaml"), "--compressor-steps", "0", "--copy-to", str(bench_only)])
    assert len(list(bench_only.rglob("part-*.tokens.bin.zst"))) == 4
    names = ["m3-2k-b1-off", "m3-2k-b2-selective", "m3-8k-b1-full", "m3-8k-b1-split-full", "m3a-2k-b2-off",
             "m3a-8k-b1-full"]
    results = run_repo_benchmark(configs / "bench.yaml", [f"data.train=[{bench_only / 'train'}]",
                                                          f"data.valid=[{bench_only / 'validation'}]"],
                                 names=names, isolate=False)
    assert all("error" not in r for r in results), [r.get("error") for r in results]

    default = tmp_path / "default"
    data_subset.main(["--packed", str(full), "--out", str(tmp_path / "default.txt"), "--bench-config",
                      str(configs / "bench.yaml"), "--compressor-config", str(configs / "compressor.yaml"),
                      "--copy-to", str(default)])
    assert not list(default.glob("validation/*/pass-*/part-*"))  # the benches read no validation part
    overrides = data_subset.compressor_overrides(default)
    (tmp_path / "scratch").mkdir()
    compressor = run_benchmark(str(configs / "compressor.yaml"), [parse_variant("eager: ")], overrides,
                               warmup=5, steps=20, profile_steps=10, run_dir=str(tmp_path / "scratch"))
    assert not compressor[0].get("error"), compressor[0].get("error")


def test_standin_is_a_consistent_packing_of_real_parts(dry, tmp_path):
    from make_standin import write_standin

    from ncm_train.repo_data import PackedSplit

    counts = write_standin(dry / "full" / "train" / "code" / "pass-0", tmp_path / "standin", 3, 1)
    assert counts == {"train": {"parts": 3, "sequences": 12}, "validation": {"parts": 1, "sequences": 4}}
    train = PackedSplit([tmp_path / "standin" / "train"], seed=1, buffer_parts=1, verify=True)
    valid = PackedSplit([tmp_path / "standin" / "validation"], seed=1, buffer_parts=1, verify=True)
    assert (train.split, valid.split, train.n_parts) == ("train", "validation", 3)
    for part in train.order(0):  # every copied part loads and matches the packer's SHA-256 under its new name
        assert len(train.sequence(part, 0).tokens) == make_dry_run.SEQ_LEN
    with pytest.raises(ValueError, match="verified parts"):
        write_standin(dry / "full" / "train" / "code" / "pass-0", tmp_path / "more", 10, 10)
