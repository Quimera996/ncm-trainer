"""Speed settings that change no arithmetic: `train.prefetch_batches` (both stages) and `train.cudnn_benchmark`, and
the lean quantizer's forward under `torch.compile` (no graph break inside its level loop)."""

import json
import threading

import pytest
import torch

from conftest import generator_config, tokenizer_config
from ncm_train.data import BatchPrefetcher
from ncm_train.runtime import use_cudnn_benchmark
from ncm_train.tokenizer_trainer import TokenizerTrainer

TIMING = ("steps_per_s", "windows_per_s", "tokens_per_s", "elapsed_s")


def records(run_dir):
    lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    return [{k: v for k, v in r.items() if k not in TIMING} for r in map(json.loads, lines) if r["event"] == "train"]


def weights(trainer):
    return {name: value.clone() for name, value in trainer.model.state_dict().items()}


def record_loads(trainer) -> list:
    """Make `trainer.host_batch` note each (update, micro-batch) it loads; returns the list it fills."""
    seen, host_batch = [], trainer.host_batch
    trainer.host_batch = lambda step, micro, size: seen.append((step, micro)) or host_batch(step, micro, size)
    return seen


@pytest.mark.parametrize("lean", [False, True], ids=["upstream quantizer", "lean quantizer"])
def test_prefetching_trains_bit_for_bit_the_same(dataset, tmp_path, lean):
    """8 updates of 3 micro-batches with nested dropout: the same windows in the same order, the same random
    draws, so the same losses and weights, with and without prefetching; also when resumed midway."""
    runs = {}
    for prefetch in (False, True):
        config = tokenizer_config(dataset, tmp_path / str(prefetch), max_steps=8, global_batch_size=24, batch_size=8,
                                  lean_quantizer=lean, prefetch_batches=prefetch)
        trainer = TokenizerTrainer(config)
        seen = record_loads(trainer)
        trainer.fit()
        runs[prefetch] = (records(tmp_path / str(prefetch)), weights(trainer), seen)
    (plain_records, plain_weights, plain_seen), (records_, weights_, seen) = runs[False], runs[True]
    assert plain_records == records_
    assert all(torch.equal(value, weights_[name]) for name, value in plain_weights.items())
    order = [(step, micro) for step in range(8) for micro in range(3)]
    assert plain_seen == order and seen == order, "every micro-batch loaded once, in training order, none past the end"
    # resumed after update 3 (checkpoints every 3 updates): the same records as the run without a break
    config = tokenizer_config(dataset, tmp_path / "resumed", max_steps=3, global_batch_size=24, batch_size=8,
                              lean_quantizer=lean)
    TokenizerTrainer(config).fit()
    config.train.max_steps = 8
    resumed = TokenizerTrainer(config, resume=True)
    resumed.fit()
    assert records(tmp_path / "resumed") == plain_records
    assert all(torch.equal(value, resumed.model.state_dict()[name]) for name, value in plain_weights.items())


def test_the_prefetcher_loads_ahead_in_the_background_and_in_order():
    loaded, threads = [], []

    def load(step, micro, size):
        loaded.append((step, micro, size))
        threads.append(threading.current_thread().name)
        return torch.full((size, 2), 10 * step + micro)

    prefetcher = BatchPrefetcher(load, torch.device("cpu"), accumulation=2, max_steps=3)
    try:
        for step in range(3):
            for micro in range(2):
                batch = prefetcher.take(step, micro, 4)
                assert batch.shape == (4, 2) and bool((batch == 10 * step + micro).all())
        assert loaded == [(s, m, 4) for s in range(3) for m in range(2)]  # nothing past the last update
        assert threads[0] == threading.current_thread().name  # the first is loaded when it is taken
        assert all(name.startswith("ncm-prefetch") for name in threads[1:])
        # an unexpected micro-batch (resume, a check) is loaded on the spot, before the next one is started
        assert bool((prefetcher.take(0, 1, 4) == 1).all())
    finally:
        prefetcher.close()  # waits for the background thread
    assert loaded[6] == (0, 1, 4) and threads[6] == threading.current_thread().name
    assert prefetcher.pending is None


def test_an_error_in_the_background_load_reaches_the_training_loop():
    def load(step, micro, size):
        if step == 1:
            raise OSError("disk gone")
        return torch.zeros(size, 2)

    prefetcher = BatchPrefetcher(load, torch.device("cpu"), accumulation=1, max_steps=5)
    try:
        prefetcher.take(0, 0, 2)
        with pytest.raises(OSError, match="disk gone"):
            prefetcher.take(1, 0, 2)
    finally:
        prefetcher.close()


def test_a_failing_run_stops_its_prefetcher(dataset, tmp_path, monkeypatch):
    trainer = TokenizerTrainer(tokenizer_config(dataset, tmp_path, max_steps=4))
    closed = []
    original = BatchPrefetcher.close
    monkeypatch.setattr(BatchPrefetcher, "close", lambda self: closed.append(1) or original(self))
    monkeypatch.setattr(trainer, "micro_batch_loss", lambda *args: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        trainer.fit()
    assert closed == [1] and trainer._prefetcher is None
    # outside `fit` the batch is loaded when it is asked for
    assert torch.equal(trainer.train_batch(0, 0, 8), trainer.host_batch(0, 0, 8))


def test_the_generator_prefetches_only_when_asked(dataset, trained_tokenizer, tmp_path, monkeypatch):
    from ncm_train.generator_trainer import GeneratorTrainer

    started = []
    original = BatchPrefetcher.__init__
    monkeypatch.setattr(BatchPrefetcher, "__init__", lambda self, *a: started.append(1) or original(self, *a))
    GeneratorTrainer(generator_config(dataset, tmp_path / "off", trained_tokenizer["path"], max_steps=2,
                                      prefetch_batches=False)).fit()
    assert started == []
    GeneratorTrainer(generator_config(dataset, tmp_path / "on", trained_tokenizer["path"], max_steps=2)).fit()
    assert started == [1]  # on by default
    with pytest.raises(ValueError, match="Unknown config keys for the generator stage: train.cudnn_benchmark"):
        generator_config(dataset, tmp_path, trained_tokenizer["path"], cudnn_benchmark=True)


@pytest.mark.parametrize("key", ["prefetch_batches", "cudnn_benchmark"])
def test_the_settings_are_booleans(dataset, trained_tokenizer, tmp_path, key):
    with pytest.raises(ValueError, match=f"train.{key} must be true or false, got 'yes'"):
        tokenizer_config(dataset, tmp_path, **{key: "yes"})
    if key == "prefetch_batches":
        with pytest.raises(ValueError, match=f"train.{key} must be true or false, got 'yes'"):
            generator_config(dataset, tmp_path, trained_tokenizer["path"], **{key: "yes"})


def test_cudnn_benchmark_is_set_on_cuda_only(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)  # put back after the test
    TokenizerTrainer(tokenizer_config(dataset, tmp_path / "cpu", cudnn_benchmark=True, max_steps=1)).fit()  # cpu
    assert torch.backends.cudnn.benchmark is False
    use_cudnn_benchmark(True, torch.device("mps"))
    assert torch.backends.cudnn.benchmark is False
    use_cudnn_benchmark(False, torch.device("cuda"))
    assert torch.backends.cudnn.benchmark is False
    use_cudnn_benchmark(True, torch.device("cuda"))
    assert torch.backends.cudnn.benchmark is True


def test_cudnn_benchmark_is_on_for_the_training_loop_only(dataset, tmp_path, monkeypatch):
    """Applied when training starts, put back when it ends (also on an error); a model built only to evaluate
    never sets it. On CPU the trainer leaves it alone, so here it is set as on CUDA."""
    import ncm_train.runtime as runtime

    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    monkeypatch.setattr(runtime, "use_cudnn_benchmark",
                        lambda enabled, device: setattr(torch.backends.cudnn, "benchmark", bool(enabled)))
    config = tokenizer_config(dataset, tmp_path, max_steps=2, cudnn_benchmark=True)
    trainer = TokenizerTrainer(config)
    assert torch.backends.cudnn.benchmark is False  # built, not training yet
    seen = []
    micro_batch_loss = trainer.micro_batch_loss
    trainer.micro_batch_loss = lambda *a: seen.append(torch.backends.cudnn.benchmark) or micro_batch_loss(*a)
    trainer.fit()
    assert seen and all(seen) and torch.backends.cudnn.benchmark is False
    TokenizerTrainer(config, evaluate_only=True).evaluate_checkpoint()
    assert torch.backends.cudnn.benchmark is False
    failing = TokenizerTrainer(tokenizer_config(dataset, tmp_path / "failing", max_steps=2, cudnn_benchmark=True))
    failing.micro_batch_loss = lambda *a: (_ for _ in ()).throw(RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        failing.fit()
    assert torch.backends.cudnn.benchmark is False


def test_prefetching_is_not_compared_on_resume_but_cudnn_benchmark_is(dataset, tmp_path, capsys):
    """`train.prefetch_batches` changes nothing that is computed; `train.cudnn_benchmark` makes CUDA runs not
    bitwise repeatable, so a resume that switches it says so."""
    config = tokenizer_config(dataset, tmp_path, max_steps=2)
    TokenizerTrainer(config).fit()
    config.train.max_steps = 3
    config.train.prefetch_batches = False
    capsys.readouterr()
    TokenizerTrainer(config, resume=True)
    out = capsys.readouterr().out
    assert "train.max_steps: 2 -> 3" in out  # the only difference reported
    assert "prefetch_batches" not in out and "cudnn_benchmark" not in out
    config.train.cudnn_benchmark = True
    TokenizerTrainer(config, resume=True)
    assert "train.cudnn_benchmark: False -> True" in capsys.readouterr().out


def test_the_lean_quantizer_compiles_its_level_loop(dataset, tmp_path):
    """Compiled (inductor on CPU): no frame of the lean forward runs eagerly. Upstream's forward breaks the graph
    inside its level loop (numpy in the `quant_resi` lookup), so dynamo runs that loop eagerly; the lean
    forward's only breaks are nested dropout's two draws (outside the loop), and it is compiled once per
    nested-dropout decision."""
    from omegaconf import OmegaConf

    from ncm_train.benchmark import parse_variant, run_benchmark

    path = tmp_path / "tokenizer.yaml"
    OmegaConf.save(tokenizer_config(dataset, tmp_path / "run"), path)
    variants = [parse_variant("upstream: train.compile=true"),
                parse_variant("lean: train.compile=true train.lean_quantizer=true"),
                parse_variant("fast: train.compile=true train.lean_quantizer=true train.fast_code_search=true")]
    upstream, lean, fast = run_benchmark(str(path), variants, warmup=4, steps=2, profile_steps=0, run_dir=tmp_path)
    assert [r["error"] for r in (upstream, lean, fast)] == [None, None, None]
    assert upstream["eager_frames"] > 0
    for result in (lean, fast):
        assert result["eager_frames"] == 0 and result["recompile_limit_hits"] == 0
        assert result["recompiles"] <= 1 and result["graph_breaks"] < upstream["graph_breaks"]


def test_the_benchmark_puts_the_cudnn_setting_back_after_each_variant(dataset, tmp_path, monkeypatch):
    """`torch.backends.cudnn.benchmark` is process-wide: a variant with `train.cudnn_benchmark` must not leave it on
    for the variants after it (on CPU the trainer leaves it alone, so here it is set as on CUDA)."""
    from omegaconf import OmegaConf

    import ncm_train.runtime as runtime
    from ncm_train.benchmark import parse_variant, run_benchmark

    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    seen = []
    monkeypatch.setattr(runtime, "use_cudnn_benchmark",
                        lambda enabled, device: seen.append(torch.backends.cudnn.benchmark)
                        or setattr(torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark or enabled))
    path = tmp_path / "tokenizer.yaml"
    OmegaConf.save(tokenizer_config(dataset, tmp_path / "run"), path)
    variants = [parse_variant("on: train.cudnn_benchmark=true"), parse_variant("off: train.cudnn_benchmark=false")]
    results = run_benchmark(str(path), variants, warmup=1, steps=1, profile_steps=0, run_dir=tmp_path)
    assert [r["error"] for r in results] == [None, None]
    assert seen == [False, False] and torch.backends.cudnn.benchmark is False


needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS (Apple GPU)")


@needs_mps
@pytest.mark.parametrize("fast", [False, True], ids=["lean", "lean + fast code search"])
def test_the_lean_quantizer_trains_on_mps(dataset, tmp_path, fast):
    """MPS has no float64: the utilization is computed on the host there. 3 updates of 2 micro-batches, and one
    forward against upstream's (whose utilization is Python floats from `.item()`)."""
    import copy

    from ncm_train.lean_quant import use_lean_quantizer
    from ncm_train.upstream import build_vqvae

    config = tokenizer_config(dataset, tmp_path, max_steps=3, lean_quantizer=True, fast_code_search=fast)
    config.device = "mps"
    trainer = TokenizerTrainer(config)
    assert trainer.device.type == "mps"
    summary = trainer.fit()
    assert summary["finished"] and summary["last_logged_loss"] is not None

    torch.manual_seed(0)
    upstream = build_vqvae(copy.deepcopy(config.vqvae)).vq.to("mps").train()
    lean = copy.deepcopy(upstream)
    use_lean_quantizer(lean, fast_code_search=fast)
    z = torch.randn(4, 16, 32, device="mps")
    torch.manual_seed(1)
    expected = upstream(z)
    torch.manual_seed(1)
    got = lean(z)
    assert got[2].tolist() == expected[2] and float(got[3]) == expected[3]


@needs_mps
def test_the_code_search_check_runs_on_mps(trained_tokenizer, monkeypatch):
    """The tie arithmetic (float64) runs on the CPU; here some codes are made to differ so that it runs."""
    import numpy as np

    import ncm_train.code_search_check as check
    from ncm_train.data import open_windows
    from ncm_train.generator_trainer import load_frozen_tokenizer
    from ncm_train.lean_quant import FastSearch

    original = check.fast_search_decision

    def off_by_one(flat, codebook, options):
        codes, count, full = original(flat, codebook, options)
        codes = codes.clone()
        codes[:2] = (codes[:2] + 1) % codebook.shape[0]  # not a rounding tie (almost surely)
        return codes, count, full

    monkeypatch.setattr(check, "fast_search_decision", off_by_one)
    vqvae, _, _ = load_frozen_tokenizer(trained_tokenizer["path"], torch.device("mps"))
    windows = open_windows(trained_tokenizer["config"].data, "valid", int(vqvae.context_length))
    batches = [torch.from_numpy(windows.get(np.arange(16))).to("mps")]
    result = check.compare_code_search(vqvae, batches, FastSearch(), repeats=1)
    assert result["total"]["differ"] == 2 * len(vqvae.vq.levels) and result["total"]["ties"] < result["total"]["differ"]


def test_the_gradient_check_runs_with_the_training_loops_cudnn_setting(dataset, tmp_path, monkeypatch):
    """`--check-grads` runs its updates as `fit` runs them: with `train.cudnn_benchmark` applied (as on CUDA here),
    and put back afterwards."""
    import torch._dynamo as dynamo

    import ncm_train.runtime as runtime
    from ncm_train.benchmark import check_gradients

    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    monkeypatch.setattr(runtime, "use_cudnn_benchmark",
                        lambda enabled, device: setattr(torch.backends.cudnn, "benchmark", bool(enabled)))
    seen = []
    original = TokenizerTrainer.micro_batch_loss
    monkeypatch.setattr(TokenizerTrainer, "micro_batch_loss",
                        lambda self, *a: seen.append(torch.backends.cudnn.benchmark) or original(self, *a))
    config = tokenizer_config(dataset, tmp_path / "run", compile=True, cudnn_benchmark=True)
    try:
        result = check_gradients(config, tmp_path / "check")
    finally:
        dynamo.reset()
    assert result["ok"] and len(seen) == 10 and all(seen)  # 5 updates of 2 micro-batches
    assert torch.backends.cudnn.benchmark is False
