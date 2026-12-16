"""`train.compile_mode` and `train.compile_cache_limit`: what reaches torch.compile, and that a compiled run
trains like an eager one (CPU, inductor)."""

import json

import pytest
import torch
import torch._dynamo as dynamo
import torch._dynamo.config as dynamo_config

from conftest import tokenizer_config
from ncm_train.config import COMPILE_MODES
from ncm_train.tokenizer_trainer import TokenizerTrainer


@pytest.fixture
def default_limits():
    """Dynamo's own defaults for the test, put back afterwards (the limits are process-wide). Not with
    monkeypatch: on torch's config modules its undo deletes the setting."""
    with dynamo_config.patch(recompile_limit=8, accumulated_recompile_limit=256):
        yield


@pytest.fixture
def fake_compile(monkeypatch):
    """torch.compile replaced by the identity; every call's options are recorded."""
    calls = []
    monkeypatch.setattr(torch, "compile", lambda model, **options: calls.append(options) or model)
    return calls


def limits():
    return dynamo_config.recompile_limit, dynamo_config.accumulated_recompile_limit


@pytest.mark.parametrize("mode", COMPILE_MODES)
def test_the_mode_reaches_torch_compile(mode, dataset, tmp_path, default_limits, fake_compile):
    # one micro-batch per update: every mode is allowed without the accumulation override
    trainer = TokenizerTrainer(tokenizer_config(dataset, tmp_path, compile=True, compile_mode=mode, batch_size=16))
    assert fake_compile == [{"mode": mode}]
    assert trainer.forward_model is not None


def test_without_compile_the_mode_and_the_limit_are_ignored(dataset, tmp_path, default_limits, fake_compile):
    config = tokenizer_config(dataset, tmp_path, compile=False, compile_mode="reduce-overhead",
                              compile_cache_limit=500)
    trainer = TokenizerTrainer(config)
    assert fake_compile == [] and trainer.forward_model is trainer.model
    assert limits() == (8, 256)


@pytest.mark.parametrize("cache_limit, expected", [(64, (64, 256)), (300, (300, 300)), (4, (8, 256))])
def test_compiling_raises_the_recompile_limits_and_never_lowers_them(cache_limit, expected, dataset, tmp_path,
                                                                     default_limits, fake_compile):
    TokenizerTrainer(tokenizer_config(dataset, tmp_path, compile=True, compile_cache_limit=cache_limit))
    assert limits() == expected
    assert (dynamo_config.cache_size_limit, dynamo_config.accumulated_cache_size_limit) == expected  # old names


@pytest.mark.parametrize("mode, marks", [("reduce-overhead", 4), ("max-autotune", 4), ("default", 0),
                                         ("max-autotune-no-cudagraphs", 0)])
def test_cuda_graph_modes_start_a_step_before_every_micro_batch(mode, marks, dataset, tmp_path, monkeypatch,
                                                                default_limits, fake_compile):
    """2 updates x 2 micro-batches: in the CUDA-graph modes one step mark before each forward."""
    events = []
    monkeypatch.setattr(torch.compiler, "cudagraph_mark_step_begin", lambda: events.append("mark"))
    config = tokenizer_config(dataset, tmp_path, compile=True, compile_mode=mode, max_steps=2,
                              global_batch_size=16, batch_size=8, compile_allow_cudagraph_accumulation=True)
    trainer = TokenizerTrainer(config)
    forward = trainer.model.forward
    monkeypatch.setattr(trainer.model, "forward", lambda *a, **k: events.append("forward") or forward(*a, **k))
    trainer.fit()
    assert events.count("forward") == 4 and events.count("mark") == marks
    if marks:
        assert events == ["mark", "forward"] * 4


def train_losses(dataset, run_dir, **options):
    config = tokenizer_config(dataset, run_dir, max_steps=4, global_batch_size=16, batch_size=8, **options)
    config.checkpoint.every_steps = 0
    TokenizerTrainer(config).fit()
    lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    return [(r["loss"], r["cross_entropy"], r["vq_loss"]) for r in map(json.loads, lines) if r["event"] == "train"]


@pytest.mark.parametrize("lean, mode", [(False, "default"), (True, "default"), (False, "reduce-overhead")])
def test_a_compiled_tokenizer_trains_like_the_eager_one(lean, mode, dataset, tmp_path, default_limits):
    """Inductor on CPU with the raised limit: the same losses as eager, update for update. Inductor's own
    random numbers differ from eager's, so dropout draws through eager's generator here (`fallback_random`).
    On CPU `reduce-overhead` records no CUDA graph; it checks that the step marks do not get in the way."""
    import torch._inductor.config as inductor_config

    eager = train_losses(dataset, tmp_path / "eager", lean_quantizer=lean)
    dynamo.reset()
    try:
        with inductor_config.patch(fallback_random=True):
            compiled = train_losses(dataset, tmp_path / "compiled", lean_quantizer=lean, compile=True,
                                    compile_mode=mode, compile_allow_cudagraph_accumulation=True)
        assert limits() == (64, 256)
    finally:
        dynamo.reset()
    assert len(eager) == len(compiled) == 4
    for eager_values, compiled_values in zip(eager, compiled, strict=True):
        assert compiled_values == pytest.approx(eager_values, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("mode", ["reduce-overhead", "max-autotune"])
def test_cuda_graph_modes_with_accumulation_need_the_explicit_override(mode, dataset, tmp_path):
    """Until `ncm-train benchmark --check-grads` has passed on the GPU, accumulated gradients under CUDA-graph
    replays are not trusted: the config refuses the combination unless the override is set."""
    with pytest.raises(ValueError, match=f"train.compile_mode {mode} records CUDA graphs, and with 2 micro-batches"
                                         ".*ncm-train benchmark --check-grads.*compile_allow_cudagraph_accumulation"):
        tokenizer_config(dataset, tmp_path, compile=True, compile_mode=mode, global_batch_size=16, batch_size=8)
    allowed = [
        {"compile_allow_cudagraph_accumulation": True},  # the override
        {"batch_size": 16},  # one micro-batch per update
        {"compile": False},  # the mode is not used
    ]
    for options in allowed:
        config = tokenizer_config(dataset, tmp_path, **{"compile": True, "compile_mode": mode, "batch_size": 8,
                                                        **options})
        assert config.train.compile_mode == mode
    for other in ("default", "max-autotune-no-cudagraphs"):  # no CUDA graphs: always allowed
        assert tokenizer_config(dataset, tmp_path, compile=True, compile_mode=other).train.compile_mode == other
    with pytest.raises(ValueError, match="train.compile_allow_cudagraph_accumulation must be true or false, got 'yes'"):
        tokenizer_config(dataset, tmp_path, compile_allow_cudagraph_accumulation="yes")


def test_resume_does_not_warn_about_compile_settings(dataset, tmp_path, capsys, default_limits, fake_compile):
    """How the model is compiled is no part of what is trained: no "config differs" lines for it on resume."""
    TokenizerTrainer(tokenizer_config(dataset, tmp_path, max_steps=3)).fit()
    capsys.readouterr()
    config = tokenizer_config(dataset, tmp_path, max_steps=4, compile=True, compile_mode="reduce-overhead",
                              compile_cache_limit=128, compile_allow_cudagraph_accumulation=True)
    TokenizerTrainer(config, resume=True)
    out = capsys.readouterr().out
    assert "continuing from" in out and "train.compile" not in out
    assert "train.max_steps: 3 -> 4" in out  # other differences are still reported
