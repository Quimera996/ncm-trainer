"""`train.lean_quantizer`: the lean quantizer forward against upstream's, on CPU with tiny models.

Tolerances. The codes, `codebook_hit`, the EMA counts (`ema_cluster_size_*`), the nested-dropout counter
and the random numbers drawn must be identical. The EMA sums (`ema_w_*`) and with them the codebooks are
the same sums added in another order (an `index_add_` instead of a one-hot matmul), so they are compared
with FLOAT_TOLERANCE, as are the VQ loss, the quantizer output and the gradients. After training, the
weights are compared with TRAINING_TOLERANCE: rounding differences pass through the optimizer.
"""

import copy
import json

import numpy as np
import pytest
import torch

import ncm_train.lean_quant as lean_quant
from conftest import tokenizer_config
from ncm_train.lean_quant import lean_distances, nearest_codes, use_lean_quantizer
from ncm_train.tokenizer_trainer import TokenizerTrainer
from ncm_train.upstream import build_vqvae

FLOAT_TOLERANCE = {"rtol": 1e-5, "atol": 1e-6}
TRAINING_TOLERANCE = {"rtol": 1e-4, "atol": 1e-5}


def close(a, b, tolerance=FLOAT_TOLERANCE):
    return torch.allclose(torch.as_tensor(a), torch.as_tensor(b), **tolerance)


@pytest.fixture
def tiny_vqvae_config(dataset, tmp_path):
    return copy.deepcopy(tokenizer_config(dataset, tmp_path).vqvae)


def pair(vqvae_config, **quantizer_options):
    """An upstream quantizer and a lean copy of it, both in training mode."""
    for key, value in quantizer_options.items():
        vqvae_config.vector_quantizer_config[key] = value
    torch.manual_seed(0)
    upstream = build_vqvae(vqvae_config).vq.train()
    lean = copy.deepcopy(upstream)
    use_lean_quantizer(lean)
    return upstream, lean


def run(vq, z, seed):
    """One training forward and backward; returns everything the forward produced or changed, the codes
    of every level (seen by the codebook lookups) and the random generator's state afterwards."""
    codes = []
    hooks = [embedding.register_forward_hook(lambda _m, inputs, _o: codes.append(inputs[0].clone()))
             for embedding in vq.embeddings]
    torch.manual_seed(seed)
    z = z.clone().requires_grad_()
    z_hat, vq_loss, per_level, overall, perplexity = vq(z)
    (z_hat.square().mean() + vq_loss).backward()
    for hook in hooks:
        hook.remove()
    return {"z_hat": z_hat.detach(), "vq_loss": vq_loss.detach(), "per_level": per_level, "overall": overall,
            "perplexity": perplexity, "codes": codes, "grad": z.grad, "rng": torch.get_rng_state(),
            "buffers": {name: value.clone() for name, value in vq.named_buffers()},
            "parameter_grads": {name: p.grad.clone() for name, p in vq.named_parameters() if p.grad is not None}}


def as_python(utilization):
    """The lean forward returns the utilization as float64 tensors (no host synchronisation), upstream as floats."""
    return utilization.tolist() if torch.is_tensor(utilization) else utilization


def assert_same_forward(a, b):
    """`a` from upstream's forward, `b` from the lean one."""
    assert all(torch.equal(x, y) for x, y in zip(a["codes"], b["codes"], strict=True))
    assert torch.is_tensor(b["per_level"]) and torch.is_tensor(b["overall"])
    assert a["per_level"] == as_python(b["per_level"]) and a["overall"] == as_python(b["overall"])
    assert a["perplexity"] == b["perplexity"]
    assert torch.equal(a["rng"], b["rng"]), "the same random numbers were drawn"
    assert a["buffers"].keys() == b["buffers"].keys()
    for name, value in a["buffers"].items():
        if name.startswith(("codebook_hit_", "ema_cluster_size_", "_fd_step")):
            assert torch.equal(value, b["buffers"][name]), name
        else:
            assert close(value, b["buffers"][name]), name
    assert close(a["vq_loss"], b["vq_loss"]) and close(a["z_hat"], b["z_hat"]) and close(a["grad"], b["grad"])
    assert a["parameter_grads"].keys() == b["parameter_grads"].keys()
    assert all(close(g, b["parameter_grads"][name]) for name, g in a["parameter_grads"].items())


def compare(upstream, lean, forwards=4, batch=8):
    """Several forwards in a row on the same inputs and seeds; returns the upstream results."""
    generator = torch.Generator().manual_seed(1)
    results = []
    for index in range(forwards):
        z = torch.randn(batch, upstream.levels[-1], upstream.embed_dim, generator=generator)
        a, b = run(upstream, z, seed=100 + index), run(lean, z, seed=100 + index)
        assert_same_forward(a, b)
        for vq in (upstream, lean):
            vq.zero_grad(set_to_none=True)
        results.append(a)
    for i in range(len(upstream.levels)):  # codebooks after all forwards
        assert close(upstream.embeddings[i].weight, lean.embeddings[i].weight)
    return results


def test_the_distances_are_upstreams_bit_for_bit(tiny_vqvae_config, monkeypatch):
    upstream, _ = pair(tiny_vqvae_config)
    generator = torch.Generator().manual_seed(3)
    flat = torch.randn(1000, 32, generator=generator)
    codebook = torch.randn(64, 32, generator=generator)
    codebook[5] = codebook[9]  # a tie: the first of equal distances wins in both
    flat[:10] = codebook[5]
    for elements in (lean_quant.DISTANCE_CHUNK_ELEMENTS, 64 * 7):  # one block; blocks of 7 rows
        monkeypatch.setattr(lean_quant, "DISTANCE_CHUNK_ELEMENTS", elements)
        assert torch.equal(lean_distances(flat, codebook), upstream._distances(flat, codebook))
        assert torch.equal(nearest_codes(flat, codebook), torch.argmin(upstream._distances(flat, codebook), dim=1))
    assert bool((nearest_codes(flat[:10], codebook) == 5).all())
    # no autograd graph: the codes are an argmin, which has no gradient
    assert lean_distances(flat.requires_grad_(), codebook).grad_fn is None


def test_a_forward_matches_upstream(tiny_vqvae_config):
    """The test config: learned level-0 sampling (straight-through at level 0), quant_resi, nested dropout
    with probability 0.5 (drawn on some forwards and not on others)."""
    results = compare(*pair(tiny_vqvae_config), forwards=6)
    assert {r["z_hat"].shape for r in results} == {(8, 16, 32)}


@pytest.mark.parametrize("options", [
    pytest.param({"restart_threshold": 0.9}, id="dead-code restart"),
    pytest.param({"aux": {"fine_drop": {"prob": 1.0, "min_keep": 2}}}, id="nested dropout every forward"),
    pytest.param({"aux": {"fine_drop": {"prob": 0.5, "min_keep": 1, "prob_start": 0.0, "anneal_steps": 3}}},
                 id="nested dropout annealed"),
    pytest.param({"decay_per_level": [0.9, 0.95, 0.99, 0.5], "learned_l1_sampling": False,
                  "quant_resi": {"enabled": True, "ratio": [0.5, 0.0, 0.3, 0.5], "share_mode": 0}},
                 id="per-level decay, interpolated level 0"),
    pytest.param({"learned_all_sampling": True, "quant_resi": {"enabled": False}}, id="learned all sampling"),
])
def test_upstream_options_match_too(tiny_vqvae_config, options):
    options = dict(options)
    decay_per_level = options.pop("decay_per_level", None)
    upstream, lean = pair(tiny_vqvae_config, **options)
    if decay_per_level:  # set as upstream stores a list `decay` (an OmegaConf list does not get there)
        for vq in (upstream, lean):
            vq.base_decay_per_level = decay_per_level
    results = compare(upstream, lean, forwards=6)
    if "restart_threshold" in options:  # restarted codes get the threshold as their count
        restarted = sum(int((r["buffers"][f"ema_cluster_size_{i}"] == 0.9).sum())
                        for r in results for i in range(len(upstream.levels)))
        assert restarted > 0, "the restart path ran"
    if "anneal_steps" in str(options):
        assert int(lean._fd_step) == 6 and lean._current_fine_drop_prob() == pytest.approx(0.5)


def test_eval_mode_leaves_the_codebooks_alone_as_upstream_does(tiny_vqvae_config):
    upstream, lean = pair(tiny_vqvae_config)
    upstream.eval()
    lean.eval()
    z = torch.randn(4, 16, 32)
    before = {name: value.clone() for name, value in lean.named_buffers()}
    torch.manual_seed(5)
    a = upstream(z)
    torch.manual_seed(5)
    b = lean(z)
    assert torch.equal(a[0], b[0]) and close(a[1], b[1]) and a[2] == as_python(b[2]) and a[3] == as_python(b[3])
    assert all(torch.equal(value, before[name]) or name.startswith("codebook_hit_")
               for name, value in lean.named_buffers())
    assert int(lean._fd_step) == 0


def test_only_the_multiscale_quantizer_and_only_once(tiny_vqvae_config):
    with pytest.raises(TypeError, match="MultiscaleResidualVectorQuantizer"):
        use_lean_quantizer(torch.nn.Linear(2, 2))
    _, lean = pair(tiny_vqvae_config)
    with pytest.raises(RuntimeError, match="already overridden"):
        use_lean_quantizer(lean)


def records(run_dir):
    return [r for r in map(json.loads, (run_dir / "metrics.jsonl").read_text().splitlines()) if r["event"] == "train"]


@pytest.mark.parametrize("restart_threshold", [0.0, 0.5], ids=["plain", "dead-code restart"])
def test_training_with_and_without_the_option(dataset, tmp_path, restart_threshold):
    """10 updates of 2 accumulated micro-batches (the EMA decay and the nested-dropout anneal corrected
    for accumulation), nested dropout 0.5, with and without dead-code restarts."""
    trainers = {}
    for lean in (False, True):
        config = tokenizer_config(dataset, tmp_path / str(lean), max_steps=10, global_batch_size=16, batch_size=8,
                                  lean_quantizer=lean)
        config.vqvae.vector_quantizer_config.restart_threshold = restart_threshold
        config.vqvae.vector_quantizer_config.aux.fine_drop = {"prob": 0.5, "min_keep": 1, "prob_start": 0.0,
                                                               "anneal_steps": 10}
        trainer = TokenizerTrainer(config)
        inner = trainer.model.vq.forward.__wrapped__  # inside train.quantizer_fp32's guard
        assert (getattr(inner, "__func__", None) is lean_quant.lean_forward) == lean
        assert trainer.model.vq._get_ema_decay_level(0) == pytest.approx(0.95 ** 0.5)
        trainer.fit()
        trainers[lean] = trainer
    plain, lean = trainers[False], trainers[True]
    for a, b in zip(records(tmp_path / "False"), records(tmp_path / "True"), strict=True):
        for key in ("loss", "cross_entropy", "vq_loss", "grad_norm"):
            assert a[key] == pytest.approx(b[key], rel=1e-4), (a["step"], key)
    lean_state = lean.model.state_dict()
    for name, value in plain.model.state_dict().items():
        if value.is_floating_point():
            assert torch.allclose(value, lean_state[name], **TRAINING_TOLERANCE), name
        else:
            assert torch.equal(value, lean_state[name]), name
    assert int(lean.model.vq._fd_step) == int(plain.model.vq._fd_step) == 20
    tokens = torch.from_numpy(plain.train_windows.get(np.arange(64)))
    plain.model.eval()
    lean.model.eval()
    with torch.no_grad():
        assert torch.equal(plain.model.encode(tokens), lean.model.encode(tokens))


def test_the_option_is_checked_and_belongs_to_the_tokenizer(dataset, tmp_path):
    from conftest import generator_config

    assert tokenizer_config(dataset, tmp_path).train.lean_quantizer is False
    with pytest.raises(ValueError, match="train.lean_quantizer must be true or false, got 'yes'"):
        tokenizer_config(dataset, tmp_path, lean_quantizer="yes")
    with pytest.raises(ValueError, match="train.lean_quantizer needs train.quantizer_fp32: true"):
        tokenizer_config(dataset, tmp_path, lean_quantizer=True, quantizer_fp32=False)
    assert tokenizer_config(dataset, tmp_path, lean_quantizer=False, quantizer_fp32=False).train.quantizer_fp32 is False
    with pytest.raises(ValueError, match="Unknown config keys for the generator stage: train.lean_quantizer"):
        generator_config(dataset, tmp_path, tmp_path / "tokenizer.pt", lean_quantizer=True)


def test_the_option_wraps_inside_the_fp32_guard(dataset, tmp_path):
    """`train.quantizer_fp32` wraps the forward it finds: with the option, that is the lean one."""
    trainer = TokenizerTrainer(tokenizer_config(dataset, tmp_path, lean_quantizer=True, quantizer_fp32=True))
    assert trainer.model.vq.forward.__wrapped__.__func__ is lean_quant.lean_forward


def peak_bytes(function) -> int:
    """Largest total size of live CPU tensors while `function` runs (torch profiler's memory timeline)."""
    from torch.profiler import ProfilerActivity, profile
    from torch.profiler._memory_profiler import Action

    with profile(activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=True, with_stack=True) as prof:
        function()
    live = peak = 0
    for _, action, _, size in prof._memory_profile().timeline:
        if action == Action.CREATE:
            live += size
            peak = max(peak, live)
        elif action == Action.DESTROY:
            live -= size
    return peak


def test_the_lean_forward_allocates_less(tiny_vqvae_config):
    """Bigger codebooks than the other tests, so the [windows x level length, codebook size] matrices count."""
    tiny_vqvae_config.vqvae_vocab_size = [1024] * 4
    upstream, lean = pair(tiny_vqvae_config)
    z = torch.randn(64, 16, 32)

    def forward(vq):
        def go():
            torch.manual_seed(1)
            vq(z.clone().requires_grad_())[1].backward()
        return go

    try:
        upstream_peak, lean_peak = peak_bytes(forward(upstream)), peak_bytes(forward(lean))
    except (ImportError, AttributeError, TypeError, ValueError, KeyError) as error:  # a private API that may move
        pytest.skip(f"torch profiler memory timeline unavailable: {error}")
    matrix = 64 * 16 * 1024 * 4  # one float32 [windows x 16, 1024] matrix at the last level
    assert upstream_peak - lean_peak > 2 * matrix
    assert lean_peak < 0.6 * upstream_peak


def test_the_benchmark_runs_both_quantizers(dataset, tmp_path):
    from omegaconf import OmegaConf

    from ncm_train.benchmark import parse_variant, run_benchmark

    path = tmp_path / "tokenizer.yaml"
    OmegaConf.save(tokenizer_config(dataset, tmp_path / "run"), path)
    variants = [parse_variant("upstream: train.lean_quantizer=false"), parse_variant("lean: train.lean_quantizer=true")]
    results = run_benchmark(str(path), variants, warmup=1, steps=2, profile_steps=2, run_dir=tmp_path)
    assert [r["error"] for r in results] == [None, None]
    assert all("  quantizer" in r["parts_ms"] for r in results)
