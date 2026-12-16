"""Generator speed options: batch prefetch with the corruption drawn ahead (bit for bit the same training),
FlexAttention (`train.flex_attention`: the same attention as the default path) and the cross-entropy in chunks of
windows (`train.loss_chunk_windows`: the same loss and gradients to FP32 rounding)."""

import copy
import json

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from conftest import CODEBOOK, LEVELS, generator_config
from ncm_train.cli import main
from ncm_train.codes_cache import encode_for_config
from ncm_train.config import load_config
from ncm_train.corruption import apply_replacements, corrupt_codes, corruption_replacements
from ncm_train.data import BatchPrefetcher
from ncm_train.generator_forward import (
    GeneratorForward,
    LevelLayout,
    block_forward,
    chunked_generator_loss,
    flex_block_mask,
    head_logits,
    hidden_states,
    level_attention,
    level_layout,
)
from ncm_train.generator_trainer import GeneratorTrainer
from ncm_train.losses import generator_loss, position_weights
from ncm_train.runtime import pick_precision
from ncm_train.upstream import REPO_ROOT, build_generator, build_vqvae

TIMING = ("steps_per_s", "windows_per_s", "codes_per_s", "elapsed_s", "seconds")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def records(run_dir, event="train"):
    lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    return [{k: v for k, v in r.items() if k not in TIMING} for r in map(json.loads, lines) if r["event"] == event]


def weights(model):
    return {name: value.clone() for name, value in model.state_dict().items()}


def config_for(dataset, tokenizer, run_dir, **train):
    config = generator_config(dataset, run_dir, tokenizer, **{"max_steps": 6, "global_batch_size": 24,
                                                               "batch_size": 8, **train})
    config.eval.every_steps = 3
    return config


# --- corruption drawn ahead -------------------------------------------------------------------------------------


def corrupt_codes_b93bd9b(codes, level_lengths, codebook_sizes, rates, generator, rows=None):
    """`corrupt_codes` as it was before the draws could be made ahead (commit b93bd9b), the reference."""
    batch = codes.shape[0]
    first, total = (0, batch) if rows is None else (int(rows[0]), int(rows[1]))
    mine = slice(first, first + batch)
    corrupted = codes.clone()
    offset = 0
    for length, size, rate in zip(level_lengths[:-1], codebook_sizes[:-1], rates, strict=True):
        if rate > 0.0:
            replace = torch.rand(total, length, generator=generator)[mine] < rate
            random_codes = torch.randint(0, int(size), (total, length), generator=generator)[mine]
            block = corrupted[:, offset : offset + length]
            corrupted[:, offset : offset + length] = torch.where(replace, random_codes, block)
        offset += length
    return corrupted


@pytest.mark.parametrize("rates", [[0.8, 0.5, 0.2], [0.0, 0.7, 0.0], [1.0, 1.0, 1.0]])
@pytest.mark.parametrize("rows", [None, (0, 12), (4, 12), (8, 12)])
def test_corruption_drawn_ahead_is_the_corruption_drawn_on_time(rates, rows):
    batch = 4 if rows is not None else 12
    codes = torch.randint(0, CODEBOOK, (batch, sum(LEVELS)), generator=torch.Generator().manual_seed(9))
    expected = corrupt_codes_b93bd9b(codes, LEVELS, [CODEBOOK] * 4, rates, torch.Generator().manual_seed(5), rows)
    assert torch.equal(corrupt_codes(codes, LEVELS, [CODEBOOK] * 4, rates, torch.Generator().manual_seed(5), rows),
                       expected)
    ahead = corruption_replacements(LEVELS, [CODEBOOK] * 4, rates, torch.Generator().manual_seed(5), batch, rows)
    assert ahead.dtype == torch.int64 and ahead.shape == (batch, sum(LEVELS[:-1]))
    assert torch.equal(apply_replacements(codes, ahead, LEVELS), expected)
    assert torch.equal(corrupt_codes(codes, LEVELS, [CODEBOOK] * 4, rates, None, rows, ahead), expected)


def test_corruption_without_a_generator_of_its_own_is_refused():
    with pytest.raises(ValueError, match="its own generator"):
        corruption_replacements(LEVELS, [CODEBOOK] * 4, [0.5, 0.5, 0.5], None, 4)
    codes = torch.zeros(4, sum(LEVELS), dtype=torch.int64)
    with pytest.raises(ValueError, match=r"do not fit 4 windows of levels \[1, 4, 8, 16\]: expected \(4, 13\)"):
        apply_replacements(codes, torch.zeros(3, 13, dtype=torch.int64), LEVELS)
    with pytest.raises(ValueError, match="do not fit"):  # one level too few: a width that is not the conditioning's
        apply_replacements(codes, torch.zeros(4, 5, dtype=torch.int64), LEVELS)
    with pytest.raises(ValueError, match="do not hold levels"):
        apply_replacements(codes[:, :20], torch.zeros(4, 13, dtype=torch.int64), LEVELS)
    with pytest.raises(ValueError, match="do not fit"):  # replacements drawn for other levels
        corrupt_codes(codes, LEVELS, [CODEBOOK] * 4, [0.5] * 3, None, None,
                      corruption_replacements([1, 4, 8, 8, 8], [CODEBOOK] * 5, [0.5] * 4,
                                              torch.Generator().manual_seed(0), 4))


# --- batch prefetch -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("cached", [False, True], ids=["encoded on the fly", "codes cache"])
def test_generator_prefetching_trains_bit_for_bit_the_same(dataset, trained_tokenizer, tmp_path, cached):
    """6 updates of 3 micro-batches with corruption and dropout: the same windows (or cached codes), the same
    corruption draws, so the same losses, evaluations and weights with and without prefetching; also resumed."""
    codes_dir = None
    if cached:
        codes_dir = tmp_path / "codes"
        encode_for_config(config_for(dataset, trained_tokenizer["path"], tmp_path / "unused"), ("train", "valid"),
                          out=codes_dir, device="cpu")
    runs = {}
    for prefetch in (False, True):
        config = config_for(dataset, trained_tokenizer["path"], tmp_path / str(prefetch), prefetch_batches=prefetch)
        config.data.codes_dir = None if codes_dir is None else str(codes_dir)
        trainer = GeneratorTrainer(config)
        seen, host_batch = [], trainer.host_batch
        trainer.host_batch = lambda step, micro, size, h=host_batch, s=seen: s.append((step, micro)) or h(step, micro,
                                                                                                         size)
        trainer.fit()
        runs[prefetch] = (records(tmp_path / str(prefetch)), records(tmp_path / str(prefetch), "eval"),
                          weights(trainer.model), seen)
    assert runs[False][0] == runs[True][0] and runs[False][1] == runs[True][1]
    assert all(torch.equal(value, runs[True][2][name]) for name, value in runs[False][2].items())
    order = [(step, micro) for step in range(6) for micro in range(3)]
    assert runs[False][3] == order and runs[True][3] == order
    config = config_for(dataset, trained_tokenizer["path"], tmp_path / "resumed", max_steps=3)
    config.data.codes_dir = None if codes_dir is None else str(codes_dir)
    GeneratorTrainer(config).fit()
    config.train.max_steps = 6
    resumed = GeneratorTrainer(config, resume=True)
    resumed.fit()
    assert records(tmp_path / "resumed") == runs[False][0]
    assert all(torch.equal(value, resumed.model.state_dict()[name]) for name, value in runs[False][2].items())


def test_the_generator_batch_is_its_windows_and_its_corruption_and_pinned_on_cuda(dataset, trained_tokenizer,
                                                                                  tmp_path, monkeypatch):
    trainer = GeneratorTrainer(config_for(dataset, trained_tokenizer["path"], tmp_path))
    windows, replacements = trainer.host_batch(2, 1, 8)
    assert torch.equal(windows, torch.from_numpy(trainer.train_windows.sample(7, 2, 1, 8)))
    assert replacements.shape == (8, sum(LEVELS[:-1])) and bool((replacements >= -1).all())
    assert bool((replacements >= 0).any()) and bool((replacements == -1).any())
    on_device = trainer.train_batch(2, 1, 8)
    assert torch.equal(on_device[0], windows) and torch.equal(on_device[1], replacements)
    # without corruption there is nothing to draw
    plain = GeneratorTrainer(config_for(dataset, trained_tokenizer["path"], tmp_path / "plain",
                                        corruption={"start": 0.0, "end": 0.0}))
    assert plain.host_batch(0, 0, 8)[1] is None
    # on CUDA every tensor of the batch is pinned and copied without blocking
    pinned, moved = [], []
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: pinned.append(self.shape) or self)
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: moved.append(k.get("non_blocking")) or self)
    prefetcher = BatchPrefetcher(trainer.host_batch, torch.device("cpu"), accumulation=3, max_steps=1)
    prefetcher.pinned, prefetcher.device = True, torch.device("cuda")
    try:
        prefetcher.take(0, 0, 8)
    finally:
        prefetcher.close()
    assert pinned[:2] == [(8, 16), (8, sum(LEVELS[:-1]))] and moved[:2] == [True, True]


# --- the forward up to the heads, and the heads --------------------------------------------------------------------


def tiny_generator(trained_tokenizer, **model):
    from ncm_train.generator_trainer import load_frozen_tokenizer

    vqvae, _, _ = load_frozen_tokenizer(trained_tokenizer["path"], torch.device("cpu"))
    base = {"n_layer": 2, "n_head": 2, "bias": True, "dropout": 0.1, "n_embd": 32, "context_length": 17,
            "prefix_len": 1, "raw_token_prefix": True, "prefix_pad_token_id": 1,
            "vocab_size": [CODEBOOK] * (len(LEVELS) - 1), "predict_level0": False, "attn_pattern": "block_diagonal",
            "use_positional_encoding": True, "use_level_encoding": True, "use_rope": True, "rope_base": 100000,
            "use_qk_norm": True, "ctx_encoder": {"enabled": False}, "use_flex_attention": False,
            "query_level0": False, "tie_heads_to_codebook": True, "tie_heads_learn_scale": True}
    torch.manual_seed(0)
    return vqvae, build_generator(vqvae, OmegaConf.create({**base, **model}))


@pytest.mark.parametrize("model", [{}, {"use_rope": False}, {"tie_heads_to_codebook": False},
                                   {"attn_pattern": "block_causal", "use_level_encoding": False}],
                         ids=["tied heads, rope", "learned positions", "untied heads", "block causal"])
@pytest.mark.parametrize("training", [True, False], ids=["train mode", "eval mode"])
def test_hidden_states_then_heads_are_the_models_forward_bit_for_bit(trained_tokenizer, model, training):
    _, generator = tiny_generator(trained_tokenizer, **model)
    generator.train(training)
    x = torch.randn(5, 1 + sum(LEVELS[1:]), generator.transformer.wte.in_features)
    torch.manual_seed(3)
    expected = generator(x)
    torch.manual_seed(3)
    got = head_logits(generator, hidden_states(generator, x))
    assert torch.equal(got, expected)
    torch.manual_seed(3)
    assert torch.equal(GeneratorForward(generator, torch.device("cpu"))(x), expected)
    torch.manual_seed(3)
    hidden = GeneratorForward(generator, torch.device("cpu"), return_hidden=True)(x)
    assert hidden.shape == (5, sum(LEVELS[1:]), 32)
    for attention in ("default", "level"):
        wrapper = GeneratorForward(generator, torch.device("cpu"), attention)
        assert [(n, t) for n, t in wrapper.named_buffers()] == [(f"model.{n}", t) for n, t in
                                                                generator.named_buffers()]  # nothing of its own
        assert list(wrapper.named_parameters()) == [(f"model.{n}", p) for n, p in generator.named_parameters()]


# --- chunked cross-entropy ----------------------------------------------------------------------------------------


def losses_and_gradients(generator, x, targets, weights, chunk):
    generator.zero_grad(set_to_none=True)
    torch.manual_seed(4)  # the same dropout masks in both
    if chunk:
        loss, per_position = chunked_generator_loss(generator, hidden_states(generator, x), targets, weights, chunk,
                                                    pick_precision("fp32", torch.device("cpu")).autocast)
    else:
        loss, per_position = generator_loss(generator(x), targets, weights)
    loss.backward()
    grads = {name: p.grad.clone() for name, p in generator.named_parameters() if p.grad is not None}
    return loss.detach(), per_position, grads


@pytest.mark.parametrize("model", [{}, {"tie_heads_to_codebook": False}, {"tie_heads_learn_scale": False}],
                         ids=["tied heads, learned scale", "untied heads", "tied heads, fixed scale"])
def test_the_chunked_loss_is_the_loss_and_its_gradients_to_fp32_rounding(trained_tokenizer, model):
    _, generator = tiny_generator(trained_tokenizer, **model)
    generator.train()
    batch = 7
    x = torch.randn(batch, 1 + sum(LEVELS[1:]), generator.transformer.wte.in_features)
    targets = torch.randint(0, CODEBOOK, (batch, sum(LEVELS[1:])))
    weights_ = position_weights(LEVELS[1:], 0.5)
    loss, per_position, grads = losses_and_gradients(generator, x, targets, weights_, 0)
    assert ("lm_heads.0.log_inv_T" in grads) == (model == {})  # the learned scale of the tied heads
    for chunk in (1, 2, 3, 7, 50):
        chunked_loss, chunked_per_position, chunked_grads = losses_and_gradients(generator, x, targets, weights_,
                                                                                  chunk)
        assert torch.allclose(chunked_loss, loss, rtol=1e-6, atol=0), chunk
        assert torch.allclose(chunked_per_position, per_position, rtol=1e-6, atol=1e-7), chunk
        assert chunked_grads.keys() == grads.keys()
        total = torch.sqrt(sum(g.double().square().sum() for g in grads.values()))
        for name, grad in grads.items():
            error = float((chunked_grads[name].double() - grad.double()).norm())
            assert error <= 1e-5 * max(float(grad.double().norm()), 1e-3 * float(total)), (chunk, name, error)


def test_a_chunked_run_trains_like_the_plain_one_with_padded_windows(dataset, trained_tokenizer, tmp_path):
    """Trainer level, with padded windows (short stories padded) and the tied heads with learned scale: the same
    losses to FP32 rounding, the first update's exactly up to summation order."""
    results = {}
    for chunk in (0, 3):
        config = config_for(dataset, trained_tokenizer["path"], tmp_path / str(chunk), loss_chunk_windows=chunk)
        config.data.window.short_stories = "pad"
        trainer = GeneratorTrainer(config)
        assert isinstance(trainer.forward_model, GeneratorForward) == bool(chunk)
        trainer.fit()
        results[chunk] = (records(tmp_path / str(chunk)), records(tmp_path / str(chunk), "eval"), trainer)
    windows = results[0][2].train_windows.get(np.arange(len(results[0][2].train_windows)))
    assert bool((windows == 1).any()), "padded windows are in the data"
    for plain, chunked in zip(results[0][0], results[3][0], strict=True):
        for key in ("loss", "cross_entropy", "grad_norm"):
            assert chunked[key] == pytest.approx(plain[key], rel=1e-4), key
    for plain, chunked in zip(results[0][1], results[3][1], strict=True):
        assert chunked["valid_cross_entropy"] == pytest.approx(plain["valid_cross_entropy"], rel=1e-4)
    # the model's own forward (evaluation, export, the gradient check's eager reference) gives logits as before
    trainer = results[3][2]
    assert trainer.loss_from_hidden
    with trainer.eager_reference():
        assert trainer.forward_model is trainer.model and not trainer.loss_from_hidden
        loss, _ = trainer.micro_batch_loss(trainer.train_batch(0, 0, 8), 0, 0)
    assert torch.isfinite(loss) and trainer.loss_from_hidden and trainer.forward_model is not trainer.model
    # a wrapper around the forward (the benchmark's timers) does not change what the loss is computed from
    forward = trainer.forward_model
    trainer.forward_model = lambda x: forward(x)
    loss, _ = trainer.micro_batch_loss(trainer.train_batch(0, 0, 8), 0, 0)
    assert torch.isfinite(loss)


def test_the_gradient_check_compares_the_compiled_chunked_loss_with_the_eager_plain_one(dataset, trained_tokenizer,
                                                                                        tmp_path):
    import torch._dynamo as dynamo

    from ncm_train.benchmark import parse_variant, run_benchmark

    path = tmp_path / "generator.yaml"
    OmegaConf.save(generator_config(dataset, tmp_path / "run", trained_tokenizer["path"]), path)
    try:
        [result] = run_benchmark(str(path), [parse_variant("chunked: train.compile=true train.loss_chunk_windows=3")],
                                 warmup=1, steps=1, profile_steps=0, run_dir=tmp_path, check_grads=True)
    finally:
        dynamo.reset()
    assert result["error"] is None and result["grad_check"]["ok"], result["grad_check"]


# --- FlexAttention ----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tinystories_generator():
    """A generator with the TinyStories level structure (levels 1, 8, ..., 128: 640 predicted positions and a
    one-token prefix, 641 in all, not a multiple of the 128-position blocks), small width, random weights,
    dropout off."""
    tokenizer = OmegaConf.load(REPO_ROOT / "configs" / "tinystories" / "tokenizer.yaml")
    model = OmegaConf.load(REPO_ROOT / "configs" / "tinystories" / "generator_ablation.yaml").model
    model.n_layer, model.n_embd, model.n_head, model.dropout = 2, 64, 4, 0.0
    torch.manual_seed(0)
    vqvae = build_vqvae(tokenizer.vqvae).eval()
    generator = build_generator(vqvae, model).eval()
    assert list(vqvae.vq.levels) == [1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128]
    return generator


def test_the_flex_block_mask_is_the_dense_mask_exactly(tinystories_generator):
    """Upstream's block mask against the dense mask of the default path, element by element and block by block:
    every allowed pair lies in a block the kernel visits, every block it treats as full is all allowed, and the
    mask function it applies inside partial blocks is the dense mask (prefix, level structure, and the positions
    past the 641st that pad the last block)."""
    from torch.nn.attention.flex_attention import create_mask

    model = tinystories_generator
    dense = model.attn_mask_for_masking[0, 0] == 0  # allowed
    size = dense.shape[0]
    assert size == 641
    mask = flex_block_mask(model, torch.device("cpu"))
    assert torch.equal(create_mask(mask.mask_mod, None, None, size, size, device="cpu")[0, 0], dense)
    block = mask.BLOCK_SIZE[0]
    blocks = -(-size // block)
    visited = torch.zeros(blocks, blocks, dtype=torch.bool)
    full = torch.zeros(blocks, blocks, dtype=torch.bool)
    for row in range(blocks):
        for column in mask.kv_indices[0, 0, row, : mask.kv_num_blocks[0, 0, row]].tolist():
            visited[row, column] = True
        if mask.full_kv_num_blocks is not None:
            for column in mask.full_kv_indices[0, 0, row, : mask.full_kv_num_blocks[0, 0, row]].tolist():
                full[row, column] = True
    assert not bool((visited & full).any())
    for row in range(blocks):
        for column in range(blocks):
            tile = dense[row * block : (row + 1) * block, column * block : (column + 1) * block]
            assert bool(tile.any()) == bool(visited[row, column] or full[row, column]), (row, column)
            if full[row, column]:
                assert bool(tile.all()) and tile.shape == (block, block), (row, column)
    # positions past the end (the padding of the last block) are never attended to: the kernel bounds the keys at
    # 641; the mask function itself would allow them for the last level, so it relies on that bound
    padded = create_mask(mask.mask_mod, None, None, blocks * block, blocks * block, device="cpu")[0, 0]
    assert torch.equal(padded[:size, :size], dense)


def test_flex_attention_is_the_default_attention_forward_on_cpu(tinystories_generator):
    """Forward only: FlexAttention has no backward on CPU or MPS (the gradients are compared on CUDA below)."""
    from torch.nn.attention.flex_attention import flex_attention

    model = tinystories_generator
    mask = flex_block_mask(model, torch.device("cpu"))
    generator = torch.Generator().manual_seed(1)
    q, k, v = (torch.randn(2, 4, 641, 16, generator=generator) for _ in range(3))
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=model.attn_mask_for_masking)
    assert torch.allclose(flex_attention(q, k, v, block_mask=mask), expected, rtol=1e-5, atol=1e-5)
    x = torch.randn(2, 641, model.transformer.wte.in_features, generator=generator)
    with torch.no_grad():
        flex = hidden_states(model, x, mask)
        plain = hidden_states(model, x)
    assert torch.allclose(flex, plain, rtol=1e-4, atol=1e-5)


def test_flex_attention_is_a_cuda_training_setting_with_dropout_off(dataset, trained_tokenizer, tmp_path):
    """Config checks that hold on any machine (dropout 0, not with level attention, not the model key); the device is
    checked when training starts, so a config with it loads anywhere (a launch from the Mac, an evaluation)."""
    from ncm_train.config import finalize_config

    with pytest.raises(ValueError, match="train.level_attention and train.flex_attention"):
        generator_config(dataset, tmp_path, trained_tokenizer["path"], flex_attention=True, level_attention=True)
    with pytest.raises(ValueError, match="train.flex_attention needs model.dropout 0"):
        generator_config(dataset, tmp_path, trained_tokenizer["path"], flex_attention=True)
    with pytest.raises(ValueError, match="model.use_flex_attention must be false"):
        config = OmegaConf.to_container(generator_config(dataset, tmp_path, trained_tokenizer["path"]))
        config["model"]["use_flex_attention"] = True
        finalize_config(config)
    for key, value, message in (("flex_attention", "yes", "must be true or false"),
                                ("loss_chunk_windows", -1, "must be at least 0"),
                                ("loss_chunk_windows", 2.5, "must be a whole number")):
        with pytest.raises(ValueError, match=f"train.{key} {message}"):
            generator_config(dataset, tmp_path, trained_tokenizer["path"], **{key: value})
    # a run without it, then its config with it: loads with device auto on a machine without CUDA
    plain = config_for(dataset, trained_tokenizer["path"], tmp_path / "run", max_steps=1)
    plain.model.dropout, plain.eval.every_steps = 0.0, 0
    GeneratorTrainer(plain).fit()
    config = OmegaConf.to_container(plain)
    config["device"], config["train"]["flex_attention"] = "auto", True
    loaded = finalize_config(config)
    assert loaded.train.flex_attention and loaded.device == "auto"
    for device in ("auto", "cpu"):
        loaded.device = device
        with pytest.raises(ValueError, match=r"train.flex_attention needs CUDA \(training on (cpu|mps)\)"):
            GeneratorTrainer(loaded, resume=True)
    # evaluation runs the model's own (default) attention: allowed anywhere
    loaded.device = "cpu"
    evaluator = GeneratorTrainer(loaded, evaluate_only=True)
    assert evaluator.forward_model is evaluator.model and evaluator.model.use_flex_attention is False
    assert evaluator.evaluate_checkpoint()["step"] == 1
    # the training module itself, on a CPU model: the block mask is a plain attribute, the model is untouched
    forward = GeneratorForward(evaluator.model, torch.device("cpu"), attention="flex")
    assert forward.block_mask is not None and not forward.return_hidden
    assert [n for n, _ in forward.named_buffers()] == [f"model.{n}" for n, _ in evaluator.model.named_buffers()]


def test_machine_files_may_not_set_the_generator_options_and_a_resume_names_them(dataset, trained_tokenizer, tmp_path,
                                                                                 capsys):
    machine = tmp_path / "machine.yaml"
    for key in ("flex_attention: true", "loss_chunk_windows: 4", "prefetch_batches: false"):
        machine.write_text(f"generator:\n  train:\n    {key}\n")
        path = tmp_path / "generator.yaml"
        OmegaConf.save(generator_config(dataset, tmp_path / "run", trained_tokenizer["path"]), path)
        with pytest.raises(ValueError, match="cannot be set by machine settings"):
            load_config(path, machine=str(machine))
    config = config_for(dataset, trained_tokenizer["path"], tmp_path / "resume", max_steps=2)
    GeneratorTrainer(config).fit()
    config.train.max_steps = 3
    config.train.loss_chunk_windows = 4
    config.train.prefetch_batches = False
    capsys.readouterr()
    GeneratorTrainer(config, resume=True)
    out = capsys.readouterr().out
    assert "train.loss_chunk_windows: 0 -> 4" in out and "prefetch_batches" not in out


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_flex_attention_outputs_and_input_gradients_on_cuda(tinystories_generator, dtype):
    """Compiled FlexAttention (as training runs it) against the default path's SDPA with the dense mask, on the
    real level structure: outputs and the gradients of q, k and v."""
    from torch.nn.attention.flex_attention import flex_attention

    device = torch.device("cuda")
    model = copy.deepcopy(tinystories_generator).to(device)
    mask = flex_block_mask(model, device)
    generator = torch.Generator(device=device).manual_seed(1)
    q, k, v = (torch.randn(4, 4, 641, 64, generator=generator, device=device, dtype=dtype) for _ in range(3))
    grad = torch.randn(4, 4, 641, 64, generator=generator, device=device, dtype=dtype)
    dense = model.attn_mask_for_masking.to(dtype)
    results = []
    for attend in (lambda a, b, c: torch.nn.functional.scaled_dot_product_attention(a, b, c, attn_mask=dense),
                   torch.compile(lambda a, b, c: flex_attention(a, b, c, block_mask=mask))):
        inputs = [t.clone().requires_grad_() for t in (q, k, v)]
        out = attend(*inputs)
        out.backward(grad)
        results.append([out.detach().float(), *(t.grad.float() for t in inputs)])
    tolerance = 1e-4 if dtype == torch.float32 else 2e-2
    for name, a, b in zip(("out", "dq", "dk", "dv"), *results, strict=True):
        error = float((a - b).norm() / b.norm())
        assert error <= tolerance, (name, error)


@needs_cuda
def test_compiled_flex_and_chunked_training_forward_matches_the_eager_model_on_cuda(tinystories_generator):
    """Loss and every parameter's gradient: the compiled `GeneratorForward` (FlexAttention, chunked loss) under
    BF16 autocast against the model's own eager forward and the plain loss (what `--check-grads` compares)."""
    device = torch.device("cuda")
    precision = pick_precision("bf16", device)
    model = copy.deepcopy(tinystories_generator).to(device).train()
    batch = 8
    generator = torch.Generator(device=device).manual_seed(2)
    x = torch.randn(batch, 641, model.transformer.wte.in_features, generator=generator, device=device)
    targets = torch.randint(0, 4096, (batch, 640), generator=generator, device=device)
    weights_ = position_weights(list(model.levels[1:]), 0.0).to(device)
    results = []
    for fast in (False, True):
        model.zero_grad(set_to_none=True)
        if fast:
            forward = torch.compile(GeneratorForward(model, device, attention="flex", return_hidden=True))
            with precision.autocast():
                hidden = forward(x)
            loss, _ = chunked_generator_loss(model, hidden, targets, weights_, 3, precision.autocast)
        else:
            with precision.autocast():
                logits = model(x)
            loss, _ = generator_loss(logits, targets, weights_)
        loss.backward()
        results.append((float(loss), {n: p.grad.float().clone() for n, p in model.named_parameters()
                                      if p.grad is not None}))
    (loss, grads), (fast_loss, fast_grads) = results
    assert fast_loss == pytest.approx(loss, rel=5e-3)
    total = torch.sqrt(sum(g.double().square().sum() for g in grads.values()))
    for name, grad in grads.items():
        error = float((fast_grads[name] - grad).norm()) / max(float(grad.norm()), 1e-3 * float(total))
        assert error <= 5e-2, (name, error)


# --- check 3: an exported tokenizer, its codes, training from them ---------------------------------------------


def test_check3_recipe_from_the_command_line(dataset, trained_tokenizer, tmp_path, capsys):
    """The check-3 commands of docs/dev-notes.md on the tiny data: export the tokenizer run, encode the
    generator's windows with the exported tokenizer, train from the codes and on the fly (prefetch on): the same
    losses, evaluations and weights."""
    export = tmp_path / "export"
    main(["export", "--out", str(export), "--tokenizer-run", str(trained_tokenizer["run_dir"])])
    config = config_for(dataset, export / "tokenizer.pt", tmp_path / "unused")
    path = tmp_path / "generator.yaml"
    OmegaConf.save(config, path)
    codes = tmp_path / "codes"
    main(["encode-codes", "--config", str(path), "--out", str(codes), "--device", "cpu"])
    capsys.readouterr()
    main(["generator", "--config", str(path), f"run_dir={tmp_path / 'fly'}"])
    main(["generator", "--config", str(path), f"run_dir={tmp_path / 'cached'}", f"data.codes_dir={codes}"])
    assert "codes cache" in capsys.readouterr().out
    assert records(tmp_path / "fly") == records(tmp_path / "cached")
    assert records(tmp_path / "fly", "eval") == records(tmp_path / "cached", "eval") != []
    a = torch.load(sorted((tmp_path / "fly" / "checkpoints").glob("*.pt"))[-1], weights_only=False)["model"]
    b = torch.load(sorted((tmp_path / "cached" / "checkpoints").glob("*.pt"))[-1], weights_only=False)["model"]
    assert all(torch.equal(value, b[name]) for name, value in a.items())


# --- level-by-level attention -----------------------------------------------------------------------------------


def dense_attend(mask):
    """Upstream's default attention call: SDPA with the dense mask."""
    def attend(q, k, v, dropout_p):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p,
                                                                is_causal=False)
    return attend


@pytest.mark.parametrize("pattern", ["block_diagonal", "block_causal"])
def test_the_level_layout_is_the_models_mask_exactly(trained_tokenizer, tinystories_generator, pattern):
    _, generator = tiny_generator(trained_tokenizer, attn_pattern=pattern)
    layout = level_layout(generator)
    assert layout.prefix == 1 and layout.segments == ((1, 5), (5, 13), (13, 29)) and layout.causal == (
        pattern == "block_causal")
    assert torch.equal(layout.dense_mask(), generator.attn_mask_for_masking)
    big = level_layout(tinystories_generator)
    assert len(big.segments) == 11 and big.segments[-1] == (513, 641)
    assert torch.equal(big.dense_mask(), tinystories_generator.attn_mask_for_masking)
    allowed = int((big.dense_mask() == 0).sum())
    assert allowed == 1 + sum(length * (length + 1) for length in [8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128])
    # a mask that is not the prefix-plus-levels pattern is refused, not approximated
    generator.attn_mask_for_masking[0, 0, 3, 2] = -torch.inf
    with pytest.raises(ValueError, match="not the prefix-plus-levels pattern"):
        level_layout(generator)


@pytest.mark.parametrize("model", [{}, {"parallel_block": True, "normformer": True},
                                   {"use_layerscale": True, "n_kv_heads": 1}, {"use_rope": False, "bias": False}],
                         ids=["tinystories blocks", "parallel + normformer", "layerscale + GQA", "no rope"])
def test_the_block_forward_is_upstreams_bit_for_bit(trained_tokenizer, model):
    """With upstream's own attention call, `block_forward` is `Block.forward`: the same operations and the same
    random draws (dropout in training)."""
    _, generator = tiny_generator(trained_tokenizer, **model)
    layout = level_layout(generator)
    generator.train()
    rope = (generator.rope_cos, generator.rope_sin) if generator.use_rope else None
    h = torch.randn(3, 29, 32)
    for block in generator.transformer.blocks:
        torch.manual_seed(5)
        expected = block(h, attn_mask=generator.attn_mask_for_masking, rope_cos_sin=rope)
        torch.manual_seed(5)
        got = block_forward(block, h, rope, layout.rotary, dense_attend(generator.attn_mask_for_masking))
        assert torch.equal(got, expected)
        h = expected


def random_qkv(layout: LevelLayout, batch=3, heads=4, head_dim=16, seed=0, dtype=torch.float32, device="cpu"):
    size = layout.segments[-1][1]
    generator = torch.Generator(device=device).manual_seed(seed)
    return [torch.randn(batch, heads, size, head_dim, generator=generator, device=device, dtype=dtype)
            for _ in range(3)]


@pytest.mark.parametrize("which", ["tiny diagonal", "tiny causal", "tinystories"])
def test_level_attention_is_the_masked_attention_and_its_gradients(trained_tokenizer, tinystories_generator, which):
    """Dropout off (eval mode): outputs and the gradients of q, k and v equal the dense path's to FP32 rounding."""
    if which == "tinystories":
        layout = level_layout(tinystories_generator)
    else:
        layout = level_layout(tiny_generator(trained_tokenizer, attn_pattern="block_causal" if "causal" in which
                                             else "block_diagonal")[1])
    q, k, v = random_qkv(layout)
    grad = torch.randn_like(q)
    results = []
    for attend in (dense_attend(layout.dense_mask()), lambda a, b, c, p: level_attention(a, b, c, p, layout)):
        inputs = [t.clone().requires_grad_() for t in (q, k, v)]
        out = attend(*inputs, 0.0)
        out.backward(grad)
        results.append([out.detach(), *(t.grad for t in inputs)])
    for name, dense, level in zip(("out", "dq", "dk", "dv"), *results, strict=True):
        assert torch.allclose(level, dense, rtol=1e-5, atol=1e-6), (which, name, float((level - dense).abs().max()))


def test_level_attention_drops_weights_at_the_same_rate_with_the_same_scaling(trained_tokenizer):
    """With v the one-hot of each key's position, the output is each attention weight, dropped (0) or scaled by
    1 / (1 - p): the share of dropped allowed weights is p, masked pairs never get weight, and the mean over many
    draws is the eval-mode output; the same as the default path's dropout."""
    p = 0.1
    layout = level_layout(tiny_generator(trained_tokenizer)[1])
    size = layout.segments[-1][1]  # 29 positions
    generator = torch.Generator().manual_seed(4)
    q = torch.randn(1, 1, size, 32, generator=generator).expand(500, 4, size, 32)
    k = torch.randn(1, 1, size, 32, generator=generator).expand(500, 4, size, 32)
    v = torch.eye(size, 32).expand(500, 4, size, 32)  # value of key j = e_j
    allowed = layout.dense_mask()[0, 0] == 0
    expected = level_attention(q[:1, :1], k[:1, :1], v[:1, :1], 0.0, layout)[0, 0, :, :size]
    torch.manual_seed(0)
    for attend in (lambda a, b, c, rate: level_attention(a, b, c, rate, layout), dense_attend(layout.dense_mask())):
        out = attend(q, k, v, p)[..., :size]
        assert bool((out[..., ~allowed] == 0).all()), "a masked pair got weight"
        weights = out[..., allowed]
        dropped = float((weights == 0).double().mean())
        assert dropped == pytest.approx(p, abs=0.005)
        kept = weights[weights != 0]
        scale = (kept / expected[allowed].expand_as(weights)[weights != 0])
        assert torch.allclose(scale, torch.full_like(scale, 1 / (1 - p)), rtol=1e-4)
        assert torch.allclose(out.mean(dim=(0, 1)), expected, atol=0.04)


@pytest.mark.parametrize("pattern", ["block_diagonal", "block_causal"])
def test_hidden_states_and_parameter_gradients_with_level_attention(trained_tokenizer, pattern):
    """The whole trunk in eval mode (dropout off): hidden states and every parameter's gradient equal the default
    path's to FP32 rounding; in train mode both run with the same dropout rate (not the same draws)."""
    _, generator = tiny_generator(trained_tokenizer, attn_pattern=pattern)
    layout = level_layout(generator)
    generator.eval()
    x = torch.randn(4, 29, generator.transformer.wte.in_features)
    results = []
    for use in (None, layout):
        generator.zero_grad(set_to_none=True)
        hidden = hidden_states(generator, x, layout=use)
        head_logits(generator, hidden).square().mean().backward()
        results.append((hidden.detach(), {n: p.grad.clone() for n, p in generator.named_parameters()
                                          if p.grad is not None}))
    (hidden, grads), (level_hidden, level_grads) = results
    assert torch.allclose(level_hidden, hidden, rtol=1e-5, atol=1e-6)
    assert level_grads.keys() == grads.keys()
    for name, grad in grads.items():
        assert torch.allclose(level_grads[name], grad, rtol=1e-4, atol=1e-7), name
    generator.train()
    assert torch.isfinite(hidden_states(generator, x, layout=layout)).all()


def test_a_level_attention_run_trains_like_the_default_one_without_dropout(dataset, trained_tokenizer, tmp_path):
    """6 updates with dropout 0: the same losses to FP32 rounding; checkpoints hold the same keys; evaluation runs the
    model's own (default) attention."""
    from ncm_train.config import finalize_config

    results = {}
    for level in (False, True):
        config = OmegaConf.to_container(config_for(dataset, trained_tokenizer["path"], tmp_path / str(level),
                                                   level_attention=level))
        config["model"]["dropout"] = 0.0
        trainer = GeneratorTrainer(finalize_config(config))
        assert isinstance(trainer.forward_model, GeneratorForward) == level
        assert not trainer.loss_from_hidden
        trainer.fit()
        results[level] = (records(tmp_path / str(level)), records(tmp_path / str(level), "eval"), trainer)
    for plain, level in zip(results[False][0], results[True][0], strict=True):
        for key in ("loss", "cross_entropy", "grad_norm"):
            assert level[key] == pytest.approx(plain[key], rel=1e-4), key
    for plain, level in zip(results[False][1], results[True][1], strict=True):
        assert level["valid_cross_entropy"] == pytest.approx(plain["valid_cross_entropy"], rel=1e-4)
    assert results[True][2].model.state_dict().keys() == results[False][2].model.state_dict().keys()
    # with dropout (the paper recipe) it trains too
    GeneratorTrainer(config_for(dataset, trained_tokenizer["path"], tmp_path / "dropout", level_attention=True,
                                max_steps=2)).fit()


def test_level_attention_compiles_without_graph_breaks_and_passes_the_gradient_check(dataset, trained_tokenizer,
                                                                                    tmp_path):
    import torch._dynamo as dynamo

    from ncm_train.benchmark import parse_variant, run_benchmark

    path = tmp_path / "generator.yaml"
    OmegaConf.save(generator_config(dataset, tmp_path / "run", trained_tokenizer["path"]), path)
    variants = [parse_variant("default: train.compile=true"),
                parse_variant("level: train.compile=true train.level_attention=true"),
                parse_variant("level chunk3: train.compile=true train.level_attention=true train.loss_chunk_windows=3")]
    try:
        default, level, chunked = run_benchmark(str(path), variants, warmup=2, steps=1, profile_steps=0,
                                                run_dir=tmp_path, check_grads=True)
    finally:
        dynamo.reset()
    for result in (default, level, chunked):
        assert result["error"] is None and result["grad_check"]["ok"], result
        assert result["eager_frames"] == 0 and result["recompile_limit_hits"] == 0
    assert level["graph_breaks"] == default["graph_breaks"] and level["recompiles"] == default["recompiles"]


def test_a_resume_of_a_checkpoint_from_before_a_key_existed_warns_only_about_real_changes(dataset, trained_tokenizer,
                                                                                         tmp_path, capsys):
    """A checkpoint written by older code has no `train.level_attention` (etc.): those keys count as their default,
    which is how that code ran; set to something else now, they are named."""
    config = config_for(dataset, trained_tokenizer["path"], tmp_path, max_steps=2)
    GeneratorTrainer(config).fit()
    path = sorted((tmp_path / "checkpoints").glob("*.pt"))[-1]
    checkpoint = torch.load(path, weights_only=False)
    for key in ("level_attention", "flex_attention", "loss_chunk_windows", "prefetch_batches"):
        del checkpoint["config"]["train"][key]
    torch.save(checkpoint, path)
    config.train.max_steps = 3
    capsys.readouterr()
    GeneratorTrainer(config, resume=True)
    out = capsys.readouterr().out
    assert "train.max_steps: 2 -> 3" in out
    assert not any(key in out for key in ("level_attention", "flex_attention", "loss_chunk_windows"))
    config.train.level_attention = True
    GeneratorTrainer(config, resume=True)
    assert "train.level_attention: False -> True" in capsys.readouterr().out


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_level_attention_on_cuda(trained_tokenizer, tinystories_generator, dtype):
    """On the real level structure: outputs and q, k, v gradients against SDPA with the dense mask (dropout off,
    eager and compiled), and with dropout the share of dropped weights (the flash or memory-efficient kernel's
    dropout) on the tiny structure, whose 29 positions fit one-hot values."""
    device = torch.device("cuda")
    layout = level_layout(tinystories_generator)
    q, k, v = random_qkv(layout, batch=4, heads=4, head_dim=64, dtype=dtype, device=device)
    grad = torch.randn_like(q)
    dense = layout.dense_mask().to(device, dtype)
    results = []
    for attend in (dense_attend(dense), lambda a, b, c, p: level_attention(a, b, c, p, layout),
                   torch.compile(lambda a, b, c, p: level_attention(a, b, c, p, layout))):
        inputs = [t.clone().requires_grad_() for t in (q, k, v)]
        out = attend(*inputs, 0.0)
        out.backward(grad)
        results.append([out.detach().float(), *(t.grad.float() for t in inputs)])
    tolerance = 1e-4 if dtype == torch.float32 else 2e-2
    for other in results[1:]:
        for name, a, b in zip(("out", "dq", "dk", "dv"), results[0], other, strict=True):
            assert float((a - b).norm() / b.norm()) <= tolerance, name
    small = level_layout(tiny_generator(trained_tokenizer)[1])
    size = small.segments[-1][1]
    qs = torch.randn(1, 1, size, 32, device=device, dtype=dtype).expand(500, 4, size, 32)
    ks = torch.randn(1, 1, size, 32, device=device, dtype=dtype).expand(500, 4, size, 32)
    vs = torch.eye(size, 32, device=device, dtype=dtype).expand(500, 4, size, 32)
    out = level_attention(qs, ks, vs, 0.1, small)[..., :size].float().cpu()
    allowed = small.dense_mask()[0, 0] == 0
    assert bool((out[..., ~allowed] == 0).all())
    assert float((out[..., allowed] == 0).double().mean()) == pytest.approx(0.1, abs=0.005)


@needs_cuda
def test_compiled_level_attention_training_forward_matches_the_eager_model_on_cuda(tinystories_generator):
    """Loss and every parameter's gradient (dropout off): the compiled `GeneratorForward` with level attention under
    BF16 autocast against the model's own eager forward (what `--check-grads` compares)."""
    device = torch.device("cuda")
    precision = pick_precision("bf16", device)
    model = copy.deepcopy(tinystories_generator).to(device).train()
    generator = torch.Generator(device=device).manual_seed(2)
    x = torch.randn(8, 641, model.transformer.wte.in_features, generator=generator, device=device)
    targets = torch.randint(0, 4096, (8, 640), generator=generator, device=device)
    weights_ = position_weights(list(model.levels[1:]), 0.0).to(device)
    results = []
    for forward in (model, torch.compile(GeneratorForward(model, device, attention="level"))):
        model.zero_grad(set_to_none=True)
        with precision.autocast():
            logits = forward(x)
        loss, _ = generator_loss(logits, targets, weights_)
        loss.backward()
        results.append((float(loss), {n: p.grad.float().clone() for n, p in model.named_parameters()
                                      if p.grad is not None}))
    (loss, grads), (level_loss, level_grads) = results
    assert level_loss == pytest.approx(loss, rel=5e-3)
    total = torch.sqrt(sum(g.double().square().sum() for g in grads.values()))
    for name, grad in grads.items():
        error = float((level_grads[name] - grad).norm()) / max(float(grad.norm()), 1e-3 * float(total))
        assert error <= 5e-2, (name, error)


def test_resume_fills_keys_an_old_checkpoint_lacks_with_what_its_code_did():
    from ncm_train.config import LEGACY_VALUES, NEUTRAL_KEYS, with_defaults

    saved = {"train": {"max_steps": 5}, "checkpoint": {"every_steps": 3}}
    generator = with_defaults(saved, "generator")
    assert generator["train"]["prefetch_batches"] is False  # the generator did not prefetch (default true now)
    assert generator["train"]["level_attention"] is False and generator["train"]["loss_chunk_windows"] == 0
    assert generator["train"]["compile_cache_limit"] == 8 and generator["checkpoint"]["keep_milestones"] is False
    assert generator["data"] == {"codes_dir": None} and generator["train"]["deadline_unix"] is None
    assert generator["train"]["max_steps"] == 5 and generator["checkpoint"]["every_steps"] == 3  # kept
    assert "corruption" not in generator["train"]  # neither legacy nor neutral: stays missing, a change is named
    tokenizer = with_defaults(saved, "tokenizer")
    assert tokenizer["train"]["lean_quantizer"] is False and tokenizer["train"]["prefetch_batches"] is False
    assert "level_attention" not in tokenizer["train"]
    assert with_defaults({"train": {"prefetch_batches": True}}, "generator")["train"]["prefetch_batches"] is True
    # every key the defaults gained since the first commit is listed, so none is filled by coincidence
    from ncm_train.config import stage_defaults

    for stage in ("tokenizer", "generator"):
        listed = {*LEGACY_VALUES["shared"], *LEGACY_VALUES[stage], *NEUTRAL_KEYS}
        defaults = stage_defaults(stage)
        assert all(OmegaConf.select(defaults, key, default="?") != "?" for key in listed), stage


def test_a_resume_checks_the_level_layout_against_the_mask_it_loads(dataset, trained_tokenizer, tmp_path):
    config = config_for(dataset, trained_tokenizer["path"], tmp_path, max_steps=2, level_attention=True)
    GeneratorTrainer(config).fit()
    path = sorted((tmp_path / "checkpoints").glob("*.pt"))[-1]
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["model"]["attn_mask_for_masking"][0, 0, 3, 2] = -torch.inf
    torch.save(checkpoint, path)
    config.train.max_steps = 3
    with pytest.raises(ValueError, match="not the prefix-plus-levels pattern"):
        GeneratorTrainer(config, resume=True)


def test_the_benchmark_times_the_loss_and_with_chunks_the_heads(dataset, trained_tokenizer, tmp_path):
    from ncm_train.benchmark import parse_variant, run_benchmark

    path = tmp_path / "generator.yaml"
    OmegaConf.save(generator_config(dataset, tmp_path / "run", trained_tokenizer["path"]), path)
    plain, chunked = run_benchmark(str(path), [parse_variant("plain"),
                                               parse_variant("chunked: train.loss_chunk_windows=3")],
                                   warmup=1, steps=1, profile_steps=2, run_dir=tmp_path)
    for result in (plain, chunked):
        assert result["error"] is None and result["parts_ms"]["loss"] > 0
    import ncm_train.generator_trainer as generator_trainer
    from ncm_train.generator_forward import chunked_generator_loss as original

    assert generator_trainer.chunked_generator_loss is original and generator_trainer.generator_loss is generator_loss
