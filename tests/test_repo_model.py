"""The ncm-repo generator on the tiny compressor: FlexAttention equals the dense reference (outputs and gradients),
no leakage of a window's own tokens, later windows or other documents into its logits (level 0 included), the
positions reach the codes only, the context embedding, the optimizer groups, the model block, and the parameter
counts of the M3 and M3a configs."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from conftest import CODEBOOK, LEVELS, VOCAB, WINDOW
from ncm_train import repo_model
from ncm_train.repo_layout import ABSENT, build_layout, pretraining_layout
from ncm_train.repo_model import (
    CONTEXT_EMBEDDING,
    build_repo_model,
    code_inputs_from_codes,
    complete_model_block,
    load_model_block,
    optimizer_groups,
    parameter_counts,
    upstream_model_block,
)
from ncm_train.upstream import REPO_ROOT, build_vqvae
from repo_helpers import random_pair_layout, random_pretraining_layout

CODE_LENGTH = sum(LEVELS[1:])
TOTAL = sum(LEVELS)

# Tolerances of FlexAttention against the dense reference. Both run in FP64 on CPU; they differ only in the order of
# the softmax sums (FlexAttention's unfused reference implementation vs SDPA's math kernel).
FP64_OUTPUT_ATOL = 1e-12
FP64_GRAD_RTOL = 1e-10  # relative to each gradient's largest entry
FP32_OUTPUT_ATOL = 1e-5

# The tiny compressor of conftest.py (random weights: these tests never train it).
TINY_VQVAE = {
    "n_layers": 2,
    "embed_dim": 32,
    "in_vocab_size": VOCAB,
    "context_length": WINDOW,
    "compression_factor": 1,
    "dropout": 0.0,
    "pre_quant_groupnorm": 8,
    "use_qk_norm": True,
    "pre_quant_dropout": 0.0,
    "vqvae_vocab_size": [CODEBOOK] * len(LEVELS),
    "checkpoint_path": "tokenizer.pt",
    "vector_quantizer_config": {
        "clss": "multiscale_residual_vector_quantizer",
        "decay": 0.95,
        "epsilon": 1.0e-5,
        "commitment_cost": 0.25,
        "learned_l1_sampling": True,
        "learned_l1_cascade": True,
        "learned_l1_cascade_base": 4,
        "learned_all_sampling": False,
        "quant_resi": {"enabled": True, "ratio": 0.5, "share_mode": 0, "learnable_ratio": False},
        "aux": {"fine_drop": {"prob": 0.5, "min_keep": 1}},
        "levels": {"use_manual_levels": True, "manual_levels": LEVELS},
    },
}


def tiny_model_block(**overrides) -> dict:
    """The tiny ncm-repo test config: 2 layers, 2 heads (GQA off), width 32, on the tiny compressor."""
    return {"arch": "ncm-repo", "n_layer": 2, "n_head": 2, "n_embd": 32, "vocab_size": [CODEBOOK] * (len(LEVELS) - 1),
            "flex_block_size": 16, **overrides}


@pytest.fixture(scope="module")
def vqvae():
    torch.manual_seed(0)
    model = build_vqvae(TINY_VQVAE).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def make_model(vqvae, dtype=torch.float64, seed: int = 1, **overrides):
    torch.manual_seed(seed)
    model = build_repo_model(vqvae, tiny_model_block(**overrides)).to(dtype).eval()
    # Learned head scales start at 1; move them off so the heads are not all alike.
    with torch.no_grad():
        for head in [model.lm_head_l0, *model.lm_heads]:
            head.log_inv_T.uniform_(-0.5, 0.5)
    return model


def make_inputs(vqvae, layout, seed: int, dtype=torch.float64):
    """Random raw tokens and random codes of every window, turned into code inputs by upstream's
    `idx_to_ncm_input`."""
    generator = torch.Generator().manual_seed(seed)
    raw = torch.randint(0, VOCAB, (layout.batch, layout.raw_length), generator=generator)
    codes = torch.randint(0, CODEBOOK, (layout.batch, layout.windows, TOTAL), generator=generator)
    return raw, code_inputs_from_codes(vqvae, codes).to(dtype)


def layouts(seed: int, count: int, variant: str = "baseline"):
    rng = np.random.default_rng(seed)
    for index in range(count):
        if index % 2:
            yield random_pair_layout(rng, batch=2, raw_length=int(rng.integers(20, 50)), windows=3, variant=variant)
        else:
            yield random_pretraining_layout(rng, batch=2, windows=4, variant=variant)


def flex_with_cpu_backward(query, key, value, block_mask=None, **_):
    """FlexAttention with its own backward on CPU. The public `flex_attention` refuses inputs that need gradients on
    CPU (it only has fused backward kernels for GPUs), but the higher-order op it calls has a reference forward and
    backward for any device: call it the way the public function does, minus that check. Test only."""
    try:
        import torch.nn.attention.flex_attention as flex
        from torch._higher_order_ops.flex_attention import flex_attention as flex_op
        from torch._higher_order_ops.utils import setup_compilation_env
    except ImportError as error:  # private API: skip rather than fail on another torch
        pytest.skip(f"FlexAttention's higher-order op is not importable here: {error}")
    scale = 1.0 / math.sqrt(query.size(-1))

    def call(*arguments):
        return flex_op(*arguments)

    try:
        options = flex._apply_kernel_options(query, key, value, False, None, None)
        with setup_compilation_env() as backend:
            out, _, _ = torch.compile(call, backend=backend, fullgraph=True)(
                query, key, value, flex._identity, block_mask.as_tuple(), scale, options)
    except (TypeError, AttributeError) as error:  # private API whose signature changed
        pytest.skip(f"FlexAttention's higher-order op has another signature here: {error}")
    return out


# --- FlexAttention == dense reference --------------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["baseline", "centres"])
def test_flex_equals_dense_outputs(vqvae, variant):
    model = make_model(vqvae, positions=variant)
    for index, layout in enumerate(layouts(seed=10, count=6, variant=variant)):
        raw, codes = make_inputs(vqvae, layout, seed=index)
        with torch.no_grad():
            dense = model(raw, codes, layout, attention="dense")
            flex = model(raw, codes, layout, attention="flex")
        assert dense.shape == (layout.batch, layout.windows, TOTAL, CODEBOOK)
        assert torch.isfinite(dense).all()
        assert (flex - dense).abs().max().item() <= FP64_OUTPUT_ATOL


def test_flex_equals_dense_outputs_fp32(vqvae):
    model = make_model(vqvae, dtype=torch.float32)
    for index, layout in enumerate(layouts(seed=11, count=4)):
        raw, codes = make_inputs(vqvae, layout, seed=index, dtype=torch.float32)
        with torch.no_grad():
            difference = model(raw, codes, layout, attention="flex") - model(raw, codes, layout, attention="dense")
        assert difference.abs().max().item() <= FP32_OUTPUT_ATOL


def test_flex_equals_dense_gradients(vqvae, monkeypatch):
    import models.common

    monkeypatch.setattr(models.common, "_flex_attention", flex_with_cpu_backward)
    model = make_model(vqvae, positions="centres")
    for index, layout in enumerate(layouts(seed=12, count=4, variant="centres")):
        raw, codes = make_inputs(vqvae, layout, seed=index)
        targets = torch.randint(0, CODEBOOK, (layout.batch, layout.windows, TOTAL),
                                generator=torch.Generator().manual_seed(100 + index))
        present = (layout.ctx_end != ABSENT)[:, :, None].expand_as(targets)
        gradients = {}
        for attention in ("dense", "flex"):
            model.zero_grad(set_to_none=True)
            code_inputs = codes.clone().requires_grad_(True)
            logits = model(raw, code_inputs, layout, attention=attention)
            loss = torch.nn.functional.cross_entropy(logits[present], targets[present])
            loss.backward()
            gradients[attention] = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
            gradients[attention]["code_inputs"] = code_inputs.grad.clone()
        assert gradients["dense"].keys() == gradients["flex"].keys()
        assert CONTEXT_EMBEDDING in gradients["dense"]
        for name, dense in gradients["dense"].items():
            scale = dense.abs().max().item()
            difference = (gradients["flex"][name] - dense).abs().max().item()
            assert difference <= FP64_GRAD_RTOL * max(scale, 1e-12), f"{name}: {difference} vs {scale}"


# --- leakage ---------------------------------------------------------------------------------------------------------


def _window_logits(model, raw, codes, layout, attention):
    with torch.no_grad():
        return model(raw, codes, layout, attention=attention)


@pytest.mark.parametrize("attention", ["dense", "flex"])
def test_no_leakage_of_own_tokens_later_windows_or_other_documents(vqvae, attention):
    """Changing window j's own tokens (r_{ctx_end+1} ..) and every later token, with its code inputs fixed, leaves all
    of window j's logits unchanged, level 0 included; so does changing the tokens of other documents, and the code
    inputs of other windows. Changing a token window j may see (r_ctx_end) does change them: the test can fail."""
    model = make_model(vqvae)
    rng = np.random.default_rng(20)
    cases = [random_pretraining_layout(rng, batch=2, windows=4) for _ in range(3)]
    # a sequence of two documents, the second starting inside window 2 (window 2 straddles them)
    cases.append(pretraining_layout(torch.tensor([[0] * 40 + [1] * 24]), LEVELS, WINDOW))
    cases += [random_pair_layout(rng, batch=2, raw_length=40, windows=3) for _ in range(3)]
    generator = torch.Generator().manual_seed(21)
    for case, layout in enumerate(cases):
        raw, codes = make_inputs(vqvae, layout, seed=30 + case)
        base = _window_logits(model, raw, codes, layout, attention)
        raw_doc = layout.doc[:, : layout.raw_length]
        for b in range(layout.batch):
            for j, end in enumerate(layout.ctx_end[b].tolist()):
                if end == ABSENT:
                    continue
                # window j's own tokens and everything after them
                changed = raw.clone()
                changed[b, end + 1 :] = torch.randint(0, VOCAB, (layout.raw_length - end - 1,), generator=generator)
                assert torch.equal(_window_logits(model, changed, codes, layout, attention)[b, j], base[b, j])
                # tokens of other documents, before ctx_end too
                other = raw_doc[b] != layout.window_doc[b, j]
                if bool(other.any()):
                    changed = raw.clone()
                    changed[b, other] = (raw[b, other] + 1 + torch.randint(0, VOCAB - 1, (int(other.sum()),),
                                                                           generator=generator)) % VOCAB
                    assert torch.equal(_window_logits(model, changed, codes, layout, attention)[b, j], base[b, j])
                # the code inputs of every other window
                others = [w for w in range(layout.windows) if w != j]
                if others:
                    changed_codes = codes.clone()
                    changed_codes[b, others] = torch.randn_like(changed_codes[b, others])
                    assert torch.equal(_window_logits(model, raw, changed_codes, layout, attention)[b, j], base[b, j])
                # positive control: r_ctx_end is seen by every level of window j
                changed = raw.clone()
                changed[b, end] = (raw[b, end] + 1) % VOCAB
                moved = (_window_logits(model, changed, codes, layout, attention)[b, j] - base[b, j]).abs()
                assert bool((moved.amax(dim=-1) > 0).all()), "a level of window j does not see r_ctx_end"


def test_levels_are_block_diagonal(vqvae):
    """Changing window j's inputs of level k changes only level k of window j: level 0 (read from the raw stream),
    the other levels and the other windows stay."""
    model = make_model(vqvae)
    layout = pretraining_layout(torch.zeros(1, 3 * WINDOW, dtype=torch.long), LEVELS, WINDOW)
    raw, codes = make_inputs(vqvae, layout, seed=40)
    base = _window_logits(model, raw, codes, layout, "dense")
    starts = np.cumsum([0, *LEVELS[1:]])
    for k in range(len(LEVELS) - 1):
        changed = codes.clone()
        changed[0, 1, starts[k] : starts[k + 1]] += 1.0
        after = _window_logits(model, raw, changed, layout, "dense")
        moved = (after - base).abs().amax(dim=-1)[0]  # [W, TOTAL]
        level = slice(1 + starts[k], 1 + starts[k + 1])
        assert bool((moved[1, level] > 0).all())
        moved[1, level] = 0
        assert moved.max().item() == 0.0


# --- positions -------------------------------------------------------------------------------------------------------


def test_positions_reach_the_codes_only(vqvae):
    """The same weights under both position variants: level 0 (raw stream) and the finest level (the variants agree
    there, and its block sees only raw keys and itself) are identical, the coarser levels differ."""
    baseline = make_model(vqvae, positions="baseline")
    centres = make_model(vqvae, positions="centres")
    centres.load_state_dict(baseline.state_dict())
    docs = torch.zeros(2, 4 * WINDOW, dtype=torch.long)
    first = pretraining_layout(docs, LEVELS, WINDOW, "baseline")
    second = pretraining_layout(docs, LEVELS, WINDOW, "centres")
    raw, codes = make_inputs(vqvae, first, seed=50)
    a = _window_logits(baseline, raw, codes, first, "dense")
    b = _window_logits(centres, raw, codes, second, "dense")
    finest = TOTAL - LEVELS[-1]
    assert torch.equal(a[:, :, 0], b[:, :, 0])
    assert torch.equal(a[:, :, finest:], b[:, :, finest:])
    assert (a[:, :, 1:finest] - b[:, :, 1:finest]).abs().amax(dim=-1).min().item() > 0


def test_per_sequence_positions_equal_one_sequence_at_a_time(vqvae):
    """A batch whose sequences have different ctx_end (per-sequence RoPE tables) gives each sequence the logits it
    gets alone (one shared table)."""
    model = make_model(vqvae, positions="centres")
    raw_doc = torch.tensor([[0] * 30, [0] * 12 + [1] * 18])
    ctx_end = torch.tensor([[5, 17], [20, ABSENT]])
    layout = build_layout(raw_doc, ctx_end, LEVELS, WINDOW, "centres")
    assert layout.positions.dim() == 2
    raw, codes = make_inputs(vqvae, layout, seed=60)
    together = _window_logits(model, raw, codes, layout, "dense")
    for b in range(2):
        alone = build_layout(raw_doc[b : b + 1], ctx_end[b : b + 1], LEVELS, WINDOW, "centres")
        assert alone.positions.dim() == 1
        single = _window_logits(model, raw[b : b + 1], codes[b : b + 1], alone, "dense")
        present = ctx_end[b] != ABSENT
        assert (together[b, present] - single[0, present]).abs().max().item() <= 1e-12


def test_model_refuses_a_layout_of_another_variant(vqvae):
    model = make_model(vqvae, positions="centres")
    layout = pretraining_layout(torch.zeros(1, WINDOW, dtype=torch.long), LEVELS, WINDOW, "baseline")
    raw, codes = make_inputs(vqvae, layout, seed=0)
    with pytest.raises(ValueError, match="positions"):
        model(raw, codes, layout, attention="dense")


# --- context embedding, optimizer groups, state dict ----------------------------------------------------------------


def test_context_embedding_starts_from_the_compressor(vqvae):
    model = make_model(vqvae, dtype=torch.float32)
    projection = model.transformer.wte
    expected = vqvae.encoder.wte.weight @ projection.weight.t() + projection.bias
    assert model.ctx_wte.weight.shape == (VOCAB, 32)
    assert torch.allclose(model.ctx_wte.weight, expected, atol=1e-6)
    with torch.no_grad():
        model.ctx_wte.weight.normal_()
    model.init_context_from_compressor()
    assert torch.allclose(model.ctx_wte.weight, expected, atol=1e-6)
    assert model.ctx_wte.weight.requires_grad


def test_optimizer_groups_never_decay_the_context_embedding(vqvae):
    model = make_model(vqvae)
    names = {id(p): n for n, p in model.named_parameters()}
    for decay_1d in (False, True):
        groups = optimizer_groups(model, 0.1, decay_1d=decay_1d)
        by_name = {group["name"]: group for group in groups}
        assert [names[id(p)] for p in by_name["context_embedding"]["params"]] == [CONTEXT_EMBEDDING]
        assert by_name["context_embedding"]["weight_decay"] == 0.0
        assert by_name["decay"]["weight_decay"] == 0.1
        listed = [id(p) for group in groups for p in group["params"]]
        assert sorted(listed) == sorted(id(p) for p in model.parameters() if p.requires_grad)
        one_d = [names[id(p)] for p in by_name["no_decay"]["params"]]
        assert (one_d == []) if decay_1d else (one_d and all(model.get_parameter(n).dim() < 2 for n in one_d))
    torch.optim.AdamW(optimizer_groups(model, 0.1), lr=1e-3)  # AdamW takes the groups as they are


def test_state_dict_uses_upstream_names_and_holds_no_compressor(vqvae):
    keys = set(make_model(vqvae).state_dict())
    assert {"ctx_wte.weight", "transformer.wte.weight", "transformer.wle.weight", "transformer.ln_f.weight",
            "transformer.blocks.0.attn.c_attn.weight", "lm_head_l0.proj.weight", "lm_heads.0.proj.weight",
            "lvl_1L"} <= keys
    assert not any(key.startswith(("vqvae", "encoder", "vq.")) for key in keys)
    assert not any(key.startswith(("rope_", "attn_mask")) for key in keys)


# --- compressor on a GPU ---------------------------------------------------------------------------------------------

# The trainer and the runtime hand the model a compressor already on the GPU. MPS stands in for CUDA on a Mac.
ACCELERATORS = [pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")),
                pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS"))]


def vqvae_on(device: str):
    torch.manual_seed(0)
    model = build_vqvae(TINY_VQVAE).eval().to(device)
    model.requires_grad_(False)
    return model


def devices_of(module: torch.nn.Module) -> set[str]:
    return {tensor.device.type for tensor in [*module.parameters(), *module.buffers()]}


@pytest.mark.parametrize("device", ACCELERATORS)
def test_model_builds_on_a_compressor_on_the_gpu(device, monkeypatch):
    """Upstream's constructor mixes the compressor's weights with its own new CPU ones: the build runs with the
    compressor on the CPU and puts it back. The context embedding re-init works across devices too (the trainer
    calls it before moving the model)."""
    vqvae = vqvae_on(device)
    seen = []

    def recording(compressor, block):
        seen.append(devices_of(compressor))
        return real(compressor, block)

    real = repo_model.build_generator
    monkeypatch.setattr(repo_model, "build_generator", recording)
    model = build_repo_model(vqvae, tiny_model_block())
    assert seen == [{"cpu"}]
    assert devices_of(vqvae) == {device}
    model.init_context_from_compressor()  # model on the CPU, compressor on the GPU
    cpu_result = model.ctx_wte.weight.clone()
    model.to(device)
    model.init_context_from_compressor()
    projection = model.transformer.wte
    expected = vqvae.encoder.wte.weight @ projection.weight.t() + projection.bias
    assert torch.allclose(model.ctx_wte.weight, expected, atol=1e-5)
    assert torch.allclose(cpu_result, expected.cpu(), atol=1e-4)


@pytest.mark.parametrize("device", ACCELERATORS)
def test_compressor_goes_back_to_the_gpu_when_the_build_fails(device, monkeypatch):
    vqvae = vqvae_on(device)
    seen = []

    def failing(compressor, block):
        seen.append(devices_of(compressor))
        raise RuntimeError("build failed")

    monkeypatch.setattr(repo_model, "build_generator", failing)
    with pytest.raises(RuntimeError, match="build failed"):
        build_repo_model(vqvae, tiny_model_block())
    assert seen == [{"cpu"}]
    assert devices_of(vqvae) == {device}


def test_model_refuses_a_compressor_split_across_devices():
    vqvae = vqvae_on("cpu")
    vqvae.encoder.to("meta")
    with pytest.raises(ValueError, match="split across devices"):
        build_repo_model(vqvae, tiny_model_block())


# --- model block -----------------------------------------------------------------------------------------------------


def test_model_block_defaults_and_checks():
    block = complete_model_block(tiny_model_block())
    assert block.positions == "baseline" and block.dropout == 0.0 and block.arch == "ncm-repo"
    upstream = upstream_model_block(tiny_model_block())
    assert upstream.predict_level0 and upstream.use_rope and upstream.ctx_encoder.n_layer == 0
    assert not {"arch", "positions", "attention_dropout"} & set(upstream)
    complete_model_block(tiny_model_block(predict_level0=True))  # a fixed setting at its value is fine
    for bad, message in [({"positions": "scaled"}, "positions"), ({"predict_level0": False}, "fixes"),
                         ({"wobble": 1}, "does not take"), ({"arch": "ncm"}, "arch"), ({"flex_block_size": 0}, "flex"),
                         ({"attention_dropout": 1.5}, "attention_dropout")]:
        with pytest.raises(ValueError, match=message):
            complete_model_block(tiny_model_block(**bad))
    with pytest.raises(ValueError, match="lacks"):
        complete_model_block({"n_layer": 2})


def test_flex_trains_with_residual_dropout_but_not_attention_dropout(vqvae):
    layout = pretraining_layout(torch.zeros(1, 2 * WINDOW, dtype=torch.long), LEVELS, WINDOW)
    raw, codes = make_inputs(vqvae, layout, seed=0)
    model = make_model(vqvae, dropout=0.1).train()
    assert all(block.attn.dropout == 0.0 for block in model.transformer.blocks)
    with torch.no_grad():  # FlexAttention has no backward on CPU; training mode is what turns dropout on
        first = model(raw, codes, layout, attention="flex")
        assert not torch.equal(first, model(raw, codes, layout, attention="flex"))  # residual and MLP dropout are on
    model.eval()
    with torch.no_grad():
        assert torch.equal(model(raw, codes, layout, attention="flex"), model(raw, codes, layout, attention="flex"))
    attention = make_model(vqvae, attention_dropout=0.1).train()
    assert all(block.attn.dropout == 0.1 for block in attention.transformer.blocks)
    with pytest.raises(ValueError, match="attention_dropout"):
        attention(raw, codes, layout, attention="flex")
    attention(raw, codes, layout, attention="dense")
    with torch.no_grad():
        attention.eval()(raw, codes, layout, attention="flex")  # no dropout outside training


def test_forward_refuses_a_block_mask_of_another_layout(vqvae):
    model = make_model(vqvae)
    layout = pretraining_layout(torch.zeros(2, 2 * WINDOW, dtype=torch.long), LEVELS, WINDOW)
    raw, codes = make_inputs(vqvae, layout, seed=0)
    longer = pretraining_layout(torch.zeros(2, 3 * WINDOW, dtype=torch.long), LEVELS, WINDOW)
    single = pretraining_layout(torch.zeros(1, 2 * WINDOW, dtype=torch.long), LEVELS, WINDOW)
    for other in (longer, single):
        with pytest.raises(ValueError, match="block mask"):
            model(raw, codes, layout, attention="flex", block_mask=other.block_mask(16))
    with torch.no_grad():
        given = model(raw, codes, layout, attention="flex", block_mask=layout.block_mask(16))
        assert torch.equal(given, model(raw, codes, layout, attention="flex"))


# --- M3 / M3a configs ------------------------------------------------------------------------------------------------


def test_parameter_counts_of_the_m3_configs(capsys):
    """M3 and M3a built on the meta device (no memory) on a 32k compressor (the Ruby compressor's settings with a
    32,768 vocabulary): design section 5 says ~681M and ~290M for the generators."""
    vqvae_block = OmegaConf.load(REPO_ROOT / "configs" / "ruby" / "compressor.yaml").vqvae
    vqvae_block.in_vocab_size = 32768
    expected = {"m3": (0.66e9, 0.70e9, 1536), "m3a": (0.28e9, 0.30e9, 1024)}
    with torch.device("meta"):
        compressor = build_vqvae(vqvae_block)
        compressor_params = sum(p.numel() for p in compressor.parameters())
        for name, (low, high, width) in expected.items():
            model = build_repo_model(compressor, load_model_block(REPO_ROOT / "configs" / "m3" / f"model_{name}.yaml"))
            counts = parameter_counts(model)
            assert low <= counts["total"] <= high, counts
            assert counts["context_embedding"] == 32768 * width
            with capsys.disabled():
                print(f"\n[{name}] " + ", ".join(f"{part} {count / 1e6:.2f}M" for part, count in counts.items())
                      + f"; compressor {compressor_params / 1e6:.2f}M")


def test_m3_config_files_are_complete():
    for name in ("m3", "m3a"):
        path = Path(REPO_ROOT / "configs" / "m3" / f"model_{name}.yaml")
        block = load_model_block(path)
        assert block.dropout == 0.0 and block.n_embd // block.n_head == 64 and len(block.vocab_size) == 11
