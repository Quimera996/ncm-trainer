"""The FlexAttention fallback (`repo_attention`, design section 7): the split attention equals FlexAttention and the
dense reference on CPU, outputs and gradients, on random pretraining and pairs layouts (absent windows, padding,
documents straddling windows), with every kernel that runs here, any chunk size, and every checkpointing mode."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from test_repo_model import (  # noqa: F401  (vqvae is a fixture)
    CONTEXT_EMBEDDING,
    FP64_GRAD_RTOL,
    FP64_OUTPUT_ATOL,
    TOTAL,
    flex_with_cpu_backward,
    layouts,
    make_inputs,
    make_model,
    vqvae,
)

from conftest import CODEBOOK, LEVELS, WINDOW
from ncm_train.repo_attention import SplitPlan, doc_starts, split_attention
from ncm_train.repo_layout import ABSENT, PAD_DOC, build_layout, pretraining_layout
from repo_helpers import random_pair_layout, random_pretraining_layout


def attention_inputs(layout, heads=2, dim=8, seed=0, dtype=torch.float64):
    generator = torch.Generator().manual_seed(seed)
    shape = (layout.batch, heads, layout.length, dim)
    return [torch.randn(shape, generator=generator, dtype=dtype).requires_grad_(True) for _ in range(3)]


def dense_reference(q, k, v, layout):
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=layout.dense_mask())


@pytest.mark.parametrize("kernel", ["cpu", "math"])
@pytest.mark.parametrize("chunk", [1, 7, 16, 1000])
def test_split_attention_equals_dense_outputs_and_gradients(kernel, chunk):
    rng = np.random.default_rng(chunk)
    for index in range(6):
        if index % 2:
            layout = random_pair_layout(rng, batch=2, raw_length=int(rng.integers(20, 50)), windows=3)
        else:
            layout = random_pretraining_layout(rng, batch=2, windows=4)
        plan = SplitPlan.from_layout(layout, chunk)
        q, k, v = attention_inputs(layout, seed=index)
        weights = torch.randn(q.shape, dtype=q.dtype, generator=torch.Generator().manual_seed(50 + index))
        gradients = {}
        outputs = {}
        for name in ("dense", "split"):
            for tensor in (q, k, v):
                tensor.grad = None
            out = dense_reference(q, k, v, layout) if name == "dense" else split_attention(q, k, v, plan, kernel)
            (out * weights).sum().backward()
            outputs[name] = out.detach()
            gradients[name] = [tensor.grad.clone() for tensor in (q, k, v)]
        assert (outputs["split"] - outputs["dense"]).abs().max().item() <= 1e-12
        for split_grad, dense_grad in zip(gradients["split"], gradients["dense"], strict=True):
            scale = dense_grad.abs().max().item()
            assert (split_grad - dense_grad).abs().max().item() <= 1e-10 * max(scale, 1e-12)


def test_split_attention_fp32_and_bf16_inputs():
    rng = np.random.default_rng(3)
    layout = random_pretraining_layout(rng, batch=2, windows=4)
    plan = SplitPlan.from_layout(layout, 16)
    q, k, v = attention_inputs(layout, seed=1, dtype=torch.float32)
    dense = dense_reference(q, k, v, layout)
    assert (split_attention(q, k, v, plan, "cpu") - dense).abs().max().item() <= 1e-5
    q16, k16, v16 = (t.detach().bfloat16() for t in (q, k, v))
    out = split_attention(q16, k16, v16, plan, "cpu")
    assert out.dtype == torch.bfloat16
    assert (out.float() - dense).abs().max().item() <= 5e-2


def test_absent_windows_get_their_own_level_only():
    """An absent window's codes see only their own level block: its output is the level part alone."""
    rng = np.random.default_rng(4)
    layout = random_pair_layout(rng, batch=2, raw_length=30, windows=3)
    while not bool((layout.ctx_end == ABSENT).any()):
        layout = random_pair_layout(rng, batch=2, raw_length=30, windows=3)
    plan = SplitPlan.from_layout(layout, 8)
    q, k, v = attention_inputs(layout, seed=2)
    out = split_attention(q, k, v, plan, "cpu")
    assert torch.isfinite(out).all()
    assert (out - dense_reference(q, k, v, layout)).abs().max().item() <= 1e-12


def test_doc_starts():
    docs = torch.tensor([[0, 0, 1, 1, 1, 2], [PAD_DOC, 5, 5, PAD_DOC, 6, 6]])
    assert doc_starts(docs).tolist() == [[0, 0, 2, 2, 2, 5], [0, 1, 1, 0, 4, 4]]


def test_plan_key_ranges_cover_every_allowed_key():
    """Every key the mask allows lies inside its chunk's key range (so no allowed pair is dropped)."""
    rng = np.random.default_rng(5)
    for index in range(10):
        layout = random_pretraining_layout(rng, 2, 4) if index % 2 else random_pair_layout(rng, 2, 40, 3)
        plan = SplitPlan.from_layout(layout, int(rng.integers(1, 40)))
        dense = layout.dense_mask()[:, 0]
        raw = layout.raw_length
        for first, end, low, high in plan.raw_chunks:
            allowed = dense[:, first:end, :raw].nonzero()[:, 2]
            assert allowed.numel() == 0 or (int(allowed.min()) >= low and int(allowed.max()) < high)
        for first, end, low, high in plan.code_chunks:
            rows = slice(raw + first * plan.code_length, raw + end * plan.code_length)
            allowed = dense[:, rows, :raw].nonzero()[:, 2]
            assert allowed.numel() == 0 or (int(allowed.min()) >= low and int(allowed.max()) < high)


# --- in the model: split == FlexAttention == dense --------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["baseline", "centres"])
def test_model_split_equals_flex_outputs(vqvae, variant):  # noqa: F811
    model = make_model(vqvae, positions=variant)
    for index, layout in enumerate(layouts(seed=20, count=6, variant=variant)):
        raw, codes = make_inputs(vqvae, layout, seed=index)
        plan = SplitPlan.from_layout(layout, 9)
        with torch.no_grad():
            flex = model(raw, codes, layout, attention="flex")
            split = model(raw, codes, layout, attention="split", split_plan=plan, split_kernel="cpu")
        assert (split - flex).abs().max().item() <= FP64_OUTPUT_ATOL


@pytest.mark.parametrize("checkpointing", ["off", "selective", "full"])
def test_model_split_equals_flex_gradients(vqvae, monkeypatch, checkpointing):  # noqa: F811
    import models.common

    monkeypatch.setattr(models.common, "_flex_attention", flex_with_cpu_backward)
    model = make_model(vqvae, positions="centres")
    for index, layout in enumerate(layouts(seed=21, count=4, variant="centres")):
        raw, codes = make_inputs(vqvae, layout, seed=index)
        targets = torch.randint(0, CODEBOOK, (layout.batch, layout.windows, TOTAL),
                                generator=torch.Generator().manual_seed(200 + index))
        present = (layout.ctx_end != ABSENT)[:, :, None].expand_as(targets)
        gradients = {}
        for attention in ("flex", "split"):
            model.zero_grad(set_to_none=True)
            code_inputs = codes.clone().requires_grad_(True)
            options = {"checkpointing": checkpointing} if attention == "split" else {}
            logits = model(raw, code_inputs, layout, attention=attention, **options)
            torch.nn.functional.cross_entropy(logits[present], targets[present]).backward()
            gradients[attention] = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
            gradients[attention]["code_inputs"] = code_inputs.grad.clone()
        assert gradients["flex"].keys() == gradients["split"].keys()
        assert CONTEXT_EMBEDDING in gradients["split"]
        for name, flex in gradients["flex"].items():
            scale = flex.abs().max().item()
            difference = (gradients["split"][name] - flex).abs().max().item()
            assert difference <= FP64_GRAD_RTOL * max(scale, 1e-12), f"{name}: {difference} vs {scale}"


@pytest.mark.parametrize("attention", ["dense", "flex"])
@pytest.mark.parametrize("checkpointing", ["selective", "full"])
def test_checkpointing_changes_nothing(vqvae, monkeypatch, attention, checkpointing):  # noqa: F811
    """Recomputing activations gives the same outputs and gradients as keeping them, with dropout on (its masks are
    replayed in the recomputation)."""
    import models.common

    monkeypatch.setattr(models.common, "_flex_attention", flex_with_cpu_backward)
    model = make_model(vqvae, dropout=0.2).train()
    layout = next(iter(layouts(seed=22, count=1)))
    raw, codes = make_inputs(vqvae, layout, seed=0)
    results = {}
    for mode in ("off", checkpointing):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(5)
        logits = model(raw, codes, layout, attention=attention, checkpointing=mode)
        logits.float().pow(2).mean().backward()
        results[mode] = (logits.detach(), {n: p.grad.clone() for n, p in model.named_parameters()})
    assert torch.equal(results["off"][0], results[checkpointing][0])
    for name, grad in results["off"][1].items():
        assert torch.allclose(results[checkpointing][1][name], grad, rtol=1e-10, atol=1e-12), name


# --- edge layouts (format v3 r_0 in the previous doc, 1-token docs, padding, absent windows) ---------------------


def edge_layout(kind: str, rng):
    batch = 3
    if kind == "v3_prev_doc":  # r_0 in the previous doc, then a new doc starting at r_1 (2k piece at a true start)
        W = 4
        docs = torch.zeros(batch, W * WINDOW, dtype=torch.long)
        for b in range(batch):
            d = np.zeros(W * WINDOW, dtype=np.int64)
            d[1:] = 1
            cut = int(rng.integers(2, W * WINDOW))
            d[cut:] += 1
            docs[b] = torch.from_numpy(d) + 5 * b
        return pretraining_layout(docs, LEVELS, WINDOW, "centres")
    if kind == "single_token_docs":  # many 1-token docs, docs at every window start
        W = 3
        d = torch.arange(W * WINDOW).expand(batch, -1).clone()
        return pretraining_layout(d, LEVELS, WINDOW)
    if kind == "pad_middle":  # padding between pairs, windows reading the last raw before padding
        S, W = 40, 4
        raw_doc = torch.full((batch, S), PAD_DOC)
        ctx = torch.full((batch, W), ABSENT)
        for b in range(batch):
            raw_doc[b, 0:10] = 1
            raw_doc[b, 15:30] = 2
            ctx[b, 0] = 9
            ctx[b, 1] = 29
            if b == 1:
                ctx[b, 2] = 15
        return build_layout(raw_doc, ctx, LEVELS, WINDOW)
    if kind == "all_absent_row":
        S, W = 24, 3
        raw_doc = torch.zeros(batch, S, dtype=torch.long)
        ctx = torch.full((batch, W), ABSENT)
        ctx[0, 0] = 5
        return build_layout(raw_doc, ctx, LEVELS, WINDOW)
    raise ValueError(kind)


@pytest.mark.parametrize("kind", ["v3_prev_doc", "single_token_docs", "pad_middle", "all_absent_row"])
@pytest.mark.parametrize("kernel", ["cpu", "math"])
@pytest.mark.parametrize("chunk", [1, 5, 33, 4096])
def test_split_equals_dense_on_edge_layouts(kind, kernel, chunk):
    rng = np.random.default_rng(len(kind) * 7919 + chunk)
    layout = edge_layout(kind, rng)
    plan = SplitPlan.from_layout(layout, chunk)
    g = torch.Generator().manual_seed(1)
    shape = (layout.batch, 3, layout.length, 16)
    q, k, v = (torch.randn(shape, generator=g, dtype=torch.float64).requires_grad_(True) for _ in range(3))
    w = torch.randn(shape, generator=g, dtype=torch.float64)
    outs, grads = {}, {}
    for name in ("dense", "split"):
        for t in (q, k, v):
            t.grad = None
        if name == "dense":
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=layout.dense_mask())
        else:
            out = split_attention(q, k, v, plan, kernel)
        (out * w).sum().backward()
        outs[name] = out.detach()
        grads[name] = [t.grad.clone() for t in (q, k, v)]
    assert torch.isfinite(outs["split"]).all()
    assert (outs["split"] - outs["dense"]).abs().max() < 1e-11
    for a, b in zip(grads["split"], grads["dense"], strict=True):
        assert torch.isfinite(a).all()
        assert (a - b).abs().max() <= 1e-10 * max(b.abs().max().item(), 1e-12)


def test_dead_rows_with_large_scores_do_not_poison_gradients():
    """An absent window's raw part is dropped; its backward runs with the merged lse (= the level lse). If the raw
    scores are much larger than the level scores, P = exp(s - lse) overflows: inf * 0 = nan in dk/dv."""
    torch.manual_seed(0)
    S = 24
    raw_doc = torch.zeros(1, S, dtype=torch.long)
    ctx = torch.tensor([[5, ABSENT]])
    layout = build_layout(raw_doc, ctx, LEVELS, WINDOW)
    plan = SplitPlan.from_layout(layout, 4096)
    shape = (1, 1, layout.length, 8)
    q = torch.randn(shape, dtype=torch.float32)
    k = torch.randn(shape, dtype=torch.float32)
    v = torch.randn(shape, dtype=torch.float32)
    code0 = S + 1 * layout.code_length  # window 1 (absent)
    q[..., code0:, :] = 30.0  # absent window's queries
    k[..., :S, :] = 30.0      # raw keys: huge raw scores for them
    k[..., code0:, :] = -30.0  # own-level keys: tiny level scores
    for t in (q, k, v):
        t.requires_grad_(True)
    out = split_attention(q, k, v, plan, "math")
    out.sum().backward()
    assert all(torch.isfinite(t.grad).all() for t in (q, k, v))


# --- the CUDA kernel's calling contract, on CPU (torch's mem-efficient attention ops replaced by a stand-in) ---------


def _check_aligned(name, tensor, dims):
    """check_supported of torch's mem-efficient kernels (mem_eff_attention/kernel_backward.h): 16-byte aligned
    pointers and strides (strides of size-1 dimensions skipped, as the kernel does), strides to 8 elements (the BF16
    kernel's requirement) whatever the dtype here."""
    align = 8
    assert tensor.data_ptr() % 16 == 0, f"{name} pointer not aligned"
    for dim in dims:
        assert tensor.shape[dim] <= 1 or tensor.stride(dim) % align == 0, f"{name} stride {dim} not aligned"


def _check_bias(bias, q_t, k_t):
    batch, rows, heads, _ = q_t.shape
    assert bias.dim() == 4 and tuple(bias.shape) == (batch, heads, rows, k_t.shape[1])
    assert bias.dtype == q_t.dtype and bias.stride(3) == 1
    _check_aligned("bias", bias, (0, 1, 2))


def _fake_efficient_forward(q, k, v, bias, compute_lse, dropout_p=0.0, causal=False, *, scale=None):
    """torch's `_scaled_dot_product_efficient_attention` on CPU: the output is a [B, H, M, K] view of [B, M, H, K]
    memory and the log-sum-exp is FP32, padded to a multiple of 32 rows (the padding is garbage)."""
    from ncm_train.repo_attention import _math_forward

    assert compute_lse and dropout_p == 0.0 and not causal
    q_t, k_t, v_t = (t.transpose(1, 2) for t in (q, k, v))
    for name, tensor in (("q", q_t), ("k", k_t), ("v", v_t)):
        _check_aligned(name, tensor, (0, 1, 2))
    _check_bias(bias, q_t, k_t)
    out, lse, _ = _math_forward(q, k, v, bias, scale)
    batch, heads, rows, _ = q.shape
    memory = torch.empty(batch, rows, heads, v.shape[-1], dtype=q.dtype)
    memory.copy_(out.transpose(1, 2))
    padded = torch.full((batch, heads, -(-rows // 32) * 32), float("nan"), dtype=torch.float32)
    padded[..., :rows] = lse
    return memory.transpose(1, 2), padded, torch.zeros((), dtype=torch.long), torch.zeros((), dtype=torch.long)


def _fake_efficient_backward(dout, q, k, v, bias, out, lse, seed, offset, dropout_p, grad_input_mask, causal=False,
                             *, scale=None):
    """torch's `_scaled_dot_product_efficient_attention_backward` on CPU, reading its inputs the way the CUDA kernel
    does: q, k, v, dO, bias and the log-sum-exp by their strides, but the output with the row stride the kernel
    assumes (`o_strideM() = head_dim_value * num_heads`: [B, M, H, K] memory). A tensor laid out otherwise is read
    out of its storage (as_strided raises: on the GPU, an illegal memory access) or read wrong."""
    from ncm_train.repo_attention import _math_backward

    assert dropout_p == 0.0 and not causal and list(grad_input_mask) == [True, True, True, False]
    q_t, k_t, v_t, dout_t, out_t = (t.transpose(1, 2) for t in (q, k, v, dout, out))
    for name, tensor in (("q", q_t), ("k", k_t), ("v", v_t)):
        _check_aligned(name, tensor, (0, 1, 2))
    for name, tensor in (("out", out_t), ("grad_out", dout_t)):
        assert tensor.data_ptr() % 16 == 0, f"{name} pointer not aligned"
    _check_bias(bias, q_t, k_t)
    batch, rows, heads, width = out_t.shape
    assert lse.dtype == torch.float32 and lse.dim() == 3 and lse.shape[:2] == (batch, heads)
    assert lse.shape[2] >= -(-rows // 32) * 32 and lse.stride(2) == 1
    assert heads <= 1 or lse.stride(1) % 8 == 0, "LSE is not correctly aligned (strideH)"
    assert batch <= 1 or lse.stride(0) % 8 == 0, "LSE is not correctly aligned (strideB)"
    out_read = torch.as_strided(out, (batch, rows, heads, width), (out_t.stride(0), heads * width, out_t.stride(2), 1),
                                out.storage_offset())
    lse_read = torch.as_strided(lse, (batch, heads, rows), (lse.stride(0), lse.stride(1), 1), lse.storage_offset())
    dq, dk, dv = _math_backward(dout, q, k, v, out_read.transpose(1, 2), lse_read, bias, scale, None)
    grads = [torch.empty(t.shape[0], t.shape[2], t.shape[1], t.shape[3], dtype=t.dtype) for t in (q, k, v)]
    for grad, value in zip(grads, (dq, dk, dv), strict=True):
        grad.copy_(value.transpose(1, 2))
    return grads[0].transpose(1, 2), grads[1].transpose(1, 2), grads[2].transpose(1, 2), torch.empty(0)


@pytest.mark.parametrize("chunk", [5, 33, 64, 4096])
def test_cuda_kernel_calls_keep_the_efficient_attention_contract(monkeypatch, chunk):
    """The `cuda` kernel's calls, with the mem-efficient ops replaced by CPU stand-ins that check their inputs like the
    CUDA kernel and read them with its strides, give the math kernel's outputs and gradients (FP32): the output
    passed to the backward must be in [B, M, H, K] memory, the layout the forward returns it in."""
    monkeypatch.setattr(torch.ops.aten, "_scaled_dot_product_efficient_attention", _fake_efficient_forward)
    monkeypatch.setattr(torch.ops.aten, "_scaled_dot_product_efficient_attention_backward", _fake_efficient_backward)
    rng = np.random.default_rng(chunk)
    for index in range(4):
        if index % 2:
            layout = random_pair_layout(rng, batch=2, raw_length=int(rng.integers(20, 50)), windows=3)
        else:
            layout = random_pretraining_layout(rng, batch=2, windows=4)
        plan = SplitPlan.from_layout(layout, chunk)
        q, k, v = attention_inputs(layout, heads=3, dim=16, seed=index, dtype=torch.float32)
        weights = torch.randn(q.shape, generator=torch.Generator().manual_seed(70 + index))
        results = {}
        for kernel in ("math", "cuda"):
            for tensor in (q, k, v):
                tensor.grad = None
            out = split_attention(q, k, v, plan, kernel)
            (out * weights).sum().backward()
            results[kernel] = (out.detach(), [tensor.grad.clone() for tensor in (q, k, v)])
        assert (results["cuda"][0] - results["math"][0]).abs().max().item() <= 1e-5
        for cuda_grad, math_grad in zip(results["cuda"][1], results["math"][1], strict=True):
            assert torch.isfinite(cuda_grad).all()
            assert (cuda_grad - math_grad).abs().max().item() <= 1e-4 * max(math_grad.abs().max().item(), 1e-6)
