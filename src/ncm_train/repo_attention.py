"""The FlexAttention fallback of the ncm-repo generator (design section 7): the layout's attention split in two parts
that need no FlexAttention and no dense N^2 mask, merged by log-sum-exp.

1. **Raw keys.** Every query (raw or code) against the raw stream: a raw position sees the earlier raw positions of its
   document, a code of window w the raw positions <= ctx_end_w of its window's document. Queries are cut into chunks
   (`chunk` raw rows, or as many whole windows' code blocks as fit in `chunk` rows); a chunk needs only the raw keys
   from the earliest document start of its rows to its last limit, so each chunk is one attention call over a key
   slice with a small mask made from the layout's tables (per window for code rows, never per code).
2. **Own level.** Each code against the codes of its own (window, level) block: per level one call with every
   window's block of that level as a batch row (upstream's level attention), no mask.

A code's attention is the softmax over the union of its two key sets; with each part's output o_i and log-sum-exp l_i,
    l = logaddexp(l_raw, l_level),  o = exp(l_raw - l) o_raw + exp(l_level - l) o_level.
The backward is the one of FlashAttention-style ring attention: each part's kernel backward is called with the merged
output and the merged log-sum-exp, which gives that part's exact share of dq, dk, dv (P = exp(s - l), D = rowsum(dO o)).
An absent window's codes (ctx_end -1) have no raw keys: their raw part is left out (l_raw = -inf), and its backward
runs with l = +inf for those rows (P = 0: no share, whatever the raw scores).

The masks are additive biases made once per batch and kept by the plan (every layer and the backward reuse them): a
raw chunk's [batch, 1, rows, keys]; a code chunk's per window [batch, 1, windows, keys], spread over the window's
codes by a stride-0 expand when the chunk is one window (the usual case: `chunk` >= the codes of a window).

Kernels (`kernel`):
    cpu    torch's CPU flash attention op with its log-sum-exp (`_scaled_dot_product_flash_attention_for_cpu`) and its
           backward: the tests compare this path with FlexAttention and the dense reference
    cuda   torch's memory-efficient attention op with an additive bias and its log-sum-exp
           (`_scaled_dot_product_efficient_attention`) and its backward. NOT run on CPU: the first GPU test checks it
           against FlexAttention (`ncm-train m3-bench --check-grads`); the tests check its calls on CPU against
           stand-ins that read the inputs like the CUDA kernel
    math   the same two functions written out in plain tensor ops (any device; the reference the tests also use)
    auto   cuda on CUDA, cpu on the CPU, math elsewhere (MPS)

The plan (chunk bounds as Python ints) is made from the layout once per batch, outside compiled code
(`SplitPlan.from_layout`); the attention call itself is excluded from torch.compile (`torch.compiler.disable`), so a
compiled model compiles everything around it."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from ncm_train.repo_layout import PAD_DOC, RepoLayout

KERNELS = ("auto", "cpu", "cuda", "math")
DEFAULT_SPLIT_CHUNK = 1024


@dataclass(eq=False)
class SplitPlan:
    """The chunks of one batch's split attention. `raw_chunks`: (first row, end row, first key, end key) of raw
    queries; `code_chunks`: (first window, end window, first key, end key) of whole windows' code blocks, the key range
    empty (end == first) when none of them is present. `levels`: (offset in the code block, length) per predicted
    level. The tables are the layout's, on its device; the biases are made on first use and kept (per dtype and
    alignment)."""

    raw_length: int
    windows: int
    code_length: int
    levels: tuple[tuple[int, int], ...]
    raw_chunks: tuple[tuple[int, int, int, int], ...]
    code_chunks: tuple[tuple[int, int, int, int], ...]
    raw_doc: torch.Tensor      # [batch, S]
    window_doc: torch.Tensor   # [batch, W]
    ctx_end: torch.Tensor      # [batch, W]
    _biases: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_layout(cls, layout: RepoLayout, chunk: int = DEFAULT_SPLIT_CHUNK) -> SplitPlan:
        """The plan of `layout` with chunks of about `chunk` query rows (one device-to-host copy of two small
        tables)."""
        if chunk < 1:
            raise ValueError(f"the split attention chunk must be positive, got {chunk}")
        raw_length, windows, code_length = layout.raw_length, layout.windows, layout.code_length
        raw_doc = layout.doc[:, :raw_length]
        starts = doc_starts(raw_doc).cpu()
        ctx_end = layout.ctx_end.cpu()
        raw_chunks = []
        for first in range(0, raw_length, chunk):
            end = min(first + chunk, raw_length)
            raw_chunks.append((first, end, int(starts[:, first:end].min()), end))
        per_chunk = max(1, chunk // code_length)
        present = ctx_end >= 0
        at_ctx_end = starts.gather(1, ctx_end.clamp(min=0))
        code_chunks = []
        for first in range(0, windows, per_chunk):
            end = min(first + per_chunk, windows)
            mine = present[:, first:end]
            if bool(mine.any()):
                low = int(at_ctx_end[:, first:end][mine].min())
                high = int(ctx_end[:, first:end][mine].max()) + 1
            else:
                low = high = 0
            code_chunks.append((first, end, low, high))
        offsets, levels = 0, []
        for length in layout.levels[1:]:
            levels.append((offsets, int(length)))
            offsets += int(length)
        return cls(raw_length, windows, code_length, tuple(levels), tuple(raw_chunks), tuple(code_chunks),
                   raw_doc, layout.window_doc, layout.ctx_end)

    def raw_mask(self, first: int, end: int, low: int, high: int) -> torch.Tensor:
        """[batch, rows, keys] bool: raw rows first..end-1 against raw keys low..high-1 (same document, key <= row)."""
        device = self.raw_doc.device
        rows = torch.arange(first, end, device=device)
        keys = torch.arange(low, high, device=device)
        same = self.raw_doc[:, None, low:high] == self.raw_doc[:, first:end, None]
        return same & (keys[None, None, :] <= rows[None, :, None])

    def code_mask(self, first: int, end: int, low: int, high: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Windows first..end-1 against raw keys low..high-1: ([batch, windows, keys] bool, [batch, windows] dead), the
        dead windows (absent: no raw key) with every key allowed, so a kernel never meets a fully masked row (their
        part is dropped afterwards)."""
        device = self.raw_doc.device
        keys = torch.arange(low, high, device=device)
        ends = self.ctx_end[:, first:end]
        same = self.raw_doc[:, None, low:high] == self.window_doc[:, first:end, None]
        mask = same & (keys[None, None, :] <= ends[:, :, None])
        dead = ~mask.any(dim=-1)
        return mask | dead[:, :, None], dead

    def raw_bias(self, index: int, dtype: torch.dtype, align: int = 1) -> torch.Tensor:
        """The additive mask of raw chunk `index`, [batch, 1, rows, keys] (kept)."""
        key = ("raw", index, dtype, align)
        if key not in self._biases:
            self._biases[key] = _bias(self.raw_mask(*self.raw_chunks[index]), dtype, align)
        return self._biases[key]

    def code_bias(self, index: int, dtype: torch.dtype, align: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        """The additive mask of code chunk `index` over its query rows, [batch, 1, rows, keys] (a stride-0 expand of the
        per-window mask when the chunk is one window), and its dead rows [batch, rows] (kept)."""
        key = ("code", index, dtype, align)
        if key not in self._biases:
            first, end, low, high = self.code_chunks[index]
            mask, dead = self.code_mask(first, end, low, high)
            batch, count, keys = mask.shape
            per_window = _bias(mask, dtype, align)                                  # [batch, 1, windows, keys]
            bias = per_window[:, :, :, None, :].expand(batch, 1, count, self.code_length, keys)
            bias = bias.reshape(batch, 1, count * self.code_length, keys) if count > 1 \
                else bias[:, :, 0]                                                   # one window: a stride-0 view
            if count > 1 and align > 1:  # the copy made by reshape: store it aligned again
                aligned = _bias(torch.ones(batch, bias.shape[2], keys, dtype=torch.bool, device=bias.device), dtype,
                                align)
                bias = aligned.copy_(bias)
            self._biases[key] = (bias, dead.repeat_interleave(self.code_length, dim=1))
        return self._biases[key]


def doc_starts(raw_doc: torch.Tensor) -> torch.Tensor:
    """[batch, S]: the index where each raw position's document run starts (0 for padding, which may see any earlier
    padding)."""
    raw_length = raw_doc.shape[1]
    index = torch.arange(raw_length, device=raw_doc.device).expand_as(raw_doc)
    boundary = torch.ones_like(raw_doc, dtype=torch.bool)
    boundary[:, 1:] = raw_doc[:, 1:] != raw_doc[:, :-1]
    starts = torch.cummax(torch.where(boundary, index, torch.zeros_like(index)), dim=1).values
    return torch.where(raw_doc == PAD_DOC, torch.zeros_like(starts), starts)


# --- kernels: forward (out, lse) and backward (dq, dk, dv) of one attention call with an optional additive bias ------


def _lse_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


def _bias(mask: torch.Tensor, dtype: torch.dtype, align: int = 1) -> torch.Tensor:
    """An additive mask ([batch, 1, rows, keys], 0 / -inf) from a boolean [batch, rows, keys]; with `align` > 1 its last
    dimension is stored padded to a multiple of `align` (the CUDA kernel's alignment) and sliced back."""
    batch, rows, keys = mask.shape
    padded = -(-keys // align) * align
    bias = torch.zeros(batch, 1, rows, padded, dtype=dtype, device=mask.device)[..., :keys]
    return bias.masked_fill_(~mask[:, None], float("-inf"))


def _cpu_forward(q, k, v, bias, scale):
    out, lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
        q, k, v, 0.0, False, attn_mask=bias, scale=scale)
    return out, lse, None


def _cpu_backward(dout, q, k, v, out, lse, bias, scale, state):
    del state
    return torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward(
        dout, q, k, v, out, lse.to(_lse_dtype(q.dtype)), 0.0, False, attn_mask=bias, scale=scale)


def _cuda_bias(q, k, bias):  # pragma: no cover - CUDA only
    """The CUDA kernel's bias, always given (its backward takes no missing bias): a zero bias (aligned) for the level
    calls, and every bias expanded over the heads (stride 0)."""
    batch, heads, rows, _ = q.shape
    if bias is None:
        bias = _bias(torch.ones(batch, rows, k.shape[2], dtype=torch.bool, device=q.device), q.dtype, align=16)
    return bias.expand(batch, heads, rows, k.shape[2])


def _cuda_forward(q, k, v, bias, scale):  # pragma: no cover - CUDA only, checked by the first GPU test
    out, lse, seed, offset = torch.ops.aten._scaled_dot_product_efficient_attention(
        q, k, v, _cuda_bias(q, k, bias), True, 0.0, False, scale=scale)
    rows = q.shape[2]
    return out, lse[..., :rows], (seed, offset, lse.shape[-1])


def _cuda_backward(dout, q, k, v, out, lse, bias, scale, state):  # pragma: no cover - CUDA only
    seed, offset, padded = state
    lse = lse.float()
    if padded > lse.shape[-1]:
        lse = torch.nn.functional.pad(lse, (0, padded - lse.shape[-1]), value=float("inf"))
    # the kernel reads `out` with a row stride of heads * dim, whatever its strides (kernel_backward.h o_strideM()):
    # it must be in [B, M, H, K] memory, as the forward returns it. The merged output is [B, H, M, K] memory.
    out = out.transpose(1, 2).contiguous().transpose(1, 2)
    grads = torch.ops.aten._scaled_dot_product_efficient_attention_backward(
        dout.contiguous(), q, k, v, _cuda_bias(q, k, bias), out, lse.contiguous(), seed, offset, 0.0,
        [True, True, True, False], False, scale=scale)
    return grads[0], grads[1], grads[2]


def _math_scores(q, k, bias, scale):
    compute = _lse_dtype(q.dtype)
    scores = (q.to(compute) @ k.to(compute).transpose(-1, -2)) * scale
    if bias is not None:
        scores = scores + bias.to(compute)
    return scores


def _math_forward(q, k, v, bias, scale):
    scores = _math_scores(q, k, bias, scale)
    lse = torch.logsumexp(scores, dim=-1)
    out = torch.exp(scores - lse[..., None]) @ v.to(scores.dtype)
    return out.to(q.dtype), lse, None


def _math_backward(dout, q, k, v, out, lse, bias, scale, state):
    del state
    scores = _math_scores(q, k, bias, scale)
    compute = scores.dtype
    probs = torch.exp(scores - lse.to(compute)[..., None])
    dout_c = dout.to(compute)
    dv = probs.transpose(-1, -2) @ dout_c
    dprobs = dout_c @ v.to(compute).transpose(-1, -2)
    delta = (dout_c * out.to(compute)).sum(dim=-1, keepdim=True)
    dscores = probs * (dprobs - delta)
    dq = (dscores @ k.to(compute)) * scale
    dk = (dscores.transpose(-1, -2) @ q.to(compute)) * scale
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)


_KERNELS = {
    "cpu": (_cpu_forward, _cpu_backward),
    "cuda": (_cuda_forward, _cuda_backward),
    "math": (_math_forward, _math_backward),
}
_ALIGN = {"cpu": 1, "cuda": 16, "math": 1}


def pick_kernel(kernel: str, device: torch.device) -> str:
    if kernel not in KERNELS:
        raise ValueError(f"the split attention kernel must be one of {KERNELS}, got {kernel!r}")
    if kernel != "auto":
        return kernel
    return {"cuda": "cuda", "cpu": "cpu"}.get(device.type, "math")


# --- the split attention ---------------------------------------------------------------------------------------------


def _level_rows(tensor: torch.Tensor, plan: SplitPlan, offset: int, length: int) -> torch.Tensor:
    """The codes of one level of every window, [batch * W, heads, length, dim], from [batch, heads, N, dim]."""
    batch, heads, _, dim = tensor.shape
    codes = tensor[:, :, plan.raw_length:].reshape(batch, heads, plan.windows, plan.code_length, dim)
    part = codes[:, :, :, offset:offset + length]
    return part.permute(0, 2, 1, 3, 4).reshape(batch * plan.windows, heads, length, dim).contiguous()


def _level_lse_rows(lse: torch.Tensor, plan: SplitPlan, offset: int, length: int) -> torch.Tensor:
    batch, heads, _ = lse.shape
    codes = lse[:, :, plan.raw_length:].reshape(batch, heads, plan.windows, plan.code_length)
    part = codes[:, :, :, offset:offset + length]
    return part.permute(0, 2, 1, 3).reshape(batch * plan.windows, heads, length).contiguous()


def _put_level(target: torch.Tensor, values: torch.Tensor, plan: SplitPlan, offset: int, length: int) -> None:
    """Write a level's rows ([batch * W, heads, length, ...]) back into [batch, heads, W, code_length, ...]."""
    batch = target.shape[0]
    shaped = values.reshape(batch, plan.windows, *values.shape[1:])
    shaped = shaped.permute(0, 2, 1, 3, *range(4, shaped.dim())) if shaped.dim() > 4 else shaped.permute(0, 2, 1, 3)
    target[:, :, :, offset:offset + length] = shaped


def _code_rows(first: int, end: int, plan: SplitPlan) -> slice:
    return slice(plan.raw_length + first * plan.code_length, plan.raw_length + end * plan.code_length)


def split_forward(q, k, v, plan: SplitPlan, kernel: str):
    """Output [batch, heads, N, dim] (q's dtype) and log-sum-exp [batch, heads, N] of the split attention, plus the
    kernel states the backward needs (the CUDA kernel's random-number state)."""
    forward, align = _KERNELS[kernel][0], _ALIGN[kernel]
    batch, heads, length, dim = q.shape
    scale = 1.0 / math.sqrt(dim)
    lse_dtype = _lse_dtype(q.dtype)
    out_raw = q.new_zeros(batch, heads, length, dim)
    lse_raw = torch.full((batch, heads, length), float("-inf"), dtype=lse_dtype, device=q.device)
    states = {"raw": [], "code": [], "level": []}
    for index, (first, end, low, high) in enumerate(plan.raw_chunks):
        out, lse, state = forward(q[:, :, first:end].contiguous(), k[:, :, low:high].contiguous(),
                                  v[:, :, low:high].contiguous(), plan.raw_bias(index, q.dtype, align), scale)
        out_raw[:, :, first:end] = out
        lse_raw[:, :, first:end] = lse.to(lse_dtype)
        states["raw"].append(state)
    for index, (first, end, low, high) in enumerate(plan.code_chunks):
        if high <= low:
            states["code"].append(None)
            continue
        rows = _code_rows(first, end, plan)
        bias, dead = plan.code_bias(index, q.dtype, align)
        out, lse, state = forward(q[:, :, rows].contiguous(), k[:, :, low:high].contiguous(),
                                  v[:, :, low:high].contiguous(), bias, scale)
        dead_rows = dead[:, None]
        out_raw[:, :, rows] = out.masked_fill(dead_rows[..., None], 0.0)
        lse_raw[:, :, rows] = lse.to(lse_dtype).masked_fill(dead_rows, float("-inf"))
        states["code"].append(state)
    out_level = q.new_zeros(batch, heads, plan.windows, plan.code_length, dim)
    lse_level = torch.empty(batch, heads, plan.windows, plan.code_length, dtype=lse_dtype, device=q.device)
    for offset, size in plan.levels:
        out, lse, state = forward(_level_rows(q, plan, offset, size), _level_rows(k, plan, offset, size),
                                  _level_rows(v, plan, offset, size), None, scale)
        _put_level(out_level, out, plan, offset, size)
        _put_level(lse_level, lse.to(lse_dtype), plan, offset, size)
        states["level"].append(state)
    raw_part = lse_raw[:, :, plan.raw_length:]
    level_part = lse_level.reshape(batch, heads, -1)
    merged = torch.logaddexp(raw_part, level_part)
    weight_raw = torch.exp(raw_part - merged)[..., None]
    weight_level = torch.exp(level_part - merged)[..., None]
    codes = weight_raw * out_raw[:, :, plan.raw_length:].to(lse_dtype) \
        + weight_level * out_level.reshape(batch, heads, -1, dim).to(lse_dtype)
    out = torch.cat([out_raw[:, :, :plan.raw_length], codes.to(q.dtype)], dim=2)
    lse = torch.cat([lse_raw[:, :, :plan.raw_length], merged], dim=2)
    return out, lse, states


def split_backward(dout, q, k, v, out, lse, plan: SplitPlan, kernel: str, states):
    """dq, dk, dv of the split attention (module docstring), accumulated in FP32 (FP64 for FP64 inputs)."""
    backward, align = _KERNELS[kernel][1], _ALIGN[kernel]
    dim = q.shape[-1]
    scale = 1.0 / math.sqrt(dim)
    accumulate = _lse_dtype(q.dtype)
    dq = torch.zeros(q.shape, dtype=accumulate, device=q.device)
    dk = torch.zeros(k.shape, dtype=accumulate, device=k.device)
    dv = torch.zeros(v.shape, dtype=accumulate, device=v.device)
    for index, ((first, end, low, high), state) in enumerate(zip(plan.raw_chunks, states["raw"], strict=True)):
        gq, gk, gv = backward(dout[:, :, first:end].contiguous(), q[:, :, first:end].contiguous(),
                              k[:, :, low:high].contiguous(), v[:, :, low:high].contiguous(),
                              out[:, :, first:end].contiguous(), lse[:, :, first:end].contiguous(),
                              plan.raw_bias(index, q.dtype, align), scale, state)
        dq[:, :, first:end] += gq
        dk[:, :, low:high] += gk
        dv[:, :, low:high] += gv
    for index, ((first, end, low, high), state) in enumerate(zip(plan.code_chunks, states["code"], strict=True)):
        if high <= low:
            continue
        rows = _code_rows(first, end, plan)
        bias, dead = plan.code_bias(index, q.dtype, align)
        dead_rows = dead[:, None]
        # dead rows (absent windows) had no raw part: l = +inf gives them P = 0, so no share and no overflow
        chunk_lse = lse[:, :, rows].masked_fill(dead_rows, float("inf")).contiguous()
        gq, gk, gv = backward(dout[:, :, rows].masked_fill(dead_rows[..., None], 0.0).contiguous(),
                              q[:, :, rows].contiguous(), k[:, :, low:high].contiguous(),
                              v[:, :, low:high].contiguous(), out[:, :, rows].contiguous(), chunk_lse, bias, scale,
                              state)
        dq[:, :, rows] += gq.masked_fill(dead_rows[..., None], 0.0)
        dk[:, :, low:high] += gk
        dv[:, :, low:high] += gv
    batch, heads = q.shape[:2]
    shape = (batch, heads, plan.windows, plan.code_length, dim)
    dq_level = torch.zeros(shape, dtype=accumulate, device=q.device)
    dk_level = torch.zeros(shape, dtype=accumulate, device=q.device)
    dv_level = torch.zeros(shape, dtype=accumulate, device=q.device)
    for (offset, size), state in zip(plan.levels, states["level"], strict=True):
        gq, gk, gv = backward(_level_rows(dout, plan, offset, size), _level_rows(q, plan, offset, size),
                              _level_rows(k, plan, offset, size), _level_rows(v, plan, offset, size),
                              _level_rows(out, plan, offset, size), _level_lse_rows(lse, plan, offset, size),
                              None, scale, state)
        _put_level(dq_level, gq.to(accumulate), plan, offset, size)
        _put_level(dk_level, gk.to(accumulate), plan, offset, size)
        _put_level(dv_level, gv.to(accumulate), plan, offset, size)
    codes = slice(plan.raw_length, None)
    dq[:, :, codes] += dq_level.reshape(batch, heads, -1, dim)
    dk[:, :, codes] += dk_level.reshape(batch, heads, -1, dim)
    dv[:, :, codes] += dv_level.reshape(batch, heads, -1, dim)
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)


class _SplitAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, plan, kernel):
        out, lse, states = split_forward(q, k, v, plan, kernel)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.plan, ctx.kernel, ctx.states = plan, kernel, states
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = split_backward(dout, q, k, v, out, lse, ctx.plan, ctx.kernel, ctx.states)
        return dq, dk, dv, None, None


@torch.compiler.disable
def split_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, plan: SplitPlan,
                    kernel: str = "auto") -> torch.Tensor:
    """The layout's attention ([batch, heads, N, dim] each, keys and values already per query head) by the split
    path (module docstring). q, k and v take v's dtype, as upstream's FlexAttention call does."""
    if q.dtype != v.dtype:
        q, k = q.to(v.dtype), k.to(v.dtype)
    return _SplitAttention.apply(q, k, v, plan, pick_kernel(kernel, q.device))


def split_self_attention(attn: torch.nn.Module, x: torch.Tensor, rope_cos_sin, plan: SplitPlan,
                         kernel: str = "auto") -> torch.Tensor:
    """Upstream's `SelfAttention.forward` (models/common.py) for a whole sequence without a cache, with its attention
    call replaced by `split_attention`: the same projections, GQA repeat, QK norm, RoPE, output projection and
    residual dropout, in the same order."""
    from models.common import apply_rotary_emb

    batch, length, width = x.size()
    q, k, v = attn.c_attn(x).split([attn.n_embd, attn._kv_dim, attn._kv_dim], dim=2)
    head_dim = width // attn.n_head
    q = q.view(batch, length, attn.n_head, head_dim).transpose(1, 2)
    k = k.view(batch, length, attn.n_kv_head, head_dim).transpose(1, 2)
    v = v.view(batch, length, attn.n_kv_head, head_dim).transpose(1, 2)
    if attn.n_kv_head != attn.n_head:
        repeat = attn.n_head // attn.n_kv_head
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    if attn.use_qk_norm:
        q = attn.q_norm(q)
        k = attn.k_norm(k)
    if rope_cos_sin is not None:
        cos_full, sin_full = rope_cos_sin
        cos, sin = cos_full[0:length], sin_full[0:length]
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)
    y = split_attention(q, k, v, plan, kernel)
    y = y.transpose(1, 2).contiguous().view(batch, length, width)
    return attn.resid_dropout(attn.c_proj(y))
