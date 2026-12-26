"""The generator's training forward with its speed options: level-by-level attention (`train.level_attention`),
FlexAttention (`train.flex_attention`) and the cross-entropy in chunks of windows (`train.loss_chunk_windows`).

Upstream's `NextConceptTransformer.forward` runs the transformer and then every level's output head, and returns
the logits of all predicted levels at once, [batch, positions, codebook size]. `hidden_states` is that forward up to
the last layer norm (the input of the heads), and `head_logits` the head loop after it: `head_logits(model,
hidden_states(model, x))` is `model(x)`, the same operations in the same order (the tests compare them bit for
bit). Only the setups the trainer supports (`require_supported`: no context encoder, no level-0 queries) are
reproduced: the unconditional one (a one-token prefix) and continuation (a prompt of `prefix_len`
tokens as the prefix, the first level predicted from the prompt's last positions, upstream's `predict_level0`;
a short prompt's padding masked with `prefix_pad_mask`, as upstream's `forward` takes it).

`GeneratorForward` is the module the trainer runs (and compiles) instead of the model when an option is on; the
model's own forward (and with it evaluation, the export and upstream's scripts) is not touched.

`block_forward` and `attention_forward` follow upstream's `Block.forward` and `SelfAttention.forward`
(HazyResearch/ncm, models/common.py, MIT licence: see licenses/ncm-MIT.txt) for the training forward (no key/value
cache), with the attention call replaceable.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ncm_train.conditioning import require_supported

ATTENTIONS = ("default", "flex", "level")


@dataclass(frozen=True)
class LevelLayout:
    """Where the levels lie in the generator's sequence, for `level_attention`: the prefix is positions
    0 .. prefix - 1, predicted level k is positions segments[k] = (start, end); with `causal` (upstream's
    `block_causal`) a level also sees the levels before it, else (`block_diagonal`) only itself. Every position sees
    the prefix; the prefix sees only itself."""

    prefix: int
    segments: tuple[tuple[int, int], ...]
    causal: bool
    rotary: Callable  # upstream's `apply_rotary_emb`

    def dense_mask(self) -> torch.Tensor:
        """The mask this layout attends with, as upstream builds it: [1, 1, S, S] float, 0 allowed, -inf not."""
        size = self.segments[-1][1] if self.segments else self.prefix
        allowed = torch.zeros(size, size, dtype=torch.bool)
        allowed[: self.prefix, : self.prefix] = True
        for start, end in self.segments:
            allowed[start:end, : self.prefix] = True
            allowed[start:end, self.prefix if self.causal else start : end] = True
        return torch.where(allowed, 0.0, -torch.inf).reshape(1, 1, size, size)


def level_layout(model: torch.nn.Module) -> LevelLayout:
    """The `LevelLayout` of a generator, checked against the model's own attention mask (`attn_mask_for_masking`,
    which upstream's default path attends with): refused unless the two are the same mask exactly (e.g. upstream's
    autoregressive first level, which the trainer does not support anyway)."""
    from models.common import apply_rotary_emb

    prefix = int(model.prefix_len)
    segments, start = [], prefix
    for length in model.levels[model._lvl_first:]:
        segments.append((start, start + int(length)))
        start += int(length)
    pattern = getattr(model.config, "attn_pattern", "block_diagonal")
    layout = LevelLayout(prefix, tuple(segments), pattern == "block_causal", apply_rotary_emb)
    expected = model.attn_mask_for_masking.detach().to("cpu", torch.float32)
    if expected.shape != layout.dense_mask().shape or not torch.equal(layout.dense_mask(), expected):
        raise ValueError("train.level_attention: the model's attention mask is not the prefix-plus-levels pattern it "
                         "decomposes exactly")
    return layout


def level_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, dropout_p: float,
                    layout: LevelLayout, prefix_keep: torch.Tensor | None = None) -> torch.Tensor:
    """The masked attention of the default path (`F.scaled_dot_product_attention` with the dense mask), one segment
    at a time. The prefix attends to the prefix; level k's queries attend to the prefix and level k (with `causal`:
    to everything before the end of level k, a contiguous range), with no mask inside a segment: the softmax over a
    segment's keys is the softmax over the row's allowed keys, the masked ones having weight 0 in the dense path.
    The same dropout: each allowed attention weight is dropped with probability `dropout_p` and the kept ones scaled
    by 1 / (1 - dropout_p), as SDPA does to the whole row (the masked weights are 0 either way); only the random
    numbers differ. Shapes are fixed by the layout, so `torch.compile` traces the loop once.

    `prefix_keep` ([batch, 1, 1, prefix] bool, False at a short prompt's padding): the prefix keys every query may
    attend to, as the dense path's prefix-padding bias (upstream's `_prefix_pad_bias`) allows them."""
    prefix = layout.prefix
    key_prefix, value_prefix = k[:, :, :prefix], v[:, :, :prefix]

    def keep(width: int) -> torch.Tensor | None:
        """The key mask of a segment whose keys are the prefix and `width` positions after it (all kept)."""
        if prefix_keep is None:
            return None
        return F.pad(prefix_keep, (0, width), value=True)

    outputs = [F.scaled_dot_product_attention(q[:, :, :prefix], key_prefix, value_prefix, attn_mask=keep(0),
                                              dropout_p=dropout_p)]
    for start, end in layout.segments:
        if layout.causal:
            keys, values = k[:, :, :end], v[:, :, :end]
        else:
            keys = torch.cat([key_prefix, k[:, :, start:end]], dim=2)
            values = torch.cat([value_prefix, v[:, :, start:end]], dim=2)
        outputs.append(F.scaled_dot_product_attention(q[:, :, start:end], keys, values,
                                                      attn_mask=keep(keys.shape[2] - prefix), dropout_p=dropout_p))
    return torch.cat(outputs, dim=2)


def attention_forward(attention: torch.nn.Module, x: torch.Tensor, rope, rotary: Callable,
                      attend: Callable) -> torch.Tensor:
    """Upstream's `SelfAttention.forward` without a key/value cache, with `attend(q, k, v, dropout_p)` in place of
    its SDPA call (`dropout_p` is the module's dropout in training, 0 in eval mode, as upstream passes it)."""
    batch, length, width = x.size()
    q, k, v = attention.c_attn(x).split([attention.n_embd, attention._kv_dim, attention._kv_dim], dim=2)
    head = width // attention.n_head
    q = q.view(batch, length, attention.n_head, head).transpose(1, 2)
    k = k.view(batch, length, attention.n_kv_head, head).transpose(1, 2)
    v = v.view(batch, length, attention.n_kv_head, head).transpose(1, 2)
    if attention.n_kv_head != attention.n_head:
        repeat = attention.n_head // attention.n_kv_head
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    if attention.use_qk_norm:
        q = attention.q_norm(q)
        k = attention.k_norm(k)
    if rope is not None:
        cos, sin = rope[0][:length], rope[1][:length]
        q = rotary(q, cos, sin)
        k = rotary(k, cos, sin)
    y = attend(q, k, v, attention.dropout if attention.training else 0)
    y = y.transpose(1, 2).contiguous().view(batch, length, width)
    return attention.resid_dropout(attention.c_proj(y))


def block_forward(block: torch.nn.Module, x: torch.Tensor, rope, rotary: Callable, attend: Callable) -> torch.Tensor:
    """Upstream's `Block.forward` without a key/value cache, its attention through `attention_forward`."""
    if block.parallel_block:
        normed = block.ln_1(x)
        a = attention_forward(block.attn, normed, rope, rotary, attend)
        m = block.mlp(normed)
        if block.normformer:
            a = block.ln_post_attn(a)
            m = block.ln_post_mlp(m)
        return x + block._ls_scale(a, 1) + block._ls_scale(m, 2)
    a = attention_forward(block.attn, block.ln_1(x), rope, rotary, attend)
    if block.normformer:
        a = block.ln_post_attn(a)
    x = x + block._ls_scale(a, 1)
    m = block.mlp(block.ln_2(x))
    if block.normformer:
        m = block.ln_post_mlp(m)
    return x + block._ls_scale(m, 2)


def hidden_states(model: torch.nn.Module, x: torch.Tensor, block_mask=None,
                  layout: LevelLayout | None = None, prefix_pad_mask: torch.Tensor | None = None) -> torch.Tensor:
    """The output of the generator's last layer norm at the predicted positions, [batch, positions, n_embd]:
    upstream's `forward` and `_run_stack` up to the heads. With `predict_level0` the first level's positions come
    first: the prompt's last positions, which upstream's `_level0_slice` reads (no prefix padding). With
    `block_mask` (a FlexAttention block mask of the same pattern, `flex_block_mask`) every block attends with
    FlexAttention, as upstream's `use_flex_attention` path does; with `layout` (`level_layout`) level by level
    (`level_attention`); otherwise with the dense mask through SDPA, as upstream's default path.

    `prefix_pad_mask` ([batch, prefix_len] bool, True at a short prompt's padding: `continuation.short_prompt_fraction`)
    as upstream's `forward(x, prefix_pad_mask=...)` takes it and its generation builds it: no position attends to
    the padding, and the first level is read from the prompt's last real positions (upstream's `_level0_slice`)."""
    prefix = model.prefix_len
    z_prefix = x[:, :prefix, :]
    x_target = x[:, prefix:, :]
    if model.use_post_upsample_conv:
        x_target = model._apply_post_upsample_convs_multi(x_target)
    prefix_emb = model.transformer.wte(z_prefix)
    h = model.transformer.wte(x_target)
    if not model.use_rope:
        prefix_emb = prefix_emb + model.wpe(model.wp_prefix)
        h = h + model.wpe(model.wp_1L)
    if model.config.use_level_encoding:
        h += model.transformer.wle(model.lvl_1L)
    h = torch.cat([prefix_emb, h], dim=1)
    rope = (model.rope_cos, model.rope_sin) if model.use_rope else None
    if prefix_pad_mask is not None and block_mask is not None:
        raise NotImplementedError("prefix padding (short prompts) is not supported with FlexAttention")
    if layout is not None:
        prefix_keep = None if prefix_pad_mask is None else ~prefix_pad_mask[:, None, None, :]

        def attend(q, k, v, dropout_p):
            return level_attention(q, k, v, dropout_p, layout, prefix_keep)

        for block in model.transformer.blocks:
            h = block_forward(block, h, rope, layout.rotary, attend)
    elif block_mask is not None:
        for block in model.transformer.blocks:
            h = block(h, rope_cos_sin=rope, block_mask=block_mask)
    else:
        attn_mask = model.attn_mask_for_masking
        if prefix_pad_mask is not None:
            attn_mask = attn_mask + model._prefix_pad_bias(prefix_pad_mask, h.shape[1], attn_mask.dtype, h.device)
        for block in model.transformer.blocks:
            h = block(h, attn_mask=attn_mask, rope_cos_sin=rope)
    h = model.transformer.ln_f(h)
    if model.predict_level0:
        if prefix_pad_mask is not None:
            return torch.cat([model._level0_slice(h, prefix_pad_mask), h[:, prefix:, :]], dim=1)
        first = int(model.levels[0])
        return torch.cat([h[:, prefix - first : prefix, :], h[:, prefix:, :]], dim=1)
    return h[:, prefix:, :]


def head_logits(model: torch.nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    """Upstream's head loop: every predicted level's positions through its head, padded to the largest codebook,
    concatenated: [batch, positions, codebook size]. With `predict_level0` the first level's head comes first."""
    logits, offset = [], 0
    if model.predict_level0:
        offset = int(model.levels[0])
        logits.append(model._pad_vocab(model.lm_head_l0(hidden[:, :offset, :])))
    for index, level in enumerate(model.levels[model._lvl_first:]):
        logits.append(model._pad_vocab(model.lm_heads[index](hidden[:, offset : offset + level, :])))
        offset += level
    return torch.cat(logits, dim=1)


def flex_block_mask(model: torch.nn.Module, device: torch.device):
    """Upstream's FlexAttention block mask of the model's attention pattern (`_get_flex_block_mask`: the prefix
    attends to itself, every predicted position to the prefix and to its own level, or with `block_causal` to its
    own and the coarser levels), made once, outside any compiled code."""
    return model._get_flex_block_mask(device)


def _cross_entropy_sum(model: torch.nn.Module, hidden: torch.Tensor, targets: torch.Tensor, autocast) -> torch.Tensor:
    """The cross-entropy of every position summed over the windows of `hidden`, [positions]: the heads under the
    trainer's autocast (as they run inside the model's forward), the cross-entropy in FP32 outside it (as
    `generator_loss` computes it)."""
    with autocast():
        logits = head_logits(model, hidden)
    batch, positions, vocab = logits.shape
    flat = F.cross_entropy(logits.float().reshape(-1, vocab), targets.reshape(-1), reduction="none")
    return flat.view(batch, positions).sum(dim=0)


def chunked_generator_loss(model: torch.nn.Module, hidden: torch.Tensor, targets: torch.Tensor,
                           weights: torch.Tensor, chunk_windows: int, autocast) -> tuple[torch.Tensor, torch.Tensor]:
    """`generator_loss(head_logits(model, hidden), targets, weights)` with the heads and the cross-entropy run
    `chunk_windows` windows at a time (`train.loss_chunk_windows`).

    Each chunk is a checkpoint (`torch.utils.checkpoint`, non-reentrant): its forward keeps only the chunk's
    per-position sums, its backward computes the chunk's logits again, so the logits of one chunk are alive at a
    time instead of those of the whole batch, in the forward and in the backward. The same math: the same heads
    under the same autocast, the cross-entropy in FP32, the mean over the windows (the chunks' sums added, then
    divided by the batch), the same position weights; only the order of the sums differs (FP32 rounding). The
    heads draw no random numbers, so the recomputation is exact and touches no random generator.
    Returns the loss and the batch-mean cross-entropy of every position (detached)."""
    if chunk_windows < 1:
        raise ValueError(f"chunk_windows must be at least 1, got {chunk_windows}")
    batch = hidden.shape[0]
    total = None
    for start in range(0, batch, chunk_windows):
        part = checkpoint(_cross_entropy_sum, model, hidden[start : start + chunk_windows],
                          targets[start : start + chunk_windows], autocast,
                          use_reentrant=False, preserve_rng_state=False)
        total = part if total is None else total + part
    per_position = total / batch
    return (per_position * weights.to(per_position.device)).sum(), per_position.detach()


class GeneratorForward(torch.nn.Module):
    """The trainer's forward of the generator with `attention` "level" (`train.level_attention`: level by level,
    `level_attention`) or "flex" (`train.flex_attention`: FlexAttention with upstream's block mask), and/or
    `return_hidden` (`train.loss_chunk_windows`: the hidden states, the heads run inside `chunked_generator_loss`).
    Holds the model as a submodule; adds no parameter or buffer of its own (the block mask and the layout are plain
    attributes, made here, outside any compiled code), so the model's state dict and checkpoints are unchanged."""

    def __init__(self, model: torch.nn.Module, device: torch.device, attention: str = "default",
                 return_hidden: bool = False, conditional: bool = False):
        super().__init__()
        if attention not in ATTENTIONS:
            raise ValueError(f"attention must be one of {ATTENTIONS}, got {attention!r}")
        # the unconditional setup, or with `conditional` (a continuation run) the continuation setup too
        require_supported(model, conditional=conditional)
        self.model = model
        self.attention = attention
        self.return_hidden = bool(return_hidden)
        self.block_mask = flex_block_mask(model, device) if attention == "flex" else None
        self.layout = level_layout(model) if attention == "level" else None

    def forward(self, x: torch.Tensor, prefix_pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        hidden = hidden_states(self.model, x, self.block_mask, self.layout, prefix_pad_mask)
        return hidden if self.return_hidden else head_logits(self.model, hidden)
