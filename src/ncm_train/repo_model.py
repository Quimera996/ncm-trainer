"""The M3 generator `ncm-repo`: one transformer over a token-causal raw stream plus the code blocks of every window of
the sequence (design: the M3 design notes, sections 2 and 5). Layout, mask and positions:
`ncm_train.repo_layout`.

The model is assembled from parts that upstream's own constructor builds (HazyResearch/ncm, `NextConceptTransformer`,
MIT licence: see licenses/ncm-MIT.txt), unchanged and under upstream's names, so its state dict reads like an upstream
generator's:
    ctx_wte            the context embedding: a trainable [vocab, n_embd] table for the raw stream, initialised from
                       the compressor's token embedding through the input projection (upstream `ctx_encoder` with
                       `init_from_vqvae` and no layers)
    transformer.wte    the input projection of the codes' cumulative reconstructions (compressor width -> n_embd)
    transformer.wle    the level encoding of the predicted levels
    transformer.blocks upstream `Block`s (`SelfAttention` with QK norm, RoPE, GELU MLP)
    transformer.ln_f   the last layer norm
    lm_head_l0         level 0's head, read at r_ctx_end (upstream `predict_level0`)
    lm_heads           the heads of levels 1 .. K-1, tied to the frozen codebooks with a learned scale
Upstream's forward, masks and generation are not used: upstream `generate.py` cannot run this model.

Only the attention pattern and the positions are ours: every block runs with the layout's mask (FlexAttention, the
dense reference through SDPA, or the split fallback of `repo_attention`) and RoPE at the layout's positions. Training
may recompute activations in the backward (`checkpointing`: full blocks, or only the MLP half of each block).
"""

from __future__ import annotations

import copy
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.utils.checkpoint import checkpoint

from ncm_train.repo_attention import DEFAULT_SPLIT_CHUNK, SplitPlan, split_self_attention
from ncm_train.repo_layout import DEFAULT_FLEX_BLOCK, POSITION_VARIANTS, RepoLayout
from ncm_train.runtime import no_autocast
from ncm_train.upstream import build_generator, level_lengths

ARCH = "ncm-repo"
ATTENTIONS = ("flex", "dense", "split")
# off: keep every activation; selective: recompute each block's MLP half (layer norm, fc, GELU, projection) in the
# backward, keep the attention's; full: recompute each whole block from its input
CHECKPOINTING = ("off", "selective", "full")
CONTEXT_EMBEDDING = "ctx_wte.weight"

# The ncm-repo model block: required keys, keys with defaults, upstream options passed through as given.
REQUIRED = ("n_layer", "n_head", "n_embd", "vocab_size")
DEFAULTS = {
    "arch": ARCH,
    "positions": "baseline",       # code positions: baseline (ctx_end + 1 + i) or centres; the A/B decides
    "bias": True,
    "dropout": 0.0,                # residual and MLP dropout (upstream's `dropout`); pretraining runs without
    "attention_dropout": 0.0,      # dropout of the attention weights: dense attention only (FlexAttention has none)
    "rope_base": 100000,
    "use_qk_norm": True,
    "tie_heads_to_codebook": True,
    "tie_heads_learn_scale": True,
    "flex_block_size": DEFAULT_FLEX_BLOCK,
}
PASSTHROUGH = ("n_kv_heads", "mlp_ratio")
# Upstream settings this architecture fixes. A model block may repeat them, with these values only.
FIXED = {
    "prefix_len": 1,               # upstream's prefix is not used; 1 is the least its constructor accepts
    "predict_level0": True,        # level 0 from the hidden state at r_ctx_end
    "use_rope": True,
    "use_level_encoding": True,
    "use_positional_encoding": True,
    "attn_pattern": "block_diagonal",
    "raw_token_prefix": True,
    "contextual_prefix": False,
    "query_level0": False,
    "use_flex_attention": False,   # our layout's mask, not upstream's
    "ctx_encoder": {"enabled": True, "n_layer": 0, "init_from_vqvae": True},
}


def complete_model_block(block) -> DictConfig:
    """The ncm-repo model block with its defaults filled in, checked: required keys present, no unknown keys, fixed
    upstream settings at their values, a known position variant, a positive FlexAttention block size."""
    given = OmegaConf.to_container(block, resolve=True) if isinstance(block, DictConfig) else copy.deepcopy(dict(block))
    if given.get("arch", ARCH) != ARCH:
        raise ValueError(f"model.arch must be {ARCH!r} for this model, got {given.get('arch')!r}")
    missing = [key for key in REQUIRED if key not in given]
    if missing:
        raise ValueError(f"the {ARCH} model block lacks {', '.join(missing)}")
    unknown = sorted(set(given) - set(REQUIRED) - set(DEFAULTS) - set(PASSTHROUGH) - set(FIXED))
    if unknown:
        raise ValueError(f"the {ARCH} model block does not take {', '.join(unknown)}")
    for key, value in FIXED.items():
        if key in given and given[key] != value:
            raise ValueError(f"{ARCH} fixes model.{key} to {value!r}, got {given[key]!r}")
    complete = {**DEFAULTS, **{key: value for key, value in given.items() if key not in FIXED}}
    if complete["positions"] not in POSITION_VARIANTS:
        raise ValueError(f"model.positions must be one of {POSITION_VARIANTS}, got {complete['positions']!r}")
    for key in ("dropout", "attention_dropout"):
        if not 0.0 <= float(complete[key]) < 1.0:
            raise ValueError(f"model.{key} must be in [0, 1), got {complete[key]}")
    if int(complete["flex_block_size"]) < 1:
        raise ValueError(f"model.flex_block_size must be positive, got {complete['flex_block_size']}")
    return OmegaConf.create(complete)


def upstream_model_block(block) -> DictConfig:
    """The upstream `NextConceptTransformer` config that builds this model's parts: the ncm-repo block plus the
    settings the architecture fixes (`FIXED`)."""
    complete = OmegaConf.to_container(complete_model_block(block), resolve=True)
    for ours in ("arch", "positions", "attention_dropout"):
        complete.pop(ours)
    return OmegaConf.create({**complete, **copy.deepcopy(FIXED)})


def load_model_block(path: str | Path) -> DictConfig:
    """The `model` block of a YAML file (configs/m3/model_*.yaml), completed and checked."""
    content = OmegaConf.load(path)
    if "model" not in content:
        raise ValueError(f"{path} has no model block")
    return complete_model_block(content.model)


class _PerSequenceRope:
    """RoPE cos or sin of positions that differ per sequence, [batch, 1, N, head_dim]. Upstream's `SelfAttention`
    slices its [N, head_dim] tables as `table[start:end]` on the position axis; this slices the same axis of the
    per-sequence table, so upstream's attention runs unchanged."""

    def __init__(self, table: torch.Tensor):
        self.table = table

    def __getitem__(self, index):
        return self.table[:, :, index]


class NcmRepoModel(torch.nn.Module):
    """The `ncm-repo` generator on a frozen compressor (`vqvae`, weights already loaded: the tied heads copy its
    codebooks and the context embedding is initialised from its token embedding at construction). The model is built
    on the CPU wherever the compressor is: move it with `.to(device)`. `config`: the ncm-repo model block
    (`complete_model_block`)."""

    def __init__(self, vqvae: torch.nn.Module, config):
        super().__init__()
        self.config = complete_model_block(config)
        levels = level_lengths(vqvae)
        if levels[0] != 1:
            raise ValueError(f"{ARCH} reads level 0 at r_ctx_end, so level 0 must have length 1, got levels {levels}")
        window = int(vqvae.context_length)
        if levels[-1] != window:
            raise ValueError(f"{ARCH} needs the finest level to hold one code per token: levels end at {levels[-1]}, "
                             f"the window is {window} tokens")
        # Upstream's constructor mixes the compressor's weights with its own new, CPU-made ones (the context
        # embedding's init_from_vqvae): it is built with the compressor on the CPU, which is then put back.
        # (A meta compressor, for counting parameters, stays where it is: meta tensors cannot move.)
        devices = {tensor.device for tensor in [*vqvae.parameters(), *vqvae.buffers()]}
        if len(devices) > 1:
            raise ValueError(f"The compressor is split across devices ({', '.join(sorted(map(str, devices)))}): "
                             f"put all of it on one device")
        vqvae_device = next(iter(devices), torch.device("cpu"))
        move = vqvae_device.type not in ("cpu", "meta")
        if move:
            vqvae.to("cpu")
        try:
            upstream = build_generator(vqvae, upstream_model_block(self.config))
        finally:
            if move:
                vqvae.to(vqvae_device)
        # A tuple keeps the frozen compressor out of the module tree and the state dict, as upstream does.
        self.vqvae_local = (vqvae,)
        self.levels = tuple(levels)
        self.window = window
        self.positions = str(self.config.positions)
        self.flex_block_size = int(self.config.flex_block_size)
        self.attention_dropout = float(self.config.attention_dropout)
        self.head_dim = int(self.config.n_embd) // int(self.config.n_head)
        self.rope_base = int(self.config.rope_base)
        self.max_vocab = int(upstream.max_vocab)
        self.ctx_wte = upstream.ctx_wte
        self.transformer = upstream.transformer
        self.lm_head_l0 = upstream.lm_head_l0
        self.lm_heads = upstream.lm_heads
        self.register_buffer("lvl_1L", upstream.lvl_1L.clone())
        # Upstream's `SelfAttention` drops attention weights with `self.dropout` (its config's `dropout`, which also
        # drives the residual and MLP dropout). Here the two are separate: the attention weights get
        # `attention_dropout`, so FlexAttention (no attention dropout) and the dense path compute the same thing.
        for block in self.transformer.blocks:
            block.attn.dropout = self.attention_dropout
            # what `_block_forward` assumes of upstream's `Block` (the ncm-repo block never turns these on)
            if block.parallel_block or block.normformer or block.use_layerscale or block.use_rezero:
                raise ValueError(f"{ARCH} runs upstream's plain pre-norm block only")

    @property
    def code_length(self) -> int:
        return sum(self.levels[1:])

    # --- forward -----------------------------------------------------------------------------------------------------

    def rope(self, positions: torch.Tensor):
        """RoPE tables for the layout's positions in upstream's form (`precompute_rope_cos_sin`, upstream's
        `SelfAttention` slices them): [N, head_dim] for positions shared by the batch, else per sequence."""
        from models.common import precompute_rope_cos_sin

        if positions.dim() == 1:
            return precompute_rope_cos_sin(positions, self.head_dim, self.rope_base)
        batch, length = positions.shape
        cos, sin = precompute_rope_cos_sin(positions.reshape(-1), self.head_dim, self.rope_base)
        return (_PerSequenceRope(cos.view(batch, 1, length, -1)), _PerSequenceRope(sin.view(batch, 1, length, -1)))

    def hidden_states(self, raw_tokens: torch.Tensor, code_inputs: torch.Tensor, layout: RepoLayout,
                      attention: str = "flex", block_mask=None, checkpointing: str = "off",
                      split_plan: SplitPlan | None = None, split_kernel: str = "auto") -> torch.Tensor:
        """The last layer norm's output at every predicted code: [batch, W, sum(levels), n_embd], level 0 (the
        hidden state at r_ctx_end) first, then the window's code block, in upstream's level order.

        raw_tokens  [batch, S] token ids of the raw stream (r_p = t_{p-1})
        code_inputs [batch, W, sum(levels[1:]), compressor width]: per window the cumulative reconstruction of the
                    levels before each predicted level, resized to its length (`code_inputs_from_codes`)
        attention   "flex" (FlexAttention with the layout's block mask, or `block_mask` when given: the layout's own
                    `layout.block_mask()`, made outside compiled code), "dense" (the dense reference mask, SDPA) or
                    "split" (the FlexAttention fallback of `repo_attention`, with `split_plan` when given: the
                    layout's `SplitPlan.from_layout`, made outside compiled code; `split_kernel` its kernel)
        checkpointing  "off", "selective" (each block's MLP half recomputed in the backward) or "full" (each block)

        Residual and MLP dropout (`dropout`) work with all; attention dropout (`attention_dropout`) only with
        "dense", so FlexAttention and the split path refuse to train with it."""
        if attention not in ATTENTIONS:
            raise ValueError(f"attention must be one of {ATTENTIONS}, got {attention!r}")
        if checkpointing not in CHECKPOINTING:
            raise ValueError(f"checkpointing must be one of {CHECKPOINTING}, got {checkpointing!r}")
        if attention in ("flex", "split") and self.training and self.attention_dropout > 0.0:
            raise ValueError(f"attention {attention} has no attention dropout: train with model.attention_dropout 0 "
                             f"or attention dense")
        batch, raw_length = raw_tokens.shape
        windows = layout.windows
        expected = (batch, windows, self.code_length)
        if raw_length != layout.raw_length or layout.batch != batch or tuple(code_inputs.shape[:3]) != expected:
            raise ValueError(f"inputs do not match the layout: raw {tuple(raw_tokens.shape)}, codes "
                             f"{tuple(code_inputs.shape)}; layout {layout.batch} x {layout.raw_length} raw, "
                             f"{windows} windows of {self.code_length} codes")
        if layout.levels != self.levels or layout.window != self.window or layout.variant != self.positions:
            raise ValueError(f"the layout was built for levels {list(layout.levels)}, window {layout.window}, "
                             f"positions {layout.variant}; the model has {list(self.levels)}, {self.window}, "
                             f"{self.positions}")
        raw = self.ctx_wte(raw_tokens)
        codes = self.transformer.wte(code_inputs) + self.transformer.wle(self.lvl_1L)
        x = torch.cat([raw, codes.reshape(batch, windows * self.code_length, -1)], dim=1)
        rope = self.rope(layout.positions)
        if attention == "flex":
            if block_mask is not None:
                layout.check_block_mask(block_mask)
            mask = block_mask if block_mask is not None else layout.block_mask(self.flex_block_size)
            if checkpointing == "off":
                for block in self.transformer.blocks:
                    x = block(x, rope_cos_sin=rope, block_mask=mask)
            else:
                x = self._run_blocks(x, checkpointing, lambda block, n: block.attn(n, None, rope_cos_sin=rope,
                                                                                    block_mask=mask))
        elif attention == "dense":
            mask = layout.dense_mask()
            if checkpointing == "off":
                for block in self.transformer.blocks:
                    x = block(x, attn_mask=mask, rope_cos_sin=rope)
            else:
                x = self._run_blocks(x, checkpointing, lambda block, n: block.attn(n, mask, rope_cos_sin=rope))
        else:
            plan = split_plan if split_plan is not None else SplitPlan.from_layout(layout, DEFAULT_SPLIT_CHUNK)
            if (plan.raw_length, plan.windows, plan.code_length) != (layout.raw_length, windows, self.code_length):
                raise ValueError("the split plan is for another layout: use SplitPlan.from_layout(layout)")
            x = self._run_blocks(x, checkpointing,
                                 lambda block, n: split_self_attention(block.attn, n, rope, plan, split_kernel))
        x = self.transformer.ln_f(x)
        width = x.shape[-1]
        at_ctx_end = layout.ctx_end.clamp(min=0)[:, :, None].expand(-1, -1, width)
        level0 = x[:, :raw_length].gather(1, at_ctx_end)                       # [batch, W, n_embd]
        code_hidden = x[:, raw_length:].reshape(batch, windows, self.code_length, width)
        return torch.cat([level0[:, :, None], code_hidden], dim=2)

    def _run_blocks(self, x: torch.Tensor, checkpointing: str, attend) -> torch.Tensor:
        """Every block as upstream's `Block.forward` computes it (`_block_forward`), `attend(block, normed input)`
        giving its attention output; "full" recomputes each block in the backward, "selective" its MLP half."""
        for block in self.transformer.blocks:
            step = partial(_block_forward, block, attend=attend, selective=checkpointing == "selective")
            if checkpointing == "full":
                x = checkpoint(step, x, use_reentrant=False)
            else:
                x = step(x)
        return x

    def _pad_vocab(self, logits: torch.Tensor) -> torch.Tensor:
        """Upstream's `_pad_vocab`: pad a head's logits to the largest codebook with the dtype's minimum."""
        pad = self.max_vocab - logits.shape[-1]
        return logits if pad == 0 else F.pad(logits, (0, pad), value=torch.finfo(logits.dtype).min)

    def head_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Every level's head on its positions of `hidden` ([..., sum(levels), n_embd]), padded to the largest
        codebook and concatenated: [..., sum(levels), max codebook], level 0 first (upstream's head loop)."""
        logits = [self._pad_vocab(self.lm_head_l0(hidden[..., :1, :]))]
        offset = 1
        for index, length in enumerate(self.levels[1:]):
            logits.append(self._pad_vocab(self.lm_heads[index](hidden[..., offset:offset + length, :])))
            offset += length
        return torch.cat(logits, dim=-2)

    def forward(self, raw_tokens: torch.Tensor, code_inputs: torch.Tensor, layout: RepoLayout,
                attention: str = "flex", block_mask=None, return_hidden: bool = False, checkpointing: str = "off",
                split_plan: SplitPlan | None = None, split_kernel: str = "auto") -> torch.Tensor:
        """Logits of every code of every window, [batch, W, sum(levels), max codebook] (`hidden_states` then
        `head_logits`); with `return_hidden` the hidden states, for a loss that runs the heads in chunks.
        Absent windows (ctx_end -1) get outputs too: leave them out of the loss."""
        hidden = self.hidden_states(raw_tokens, code_inputs, layout, attention, block_mask, checkpointing,
                                    split_plan, split_kernel)
        return hidden if return_hidden else self.head_logits(hidden)

    # --- context embedding -------------------------------------------------------------------------------------------

    @torch.no_grad()
    def init_context_from_compressor(self) -> None:
        """Set the context embedding to the compressor's token embedding through the input projection, as the
        constructor does (upstream `init_from_vqvae`). Call it again after anything that re-initialises the weights
        (e.g. `train.init: normal`) or loads another compressor."""
        source = self.vqvae_local[0].encoder.wte.weight
        projection = self.transformer.wte
        weights = source.to(device=projection.weight.device, dtype=projection.weight.dtype) @ projection.weight.t()
        if projection.bias is not None:
            weights = weights + projection.bias
        rows = min(weights.shape[0], self.ctx_wte.weight.shape[0])
        self.ctx_wte.weight[:rows].copy_(weights[:rows])


def _mlp_half(block: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    return block.mlp(block.ln_2(x))


def _block_forward(block: torch.nn.Module, x: torch.Tensor, attend, selective: bool = False) -> torch.Tensor:
    """Upstream's `Block.forward` (pre-norm, no parallel block, normformer, layer scale or ReZero: the constructor
    refuses those): x + attention(ln_1(x)), then x + mlp(ln_2(x)); with `selective` the MLP half is a checkpoint
    (recomputed in the backward, its dropout masks replayed)."""
    x = x + attend(block, block.ln_1(x))
    if selective:
        return x + checkpoint(_mlp_half, block, x, use_reentrant=False)
    return x + _mlp_half(block, x)


@torch.no_grad()
def code_inputs_from_codes(vqvae: torch.nn.Module, codes: torch.Tensor) -> torch.Tensor:
    """The code-block inputs of windows given their (conditioning) codes of all levels [batch, W, sum(levels)]:
    upstream's `idx_to_ncm_input` per window (the cumulative reconstruction of the levels before each predicted level,
    resized to its length), in FP32 outside autocast. Returns [batch, W, sum(levels[1:]), compressor width]."""
    batch, windows, total = codes.shape
    with no_autocast(codes.device.type):
        inputs = vqvae.vq.idx_to_ncm_input(codes.reshape(batch * windows, total))
    return inputs.float().reshape(batch, windows, inputs.shape[1], inputs.shape[2])


def build_repo_model(vqvae: torch.nn.Module, config) -> NcmRepoModel:
    """Build the ncm-repo generator on a compressor whose weights are loaded (see `NcmRepoModel`)."""
    return NcmRepoModel(vqvae, config)


def optimizer_groups(model: NcmRepoModel, weight_decay: float, decay_1d: bool = False) -> list[dict]:
    """AdamW parameter groups: matrices decayed by `weight_decay`, 1-D parameters too only with `decay_1d` (M2's
    `train.optimizer.decay_1d`), and the context embedding never (design decision: at ~1.7 passes decay would shrink
    rare tokens' rows toward 0). Each group carries its `name`."""
    decayed, undecayed, context = [], [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name == CONTEXT_EMBEDDING:
            context.append(parameter)
        elif parameter.dim() >= 2 or decay_1d:
            decayed.append(parameter)
        else:
            undecayed.append(parameter)
    return [
        {"name": "decay", "params": decayed, "weight_decay": float(weight_decay)},
        {"name": "no_decay", "params": undecayed, "weight_decay": 0.0},
        {"name": "context_embedding", "params": context, "weight_decay": 0.0},
    ]


def parameter_counts(model: NcmRepoModel) -> dict[str, int]:
    """Trainable parameters by part: transformer blocks, context embedding, code heads with the input projection and
    level encoding, the rest (last layer norm), and the total. The frozen compressor is not counted."""
    parts = {"blocks": 0, "context_embedding": 0, "heads_and_input": 0, "other": 0}
    for name, parameter in model.named_parameters():
        if name.startswith("transformer.blocks."):
            part = "blocks"
        elif name == CONTEXT_EMBEDDING:
            part = "context_embedding"
        elif name.startswith(("lm_heads.", "lm_head_l0.", "transformer.wte.", "transformer.wle.")):
            part = "heads_and_input"
        else:
            part = "other"
        parts[part] += parameter.numel()
    parts["total"] = sum(parts.values())
    return parts


@torch.no_grad()
def init_repo_model(model: NcmRepoModel, scheme: str) -> None:
    """`train.init` for the ncm-repo model (ncm_train/initialization.py): `upstream` keeps the constructor's weights;
    `normal` applies upstream's `Transformer._init_weights` rule (Linear and Embedding weights N(0, 0.02), Linear biases
    zero) and keeps what upstream's constructor set itself (the scaled `c_proj` weights). Either way the context
    embedding is set from the compressor afterwards (`init_context_from_compressor`): a re-initialisation must not
    leave it random. The frozen codebook copies of the tied heads are buffers and stay."""
    from ncm_train.initialization import INIT_SCHEMES, NORMAL_STD

    if scheme not in INIT_SCHEMES:
        raise ValueError(f"train.init must be one of {', '.join(INIT_SCHEMES)}, got {scheme!r}")
    if scheme == "normal":
        kept = {name: p.detach().clone() for name, p in model.named_parameters() if name.endswith("c_proj.weight")}
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=NORMAL_STD)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, torch.nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=NORMAL_STD)
        for name, parameter in model.named_parameters():
            if name in kept:
                parameter.copy_(kept[name])
    model.init_context_from_compressor()
