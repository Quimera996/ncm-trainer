"""Generation runtime of the M3 generator `ncm-repo` (design: the M3 design notes, section 2, "Continuation with a
long prompt (runtime)"). Upstream `generate.py` cannot run this model (causal raw
stream, positions on the token axis, its own context embedding), so this is ours; it calls upstream's `Block`s,
compressor and quantizer unchanged. Layout, mask and positions: `ncm_train.repo_layout`; the model:
`ncm_train.repo_model`.

How a window is written (`RepoGenerator`):

1. The raw stream is the prompt as written: r_p is its p-th token, with the head of a file start (`prompt_head`,
   `FILE_STARTS`). In training every file, repo or English document starts after exactly one EOS that its window can
   see (a repo at a sequence start has r_0 = EOS; one that starts mid-sequence owns its separator EOS; a later file of
   a repo follows its predecessor's EOS). So
       file   a file start (a repo's first file, a later file, a standalone MultiPL-E file): EOS [header]
       none   text that continues a file: no head
   The header is the path plus "\\n", encoded on its own (dropped for 10 % of files in training, so optional here);
   a path holding special-token text is refused, as the packer refuses it. No fake EOS anywhere else. The stream runs
   once, token-causally, and every layer keeps its keys (already rotated at their raw positions) and values: the
   stream KV cache. Only the stream is cached: a window's codes see the stream and their own level, never another
   window's or level's codes, so nothing of theirs is kept.
2. Level 0: the last layer norm's output at the last stream position, r_ctx_end with ctx_end = n - 1 (the last prompt
   token), through `lm_head_l0`: upstream's `predict_level0`, read from the stream as in training.
3. Levels 1 .. K-1: one short pass each, of l_k queries (the cumulative reconstruction of the levels before, resized to
   l_k, plus the level encoding: upstream's `get_next_autoregressive_input`) over the cached stream plus the level's own
   queries. A code sees every cached raw position (all <= ctx_end, one document) and its own level: an all-True mask.
   Positions: `level_positions(ctx_end, l_k, window, variant)`, the function the trainer's layout calls. Upstream's
   attention takes the RoPE rows [past_len : past_len + T]; the level's tables are handed over as tables whose rows
   from past_len on are the level's positions (`_OffsetRope`).
4. Each level is sampled (temperature, top-k, top-p: upstream's `_sample_level_raw`, as M2's runtime samples), the
   reconstruction after the last level is decoded by the compressor's decoder to `window` tokens (most likely token per
   position, as upstream's `Generator` without penalties), and the window is appended to the stream in one cached pass
   (its rows see the cache and each other token-causally). A window holding EOS ends its sample: it is kept up to that
   EOS and not appended.
5. Slide. A window is written from at most `capacity = max_context - window` stream tokens (8,064 at 8k): the stream
   with the window it writes never exceeds `max_context` (8,192), so raw and code positions stay within what training
   saw (a pretraining window has ctx_end <= 8,064, its codes sit at <= 8,192). A longer prompt keeps its last
   `capacity` tokens (`fit_ids`). When an appended window makes the stream longer than `capacity`, its oldest tokens
   are dropped, `slide_tokens` at a time, and the cache is rebuilt from what is kept: **positions restart at 0**. The
   first kept token becomes r_0, a real preceding token as in a training sequence cut inside a file; nothing of the
   dropped tokens is left, and the old cache is freed before the new one is built.
   `slide_tokens` defaults to 1,024 (`DEFAULT_SLIDE_TOKENS`, at most `capacity`): at full context the cache is rebuilt
   once every 8 windows and a window is written from 7,040 .. 8,064 tokens. A rebuild is one pass over ~7k tokens, so
   it roughly doubles the average cost of a window at full context [estimate, not measured: 8 windows of 11 short
   level passes plus a 128-token append each, against one 7k pass]. One window (128, the design's "drop the oldest
   window") would rebuild before every window.

KV cache: per layer a key and a value buffer [batch, heads, capacity, head_dim] allocated once per stream (a prefill,
a rebuild or a row selection); an append writes its rows into them in place, so the cache never grows by
concatenation. (Upstream's attention still concatenates the cached keys with each pass's own keys inside the call: a
transient copy of one layer's keys and values.) Under BF16 autocast the keys come out of upstream's QK norm in FP32
(RMSNorm times an FP32 weight) and the values in BF16, so at M3 size (22 layers, width 1,536) the cache takes
22 x 8,064 x 1,536 x (4 + 2) bytes ~ 1.6 GB per row (3.3 GB per row in FP32).

Attention: plain SDPA with explicit masks, never a FlexAttention block mask. Building the layout's block mask costs
~2 s per 49k-position sequence on CPU and buys nothing here: single-sequence cached decoding needs only a causal stream
(SDPA's own causal mask for the first pass, an explicit lower-right causal mask for an append over the cache) and an
all-True mask for a level pass.

Equality with training (tests/test_repo_runtime.py): the logits of every level of window j, given its prompt and its
lower levels' codes, equal the teacher-forced logits of `NcmRepoModel.forward` on a pair-style sequence that holds the
same document at raw index 0 with ctx_end at the last prompt token; positions are float32 raw indices in both (see
repo_layout's RoPE note: the same tokens at another raw index get slightly different angles), so after a slide the
runtime equals a training sequence that starts at the first kept token.

Batches: the rows of one `RepoGenerator` call share a stream length (the samples of one prompt); `generate_rows` groups
prompts of one length. Identical rows run once in a first pass. Sampling draws from torch's global generator, as M2's
runtime does: the caller seeds it.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from omegaconf import OmegaConf

from ncm_train.repo_layout import level_positions
from ncm_train.repo_model import ARCH, NcmRepoModel
from ncm_train.runtime import no_autocast

DEFAULT_MAX_CONTEXT = 8192
DEFAULT_SLIDE_TOKENS = 1024
# What a prompt starts with (module docstring): a file start (one EOS) or no file start.
FILE_STARTS = ("file", "none")
# Special-token text a path header may not hold (as the packer's BPE refuses it), besides the tokenizer's own.
SPECIAL_TEXT = ("<|endoftext|>", "<|pad|>")
# Sampling settings of an export whose `generation` block does not give them: plain ancestral sampling.
DEFAULT_SAMPLING = {"temperature": 1.0, "top_k": 0, "top_p": 1.0}


def sample_codes(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    """Codes drawn from `logits` [..., codebook]: upstream's `NextConceptTransformer._sample_level_raw`
    (HazyResearch/ncm, MIT licence: see licenses/ncm-MIT.txt), the rule M2's runtime samples by. Temperature 0 is
    greedy; top-k 0 and top-p 1 switch those filters off. Draws from torch's global generator."""
    if temperature == 0:
        return logits.argmax(dim=-1)
    flat = logits.reshape(-1, logits.shape[-1]) / temperature
    if top_k > 0:
        kth = torch.topk(flat, top_k, dim=-1, sorted=False).values.amin(dim=-1, keepdim=True)
        flat = flat.masked_fill(flat < kth, -torch.inf)
    if top_p < 1.0:
        sorted_logits, sorted_index = torch.sort(flat, dim=-1, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        remove = torch.cumsum(sorted_probs, dim=-1) - sorted_probs > top_p
        sorted_logits = sorted_logits.masked_fill(remove, -torch.inf)
        flat = torch.zeros_like(flat).scatter_(-1, sorted_index, sorted_logits)
    return torch.multinomial(torch.softmax(flat, dim=-1), num_samples=1).view(logits.shape[:-1])


class _OffsetRope:
    """A RoPE cos or sin table for upstream's `SelfAttention`, which reads rows [past_len : past_len + T]: rows from
    `offset` (the cached stream length) on are `table`'s rows, the positions of the queries of a level pass. Any other
    slice is refused, so a table can never be read at the wrong rows."""

    def __init__(self, table: torch.Tensor, offset: int):
        self.table, self.offset = table, int(offset)

    def __getitem__(self, index):
        if not isinstance(index, slice) or index.start != self.offset or index.step is not None:
            raise IndexError(f"a level's RoPE table starts at row {self.offset} (the cached stream), got {index!r}")
        return self.table[: index.stop - self.offset]


@dataclass
class StreamState:
    """The raw stream of a batch of rows of one length, and what the runtime keeps of it.

    tokens       [batch, n] the stream (r_0 .. r_{n-1}; r_0 sits at position 0)
    keys, values per layer a buffer [batch, heads, capacity, head_dim] whose first n rows hold the stream's rotated keys
                 and its values; None when the runtime runs without a KV cache (every pass then recomputes the stream)
                 and after `release`
    last_hidden  [batch, n_embd] the last layer norm's output at r_{n-1}: level 0 is read from it
    dropped      stream tokens dropped by slides so far

    `RepoGenerator.append` consumes a state: it writes into its buffers (or frees them for a rebuild) and returns the
    state to go on with."""

    tokens: torch.Tensor
    keys: list[torch.Tensor] | None
    values: list[torch.Tensor] | None
    last_hidden: torch.Tensor
    dropped: int = 0

    @property
    def length(self) -> int:
        return int(self.tokens.shape[1])

    @property
    def batch(self) -> int:
        return int(self.tokens.shape[0])

    @property
    def cache(self) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        """Per layer the filled part of the buffers, [batch, heads, n, head_dim] views: upstream's `past_kv`."""
        if self.keys is None:
            return None
        n = self.length
        return [(k[:, :, :n], v[:, :, :n]) for k, v in zip(self.keys, self.values, strict=True)]

    def release(self) -> None:
        """Drop the buffers (the state can no longer write a window)."""
        self.keys = self.values = None

    def select(self, rows) -> StreamState:
        """The state of the rows `rows` (indices into the batch; repeats allowed), with buffers of its own."""
        rows = torch.as_tensor(rows, dtype=torch.long, device=self.tokens.device)
        keys = None if self.keys is None else [k.index_select(0, rows) for k in self.keys]
        values = None if self.values is None else [v.index_select(0, rows) for v in self.values]
        return StreamState(self.tokens.index_select(0, rows), keys, values, self.last_hidden.index_select(0, rows),
                           self.dropped)


@dataclass
class WindowResult:
    """One window of every row: `codes` [batch, sum(levels)] (level 0 first), `logits` per level [batch, l_k, codebook
    of level k] (each head's own codebook, unpadded), `latent` [batch, window, compressor width] the reconstruction
    after the last level (the decoder's input)."""

    codes: torch.Tensor
    logits: list[torch.Tensor]
    latent: torch.Tensor


class RepoGenerator:
    """Writes windows with an `NcmRepoModel` (eval mode; its frozen compressor on the same device). See the module
    docstring. `max_context`: the longest stream plus window (8,192: a training sequence's raw length); `slide_tokens`:
    tokens dropped at a time when the stream outgrows `capacity` (default 1,024, at most `capacity`); `use_kv_cache`
    False recomputes
    the whole stream in every pass (the reference the cached path is tested against); `autocast`: a context manager
    for the model's passes (BF16 on CUDA), the compressor always runs in FP32."""

    def __init__(self, model: NcmRepoModel, max_context: int = DEFAULT_MAX_CONTEXT, slide_tokens: int | None = None,
                 use_kv_cache: bool = True, autocast=None):
        self.model = model
        self.vqvae = model.vqvae_local[0]
        self.window = int(model.window)
        self.levels = tuple(model.levels)
        self.max_context = int(max_context)
        if self.max_context <= self.window:
            raise ValueError(f"max_context ({self.max_context}) must be larger than a window ({self.window} tokens)")
        self.capacity = self.max_context - self.window
        self.slide_tokens = min(DEFAULT_SLIDE_TOKENS, self.capacity) if slide_tokens is None else int(slide_tokens)
        if not 1 <= self.slide_tokens <= self.capacity:
            raise ValueError(f"slide_tokens must be in 1 .. {self.capacity}, got {self.slide_tokens}")
        self.use_kv_cache = bool(use_kv_cache)
        self.autocast = autocast or contextlib.nullcontext
        parameter = next(model.parameters())
        self.device, self.dtype = parameter.device, parameter.dtype
        self._raw_rope = model.rope(torch.arange(self.max_context, dtype=torch.float32, device=self.device))

    # --- prompts -----------------------------------------------------------------------------------------------------

    def fit_ids(self, ids: list[int]) -> tuple[list[int], bool]:
        """The stream a prompt's ids start: its last `capacity` tokens, and whether it was cut."""
        ids = list(ids)
        return ids[-self.capacity:], len(ids) > self.capacity

    # --- the stream --------------------------------------------------------------------------------------------------

    def _blocks(self, x, rope, mask, cache=None, keep: bool = False):
        """Every block, then the last layer norm; with `keep` also each layer's new rotated keys and values."""
        kept = []
        for index, block in enumerate(self.model.transformer.blocks):
            past = None if cache is None else cache[index]
            if keep:
                x, kv = block(x, attn_mask=mask, rope_cos_sin=rope, past_kv=past, return_kv=True)
                kept.append(kv)
            else:
                x = block(x, attn_mask=mask, rope_cos_sin=rope, past_kv=past)
        return self.model.transformer.ln_f(x), kept

    def _uncached(self, tokens: torch.Tensor, codes: torch.Tensor | None = None,
                  positions: torch.Tensor | None = None) -> torch.Tensor:
        """The whole stream again, with no cache: the stream token-causally, plus a level's queries `codes` (embedded,
        [batch, l, n_embd]) at `positions` that see the whole stream and each other. The last layer norm's output."""
        length = tokens.shape[1]
        x = self.model.ctx_wte(tokens)
        raw_positions = torch.arange(length, dtype=torch.float32, device=self.device)
        if codes is None:
            return self._blocks(x, self.model.rope(raw_positions), None)[0]
        size = length + codes.shape[1]
        mask = torch.ones(size, size, dtype=torch.bool, device=self.device)
        mask[:length] = torch.ones(length, size, dtype=torch.bool, device=self.device).tril()
        rope = self.model.rope(torch.cat([raw_positions, positions]))
        return self._blocks(torch.cat([x, codes], dim=1), rope, mask[None, None])[0]

    @torch.no_grad()
    def prefill(self, tokens: torch.Tensor) -> StreamState:
        """Run a stream [batch, n] (1 <= n <= capacity) once and keep its cache. Identical rows run once."""
        tokens = torch.as_tensor(tokens, dtype=torch.long, device=self.device)
        if tokens.dim() != 2 or tokens.shape[1] < 1:
            raise ValueError(f"a stream is [batch, n] with n >= 1 tokens, got shape {tuple(tokens.shape)}")
        if tokens.shape[1] > self.capacity:
            raise ValueError(f"a stream of {tokens.shape[1]} tokens is longer than the {self.capacity} a window is "
                             f"written from (max_context {self.max_context} minus one window): fit it first")
        if tokens.shape[0] > 1:
            unique, inverse = torch.unique(tokens, dim=0, return_inverse=True)
            if unique.shape[0] < tokens.shape[0]:
                return self._prefill_rows(unique).select(inverse)
        return self._prefill_rows(tokens)

    def _prefill_rows(self, tokens: torch.Tensor) -> StreamState:
        with self.autocast():
            if not self.use_kv_cache:
                return StreamState(tokens, None, None, self._uncached(tokens)[:, -1])
            # no mask: upstream's attention is causal for a pass of several rows without a cache
            hidden, cache = self._blocks(self.model.ctx_wte(tokens), self._raw_rope, None, keep=True)
        keys, values, n = [], [], tokens.shape[1]
        for k, v in cache:
            batch, heads, _, width = k.shape
            keys.append(k.new_empty(batch, heads, self.capacity, width))
            values.append(v.new_empty(batch, heads, self.capacity, width))
            keys[-1][:, :, :n] = k
            values[-1][:, :, :n] = v
        del cache
        return StreamState(tokens, keys, values, hidden[:, -1])

    def _check(self, state: StreamState) -> None:
        if self.use_kv_cache and state.keys is None:
            raise ValueError("this stream state has no cache any more (an append consumed it): go on with the state "
                             "the append returned")

    @torch.no_grad()
    def append(self, state: StreamState, tokens: torch.Tensor) -> StreamState:
        """The stream with `tokens` [batch, T] appended: one cached pass of T rows. When the stream would then be longer
        than `capacity`, its oldest tokens are dropped (`slide_tokens` at a time) and the cache is rebuilt from the
        rest: positions restart at 0 (module docstring)."""
        self._check(state)
        tokens = torch.as_tensor(tokens, dtype=torch.long, device=self.device)
        if tokens.dim() != 2 or tokens.shape[0] != state.batch:
            raise ValueError(f"append takes [batch {state.batch}, T] tokens, got shape {tuple(tokens.shape)}")
        stream = torch.cat([state.tokens, tokens], dim=1)
        if stream.shape[1] > self.capacity:
            drop = self.slide_tokens * math.ceil((stream.shape[1] - self.capacity) / self.slide_tokens)
            state.release()  # the old cache goes before the new one is built
            return replace(self.prefill(stream[:, drop:]), dropped=state.dropped + drop)
        if not self.use_kv_cache:
            return replace(self._prefill_rows(stream), dropped=state.dropped)
        past, count = state.length, tokens.shape[1]
        # row i (raw index past + i) sees raw indices <= past + i: causal, aligned to the cache's end
        mask = torch.ones(count, past + count, dtype=torch.bool, device=self.device).tril(diagonal=past)
        with self.autocast():
            hidden, new = self._blocks(self.model.ctx_wte(tokens), self._raw_rope, mask[None, None], state.cache,
                                       keep=True)
        for k, v, (new_k, new_v) in zip(state.keys, state.values, new, strict=True):
            k[:, :, past:past + count] = new_k
            v[:, :, past:past + count] = new_v
        keys, values = state.keys, state.values
        state.release()  # the buffers now hold the longer stream: they belong to the returned state
        return StreamState(stream, keys, values, hidden[:, -1], state.dropped)

    # --- one window --------------------------------------------------------------------------------------------------

    def level_logits(self, state: StreamState, level: int, inputs: torch.Tensor) -> torch.Tensor:
        """Logits of level `level` (>= 1) of the window after the stream: one pass of its l_k queries, `inputs`
        [batch, l_k, compressor width] (the cumulative reconstruction of the levels before, resized), over the cached
        stream. Returns [batch, l_k, codebook of the level]."""
        self._check(state)
        model = self.model
        length = self.levels[level]
        offset = sum(self.levels[1:level])
        ctx_end = torch.tensor(state.length - 1, device=self.device)
        positions = level_positions(ctx_end, length, self.window, model.positions)
        with self.autocast():
            level_encoding = model.transformer.wle(model.lvl_1L[:, offset:offset + length])
            x = model.transformer.wte(inputs.to(self.dtype)) + level_encoding
            if not self.use_kv_cache:
                hidden = self._uncached(state.tokens, x, positions)[:, state.length:]
            else:
                cos, sin = model.rope(positions)
                rope = (_OffsetRope(cos, state.length), _OffsetRope(sin, state.length))
                mask = torch.ones(1, 1, length, state.length + length, dtype=torch.bool, device=self.device)
                hidden = self._blocks(x, rope, mask, state.cache)[0]
            return model.lm_heads[level - 1](hidden)

    @torch.no_grad()
    def write_window(self, state: StreamState, sampling: dict | None = None,
                     codes: torch.Tensor | None = None) -> WindowResult:
        """The window after the stream of every row: level 0 from r_ctx_end, then one pass per level. Each level's codes
        are sampled with `sampling` ({temperature, top_k, top_p}), or taken from `codes` [batch, sum(levels)] (teacher
        forcing: the logits are then those of the given lower levels)."""
        if codes is None and sampling is None:
            raise ValueError("write_window needs sampling settings or the codes to condition on")
        vq = self.vqvae.vq
        latent = torch.zeros(state.batch, self.levels[-1], int(self.vqvae.embed_dim), device=self.device)
        chosen_codes, logits_by_level, inputs, start = [], [], None, 0
        for level, length in enumerate(self.levels):
            if level == 0:
                with self.autocast():
                    logits = self.model.lm_head_l0(state.last_hidden[:, None, :])
            else:
                logits = self.level_logits(state, level, inputs)
            if codes is not None:
                chosen = torch.as_tensor(codes, device=self.device)[:, start:start + length].long()
            else:
                chosen = sample_codes(logits, float(sampling["temperature"]), int(sampling["top_k"]),
                                      float(sampling["top_p"]))
            logits_by_level.append(logits)
            chosen_codes.append(chosen)
            with no_autocast(self.device.type):
                latent, inputs = vq.get_next_autoregressive_input(level, latent, vq.embeddings[level](chosen))
            start += length
        return WindowResult(torch.cat(chosen_codes, dim=1), logits_by_level, latent)

    @torch.no_grad()
    def tokens_of(self, latent: torch.Tensor) -> torch.Tensor:
        """The window's tokens [batch, window]: the compressor's decoder, the most likely token at each position."""
        with no_autocast(self.device.type):
            return self.vqvae.decoder(latent.float()).argmax(dim=-1)

    # --- generation --------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def generate(self, stream: torch.Tensor, windows: int, sampling: dict, eos: int) -> list[list[int]]:
        """Up to `windows` windows after each row of `stream` [batch, n] (n <= capacity): the tokens each row writes.
        A row stops at its first EOS (kept). Rows still open after a window get it appended; the stream slides when it
        outgrows `capacity`."""
        state = self.prefill(stream)
        written: list[list[int]] = [[] for _ in range(state.batch)]
        open_rows = list(range(state.batch))
        for number in range(windows):
            tokens = self.tokens_of(self.write_window(state, sampling).latent)
            keep = []
            for index, (row, window) in enumerate(zip(open_rows, tokens.tolist(), strict=True)):
                if eos in window:
                    written[row] += window[: window.index(eos) + 1]
                    continue
                written[row] += window
                keep.append(index)
            open_rows = [open_rows[index] for index in keep]
            if not open_rows or number + 1 == windows:
                break
            if len(keep) < state.batch:
                state, tokens = state.select(keep), tokens[keep]
            state = self.append(state, tokens)
        return written

    def generate_rows(self, prompts: list[list[int]], windows: int, sampling: dict, eos: int,
                      batch_size: int | None = None) -> list[list[int]]:
        """`generate` for prompts of any lengths (each already fitted, `fit_ids`): rows of one length run together,
        `batch_size` at a time (None: all), in the order of their first occurrence; returns the rows in the prompts'
        order."""
        groups: dict[int, list[int]] = {}
        for index, ids in enumerate(prompts):
            if not ids:
                raise ValueError("a prompt is empty: the model reads level 0 at its last token")
            groups.setdefault(len(ids), []).append(index)
        written: list[list[int] | None] = [None] * len(prompts)
        for members in groups.values():
            step = len(members) if batch_size is None else int(batch_size)
            for first in range(0, len(members), step):
                part = members[first:first + step]
                stream = torch.tensor([prompts[index] for index in part], dtype=torch.long, device=self.device)
                for index, row in zip(part, self.generate(stream, windows, sampling, eos), strict=True):
                    written[index] = row
        return written


# --- the export, loaded --------------------------------------------------------------------------------------------


def is_repo_config(config) -> bool:
    """Whether an export's `config.yaml` (loaded) holds an ncm-repo model."""
    return (config.get("model") or {}).get("arch") == ARCH


def is_repo_runtime(runtime) -> bool:
    return getattr(runtime, "arch", None) == ARCH


class RepoRuntime:
    """An exported ncm-repo model, loaded for `ncm-train continue` and `ruby-eval` (`continuation.load_runtime` returns
    one for an export whose `model.arch` is ncm-repo). It answers what those commands ask of M2's runtime (upstream's
    `Generator`): `config`, `tokenizer` (its `pre_tokenizer` encodes), `decode`, `eos`, `pad`, `device`, `sampling`,
    `model`, `provenance`; prompts are not padded (`prompt_pad_problem` None) and windows come from `generate_rows`.

    `file_start`: what prompts start with, one of `FILE_STARTS` (set by the commands; default none)."""

    arch = ARCH
    prompt_pad_problem = None

    def __init__(self, checkpoint_dir: str | Path, device: str = "auto", precision: str = "fp32",
                 use_kv_cache: bool = True):
        from ncm_train.checkpoint import load_checkpoint, state_fingerprint
        from ncm_train.export import FINGERPRINT_KEY
        from ncm_train.runtime import pick_device
        from ncm_train.upstream import _quiet, use_upstream

        use_upstream()
        from tokenization.vqvae_tokenizer import VQVAETokenizer

        self.checkpoint_dir = Path(checkpoint_dir)
        config = OmegaConf.load(self.checkpoint_dir / "config.yaml")
        if not is_repo_config(config):
            raise ValueError(f"{self.checkpoint_dir} does not hold an {ARCH} model (model.arch "
                             f"{config.model.get('arch')!r})")
        self.config = config
        self.device = pick_device(device)
        if precision not in ("fp32", "bf16"):
            raise ValueError(f"precision must be fp32 or bf16, got {precision!r}")
        self.precision = "bf16" if precision == "bf16" and self.device.type == "cuda" else "fp32"
        tokenizer_config = OmegaConf.create(OmegaConf.to_container(config.tokenizer, resolve=True))
        tokenizer_path = self.checkpoint_dir / config.checkpoints.tokenizer
        tokenizer_config.vqvae.checkpoint_path = str(tokenizer_path)
        for key, name in (("vocab_file_path", "bpe_vocab"), ("merges_file_path", "bpe_merges")):
            if config.checkpoints.get(name):
                tokenizer_config.pre_tokenizer[key] = str(self.checkpoint_dir / config.checkpoints[name])
        with _quiet():
            self.tokenizer = VQVAETokenizer.from_config(tokenizer_config)
        vqvae = self.tokenizer.vqvae.to(self.device).eval()
        vqvae.requires_grad_(False)
        payload = load_checkpoint(self.checkpoint_dir / config.checkpoints.generator)
        inference = payload.get("inference") or {}
        recorded = inference.get(FINGERPRINT_KEY)
        if recorded is not None and recorded != state_fingerprint(load_checkpoint(tokenizer_path)["model"]):
            raise ValueError(f"The generator in {self.checkpoint_dir} was trained on another tokenizer than the one "
                             f"beside it")
        self.model = NcmRepoModel(vqvae, config.model).to(self.device).eval()
        self.model.load_state_dict(payload["model"], strict=True)
        # an explicit null in the generation block means the default
        generation = {key: value for key, value in (config.get("generation") or {}).items() if value is not None}
        self.sampling = {key: type(value)(generation.get(key, value)) for key, value in DEFAULT_SAMPLING.items()}
        autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if self.precision == "bf16" else None
        slide = generation.get("slide_tokens")
        self.generator = RepoGenerator(self.model, int(generation.get("max_context", DEFAULT_MAX_CONTEXT)),
                                       None if slide is None else int(slide), use_kv_cache=use_kv_cache,
                                       autocast=autocast)
        self.window = self.generator.window
        self.capacity = self.generator.capacity
        self.eos = self.tokenizer.pre_tokenizer.eos_token_id
        self.pad = self.tokenizer.pre_tokenizer.pad_token_id
        self.cut_at_eos = True
        self.file_start = "none"
        specials = (OmegaConf.select(config, "tokenizer.pre_tokenizer.special_tokens") or {}).values()
        self.special_text = tuple(dict.fromkeys([*SPECIAL_TEXT, *(str(text) for text in specials if text)]))
        from ncm_train.continuation import export_provenance

        self.provenance = export_provenance(self.checkpoint_dir, config)
        self.provenance.update(device=str(self.device), precision=self.precision, arch=ARCH,
                               max_context=self.generator.max_context, slide_tokens=self.generator.slide_tokens)

    def decode(self, ids, *, cut_at_eos: bool | None = None) -> str:
        """Token ids as text, without EOS and pad tokens (cut at the first EOS unless `cut_at_eos` is False)."""
        ids = list(ids)
        cut = self.cut_at_eos if cut_at_eos is None else cut_at_eos
        if cut and self.eos in ids:
            ids = ids[: ids.index(self.eos)]
        return self.tokenizer.pre_tokenizer.decode([token for token in ids if token not in (self.eos, self.pad)],
                                                   skip_special_tokens=True)

    def prompt_head(self, file_start: str | None = None, path: str | None = None) -> list[int]:
        """The ids a prompt starts with (module docstring): EOS for `file`, nothing for `none` (`file_start`, default
        the runtime's), then the path header `path + "\\n"` encoded on its own (the packer's
        file header; only after a file start, never holding special-token text)."""
        mode = self.file_start if file_start is None else file_start
        if mode not in FILE_STARTS:
            raise ValueError(f"file start must be one of {', '.join(FILE_STARTS)}, got {mode!r}")
        if path is not None and mode == "none":
            raise ValueError("a path header follows the EOS of a file start: give it with file start file")
        if path is not None and any(text in path for text in self.special_text):
            raise ValueError(f"the path {path!r} holds special-token text; the packer writes no header for it")
        head = [self.eos] if mode == "file" else []
        if path:
            head += list(self.tokenizer.pre_tokenizer.encode(path + "\n"))
        return head

    def encode_prompt(self, text: str) -> list[int]:
        """A prompt's ids: `prompt_head()` (the runtime's `file_start`), then the text's."""
        return self.prompt_head() + list(self.tokenizer.pre_tokenizer.encode(text))

    def generate_rows(self, prompts: list[list[int]], windows: int = 1,
                      batch_size: int | None = None) -> list[list[int]]:
        """What each prompt (token ids, cut to their last `capacity` first) is continued with: up to `windows` windows,
        stopped at the first EOS (kept). Torch's global generator: the caller seeds it."""
        fitted = [self.generator.fit_ids(ids)[0] for ids in prompts]
        return self.generator.generate_rows(fitted, windows, self.sampling, self.eos, batch_size)

    def continue_ids(self, prompt: list[int], samples: int, windows: int, batch_size: int | None) -> list[list[int]]:
        """`samples` continuations of one prompt, `batch_size` at a time (None: all), in order."""
        step = samples if batch_size is None else int(batch_size)
        written: list[list[int]] = []
        for first in range(0, samples, step):
            written += self.generate_rows([list(prompt)] * min(step, samples - first), windows)
        return written


def load_repo_runtime(checkpoint_dir: str | Path, device: str = "auto", precision: str = "fp32") -> RepoRuntime:
    """An ncm-repo export loaded for generation (see `RepoRuntime`)."""
    return RepoRuntime(checkpoint_dir, device, precision)
