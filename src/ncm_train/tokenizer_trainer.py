"""Stage 1: train the multiscale residual VQ-VAE tokenizer.

Upstream's quantizer already does the work that is specific to this model inside its training
forward: the VQ loss, the EMA codebook update and nested dropout. This trainer adds the token
cross-entropy, the optimizer and the handling of gradient accumulation.
"""

from __future__ import annotations

import torch

from ncm_train.data import open_window_set
from ncm_train.distributed import synchronize_codebook_hits, use_distributed_restart
from ncm_train.evaluation import tokenizer_metrics
from ncm_train.initialization import init_tokenizer
from ncm_train.lean_quant import check_fast_search_tf32, fast_code_search_note, use_lean_quantizer
from ncm_train.losses import tokenizer_loss, tokenizer_loss_part
from ncm_train.runtime import no_autocast, without_autocast
from ncm_train.trainer import Trainer
from ncm_train.upstream import DISTANCE_MATRIX_BYTES, build_vqvae

EMA_ACCUMULATION_MODES = ("power", "linear", "none")
STREAM_KMEANS = 4


def micro_batch_ema_decay(decay: float, accumulation: int, mode: str) -> float:
    """EMA decay to use per forward pass when one update is `accumulation` forward passes.

    Upstream updates the codebook statistics on every training forward. With accumulation that is
    `accumulation` updates per optimizer step instead of the paper's one, so with the paper's decay
    the codebooks would forget `accumulation` times faster.
    power   decay^(1/accumulation): old statistics fade by exactly `decay` per optimizer step
    linear  1 - (1 - decay)/accumulation: the form upstream uses for its multi-GPU correction;
            the first-order version of `power`
    none    keep `decay` per forward pass

    With several processes `accumulation` is the forwards per update of each process,
    global / (batch_size x processes): the quantizer sums the statistics over the processes in every
    forward, so one forward of all processes is one EMA step on the whole micro-batch, exactly as one
    forward of a single process with batch_size x processes windows. The decay per forward is then the
    single process's, and upstream's own `ema_scale_by_world_size` (1 - (1 - decay) / processes on
    top) must stay off: it would count the processes' shared step as that many steps
    (`refuse_world_size_scaling`).
    """
    if mode not in EMA_ACCUMULATION_MODES:
        raise ValueError(f"train.ema_accumulation must be one of {EMA_ACCUMULATION_MODES}, got {mode!r}")
    if mode == "power":
        return decay ** (1.0 / accumulation)
    if mode == "linear":
        return 1.0 - (1.0 - decay) / accumulation
    return decay


def apply_ema_accumulation(vq: torch.nn.Module, accumulation: int, mode: str) -> None:
    """Set the quantizer's working decay for accumulated training. The config value is left alone,
    so the exported config still states the per-update decay."""
    vq.base_decay = micro_batch_ema_decay(float(vq.base_decay), accumulation, mode)
    if vq.base_decay_per_level is not None:
        vq.base_decay_per_level = [
            micro_batch_ema_decay(float(d), accumulation, mode) for d in vq.base_decay_per_level
        ]


def refuse_world_size_scaling(vq: torch.nn.Module, world_size: int) -> None:
    """Refuse upstream's `ema_scale_by_world_size` with several processes (see `micro_batch_ema_decay`)."""
    if world_size > 1 and getattr(vq, "ema_scale_by_world_size", False):
        raise ValueError(
            "vqvae.vector_quantizer_config.ema_scale_by_world_size must be false with several processes: the "
            "statistics are summed over the processes, so one forward of all of them is one EMA step on the whole "
            "micro-batch, and train.ema_accumulation already gives the decay per forward"
        )


def apply_anneal_accumulation(vq: torch.nn.Module, accumulation: int) -> None:
    """Make upstream's nested-dropout annealing (`fine_drop.prob_start`, `anneal_steps`) count updates.

    Upstream advances its annealing counter on every training forward. With accumulation that is
    `accumulation` forwards per update, so the anneal would end `accumulation` times too early.
    Stretching the length by the same factor makes the config value mean optimizer updates.
    """
    vq.fine_drop_anneal_steps = int(vq.fine_drop_anneal_steps) * accumulation


@torch.no_grad()
def kmeans_init_codebooks(vqvae: torch.nn.Module, tokens: torch.Tensor, iters: int) -> None:
    """Initialise every codebook with k-means on what that level actually quantizes.

    Upstream ships `kmeans_init_level` but nothing that calls it. This walks the levels the way the
    quantizer's forward does (through its own resize and residual helpers): cluster the level's
    inputs, quantize with the new codebook, subtract, move to the next level.
    """
    vq = vqvae.vq
    was_training = vqvae.training
    vqvae.eval()
    z = vqvae.encode_z(tokens).float()
    rest = z.clone()
    last = len(vq.levels) - 1
    for level, length in enumerate(vq.levels):
        level_input = rest if level == last else vq._down_for_quant(rest, level, length)
        flat = level_input.reshape(-1, z.shape[-1])
        vq.kmeans_init_level(level, flat, n_iters=iters)
        codebook = vq.embeddings[level]
        # Nearest code in row chunks: the full distance matrix is [windows x length, codebook size].
        rows = max(1, DISTANCE_MATRIX_BYTES // (codebook.weight.shape[0] * 4))
        codes = torch.cat([
            torch.argmin(vq._distances(part, codebook.weight), dim=1) for part in flat.split(rows)
        ]).view(z.shape[0], length)
        quantized = codebook(codes) if level == last else vq._up_to_full(codebook(codes), level, z.shape[1])
        rest = rest - vq._apply_quant_resi(quantized, level)
    vqvae.train(was_training)


class TokenizerTrainer(Trainer):
    stage = "tokenizer"
    positions_name = "tokens"
    prefetches_windows = True  # train.prefetch_batches

    def build(self) -> None:
        config = self.config
        self.model = build_vqvae(config.vqvae)
        init_tokenizer(self.model, str(config.train.init))
        self.model.to(self.device)
        self.positions_per_window = int(self.model.context_length)
        # the .bin files, or the M3 packed output with data.packed (ncm_train/packed_windows.py)
        self.train_windows = open_window_set(config.data, "train", self.positions_per_window)
        self.valid_windows = open_window_set(config.data, "valid", self.positions_per_window)
        pad = config.data.pad_token_id
        # Pad positions are no reconstruction targets (train.ignore_pad_in_loss) and no text to score.
        self.ignore_token_id = int(pad) if config.train.ignore_pad_in_loss and pad is not None else None
        apply_ema_accumulation(self.model.vq, self.accumulation, str(config.train.ema_accumulation))
        apply_anneal_accumulation(self.model.vq, self.accumulation)
        if self.processes.enabled:
            refuse_world_size_scaling(self.model.vq, self.processes.world_size)
            use_distributed_restart(self.model.vq)
        if config.train.lean_quantizer:  # before without_autocast, which wraps the forward it finds
            use_lean_quantizer(self.model.vq, fast_code_search=bool(config.train.fast_code_search))
            note = fast_code_search_note(bool(config.train.fast_code_search), bool(config.train.compile),
                                         self.device.type)
            if note is not None and not self.evaluate_only and self.processes.is_main:
                print(f"[tokenizer] warning: {note}", flush=True)
        if config.train.quantizer_fp32:
            without_autocast(self.model.vq, self.device.type)

    def on_fresh_start(self) -> None:
        options = self.config.train.kmeans_init
        if not options.enabled:
            return
        windows = self.train_windows.sample(
            int(self.config.seed), 0, 0, int(options.num_windows), stream=STREAM_KMEANS
        )
        with no_autocast(self.device.type):
            kmeans_init_codebooks(self.model, torch.from_numpy(windows).to(self.device), int(options.iters))
        print(f"[tokenizer] k-means codebook init on {len(windows)} windows", flush=True)

    def synchronize_state(self) -> None:
        # each process marks the codes its part of the batch chose; a single process marks all of them
        synchronize_codebook_hits(self.model.vq)

    def load_extra_state(self, state: dict) -> None:
        del state
        # Upstream's nested-dropout annealing counter: the number of training forwards so far
        # (the anneal length was stretched to forwards by `apply_anneal_accumulation`).
        self.model.vq._fd_step.fill_(self.step * self.accumulation)

    def micro_batch_loss(self, tokens: torch.Tensor, step: int, micro: int) -> tuple[torch.Tensor, dict]:
        check_fast_search_tf32(self.model.vq)
        with self.precision.autocast():
            logits, vq_loss, *_ = self.forward_model(tokens)
        if self.processes.enabled:
            loss, cross_entropy = tokenizer_loss_part(logits, tokens, vq_loss, self.ignore_token_id,
                                                      self.processes.world_size)
        else:
            loss, cross_entropy = tokenizer_loss(logits, tokens, vq_loss, self.ignore_token_id)
        return loss, {"cross_entropy": cross_entropy, "vq_loss": vq_loss.detach()}

    def evaluate(self) -> dict:
        check_fast_search_tf32(self.model.vq)  # evaluation runs the same quantizer forward
        batches = self.valid_windows.in_order(int(self.config.eval.batch_size), int(self.config.eval.max_windows))
        metrics = tokenizer_metrics(self.model, batches, per_level=False, ignore_token_id=self.ignore_token_id)
        return {
            "valid_accuracy": metrics["accuracy"],
            "valid_cross_entropy": metrics["cross_entropy"],
            "valid_utilization_mean": metrics["utilization_mean"],
            "valid_windows": metrics["windows"],
            "valid_positions": metrics["positions"],
        }
