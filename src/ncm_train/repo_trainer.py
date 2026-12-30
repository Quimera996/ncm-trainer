"""The training loop of the ncm-repo (M3) generator (design sections 5-7): packed repo sequences, codes of the frozen
32k compressor computed on the fly, per-window corruption, the multi-window layout with its mask built outside
compiled code, a chunked loss, activation checkpointing, the WSD schedule and a 2k -> 8k phase switch that a resume
crosses.

One update of phase p reads G_p sequences of seq_len_p tokens (`repo_data`: the loader rule of the packed manifests,
stateless, so a resume reads what the uninterrupted run would have read). Per micro-batch:
  1. host (prefetch thread): the sequences, their raw stream r_p = t_{p-1} with doc ids, the tokens of every
     128-token window, and the corruption draws of every window (from (seed, phase, item), so they do not depend on
     the micro-batch size or the number of processes);
  2. device, outside compiled code: codes of every window from the frozen compressor (FP32, no autocast); targets =
     the clean codes of all levels (level 0 included: it is read at r_ctx_end); conditioning = the codes with the
     draws applied, turned into code inputs; the layout (`repo_layout.pretraining_layout`) and its FlexAttention block
     mask (or the split plan of the fallback);
  3. the model (compiled with `train.compile`) returns the hidden states; the heads and the cross-entropy run
     `train.loss_chunk_windows` windows at a time, each chunk recomputed in the backward. Absent windows are left out.

The checkpoint is the generator stage's (`stage: generator`, `config.model.arch: ncm-repo`, `config.generation`,
`extra.tokenizer_fingerprint` / `tokenizer_path`, the weight EMA when there is one): what the ncm-repo export reads.
At the end of every phase but the last the checkpoint is also copied to <run_dir>/phases/<phase>.pt (the end of the
2k phase is kept for the 8k evaluation) and evaluated, and with `train.stop_at_phase_end` the session stops there.
Before training, the phases' sequences are checked against what the packed training passes hold (`data.allow_repeats`)
and the checkpoints' disk need is printed.

Fine-tuning on pairs v2 needs the pairs v2 loader, not built yet: `data.source: pairs_v2` is refused until then. The
hook: a source that yields `repo_data.RepoBatch`es with the pairs' ctx_end (prompt ends) and absent windows;
`micro_batch_loss` already builds the layout from a batch's ctx_end and leaves absent windows out of the loss (whose
normalisation must then be over the present windows of the whole update, see `repo_data`), and `train.init_from`
starts from a run's EMA."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.checkpoint import checkpoint

from ncm_train.corruption import apply_replacements, corruption_rates, corruption_replacements
from ncm_train.generator_trainer import GeneratorTrainer, load_frozen_tokenizer, relative_to_working_directory
from ncm_train.losses import position_weights
from ncm_train.m3data.packed import pieces
from ncm_train.repo_attention import SplitPlan, doc_starts
from ncm_train.repo_data import PackedSplit, RepoBatch, batch_of, phase_capacity, phase_starts
from ncm_train.repo_layout import ABSENT, build_layout, pretraining_layout
from ncm_train.repo_model import build_repo_model, code_inputs_from_codes, init_repo_model, optimizer_groups
from ncm_train.runtime import cpu_generator, no_autocast
from ncm_train.schedule import learning_rate, wsd_learning_rate
from ncm_train.upstream import codebook_sizes, encode_codes
from ncm_train.weight_ema import CHECKPOINT_KEY as EMA_STATE_KEY

STREAM_REPO_CORRUPTION = 16  # the per-item corruption draws (ncm_train.data's streams end at 5)
CONTEXT_BUCKETS = ((0, 128, "<128"), (128, 1024, "<1k"), (1024, 4096, "<4k"), (4096, None, ">=4k"))
PHASES_DIR = "phases"


class _Clock:
    """Seconds between laps, the device synchronised first (CUDA work is asynchronous)."""

    def __init__(self, device: torch.device):
        import time

        self.device, self.time = device, time.perf_counter
        self.synchronize()
        self.last = self.time()

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def lap(self) -> float:
        self.synchronize()
        now = self.time()
        seconds, self.last = now - self.last, now
        return seconds


class _Count:
    def __init__(self, count: int):
        self.count = int(count)

    def __len__(self) -> int:
        return self.count


def _cross_entropy_sums(model, hidden, targets, present, autocast) -> torch.Tensor:
    """Per position of a window, the cross-entropy summed over the present windows of a chunk (FP32)."""
    with autocast():
        logits = model.head_logits(hidden)
    vocab = logits.shape[-1]
    per = F.cross_entropy(logits.float().reshape(-1, vocab), targets.reshape(-1), reduction="none")
    per = per.view(targets.shape) * present[..., None].to(torch.float32)
    return per.sum(dim=(0, 1))


def repo_loss(model, hidden: torch.Tensor, targets: torch.Tensor, present: torch.Tensor, weights: torch.Tensor,
              chunk_windows: int, autocast) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The weighted cross-entropy of every code of every present window: hidden [batch, W, sum(levels), n_embd],
    targets [batch, W, sum(levels)] (the clean codes, level 0 first), present [batch, W]. The heads run
    `chunk_windows` windows at a time, each chunk a checkpoint (its logits recomputed in the backward: one chunk's
    logits alive at a time). Returns the loss (the position weights over the mean per position), the mean
    cross-entropy per position (detached) and the number of present windows."""
    if chunk_windows < 1:
        raise ValueError(f"chunk_windows must be at least 1, got {chunk_windows}")
    windows = hidden.shape[1]
    total = None
    for start in range(0, windows, chunk_windows):
        part = checkpoint(_cross_entropy_sums, model, hidden[:, start:start + chunk_windows],
                          targets[:, start:start + chunk_windows], present[:, start:start + chunk_windows], autocast,
                          use_reentrant=False, preserve_rng_state=False)
        total = part if total is None else total + part
    count = present.sum()
    per_position = total / count.clamp(min=1).to(total.dtype)
    return (per_position * weights.to(per_position.device)).sum(), per_position.detach(), count


class RepoTrainer(GeneratorTrainer):
    """The ncm-repo generator's trainer (module docstring). Reuses the generator trainer's weight EMA handling and the
    base loop; everything about data, inputs, loss, evaluation and phases is its own."""

    positions_name = "tokens"
    prefetches_windows = True
    draws_per_update = True  # every item and its corruption come from (seed, phase, item): not the micro-batch
    compile_dynamic = False  # a phase switch is a new shape: compile it again, never with dynamic shapes

    # --- phases and batches ---------------------------------------------------------------------------------------

    def initial_accumulation(self, world_size: int) -> int:
        phases = self.config.train.phases
        for index, phase in enumerate(phases):
            if int(phase.global_batch_size) % (int(phase.batch_size) * world_size):
                raise ValueError(f"train.phases.{index}.global_batch_size ({phase.global_batch_size}) is not a "
                                 f"multiple of train.phases.{index}.batch_size ({phase.batch_size}) x {world_size} "
                                 f"process(es)")
        first = phases[0]
        return int(first.global_batch_size) // (int(first.batch_size) * world_size)

    def phase_index(self, step: int) -> int:
        start = 0
        phases = self.config.train.phases
        for index, phase in enumerate(phases):
            start += int(phase.steps)
            if step < start:
                return index
        return len(phases) - 1

    def phase(self, step: int):
        return self.config.train.phases[self.phase_index(step)]

    def phase_first_step(self, index: int) -> int:
        return sum(int(p.steps) for p in self.config.train.phases[:index])

    def batch_plan(self, step: int) -> tuple[int, int]:
        phase = self.phase(step)
        batch = int(phase.batch_size)
        return batch, int(phase.global_batch_size) // (batch * self.processes.world_size)

    def update_units(self, step: int) -> tuple[float, float]:
        phase = self.phase(step)
        sequences = float(phase.global_batch_size)
        return sequences * int(phase.seq_len) / self.window, sequences * int(phase.seq_len)

    def phase_starts(self) -> list[tuple[int, int]]:
        """(epoch, group) where each phase's items start (`repo_data` module docstring)."""
        if self._phase_starts is None:
            self._phase_starts = phase_starts(self.train_data, self.config.train.phases)
        return self._phase_starts

    def check_data_budget(self) -> None:
        """Refuse (`data.allow_repeats` false) or warn when the phases ask for more sequences than one reading of the
        packed training passes holds (counted as the loader reads them, a phase starting at a fresh group)."""
        phases = list(self.config.train.phases)
        starts = self.phase_starts()
        last = phases[-1]
        wanted = int(last.steps) * int(last.global_batch_size)
        epoch, _, _ = self.train_data.locate(starts[-1], int(last.seq_len), wanted - 1)
        if epoch == 0 and starts[-1][0] == 0:
            return
        capacity = phase_capacity(self.train_data, phases)
        tokens = sum(int(p.steps) * int(p.global_batch_size) * int(p.seq_len) for p in phases)
        message = (f"the phases ask for {tokens:,} tokens, more than the packed training passes hold "
                   f"({self.train_data.n_sequences * self.train_data.seq_len:,} tokens): the last phase "
                   f"({last.name}) fits {capacity // int(last.global_batch_size):,} updates of "
                   f"{last.global_batch_size} x {last.seq_len} (`steps: auto` takes that), not {last.steps}")
        if not self.config.data.allow_repeats:
            raise ValueError(f"{message}. Set data.allow_repeats=true to read the data again")
        if self.processes.is_main:
            print(f"[generator] WARNING: {message}; data.allow_repeats: the data will be read again", flush=True)

    def checkpoint_disk(self) -> dict:
        """What the checkpoints of this run take on disk: the bytes of one (weights, AdamW moments, the weight EMA),
        and how many can be there at once (`checkpoint.keep` plus the one being written, the milestones with
        `checkpoint.keep_milestones`, the phase-end copies)."""
        model = sum(t.numel() * t.element_size() for t in self.model.state_dict().values())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        one = model + 2 * 4 * trainable + (4 * trainable if self.ema_enabled else 0)
        config = self.config.checkpoint
        max_steps, every = int(self.config.train.max_steps), int(config.every_steps)
        keep = int(config.keep)
        counted = (keep if keep > 0 else max(1, max_steps // max(every, 1))) + 1
        milestones = max_steps // every if config.keep_milestones and every > 0 else 0
        copies = len(self.config.train.phases) - 1
        count = counted + milestones + copies
        return {"checkpoint_bytes": one, "checkpoints": count, "total_bytes": one * count}

    def fit(self) -> dict:
        if self.processes.is_main:
            disk = self.checkpoint_disk()
            self.run_dir.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(self.run_dir).free
            print(f"[generator] checkpoints: ~{disk['checkpoint_bytes'] / 1e9:.1f} GB each, up to "
                  f"{disk['checkpoints']} on disk (keep + the one being written, milestones, phase-end copies) = ~"
                  f"{disk['total_bytes'] / 1e9:.1f} GB; {free / 1e9:.1f} GB free in {self.run_dir}", flush=True)
            if disk["total_bytes"] > free:
                print("[generator] WARNING: the checkpoints may not fit on this disk: lower checkpoint.keep or turn "
                      "checkpoint.keep_milestones off", flush=True)
        return super().fit()

    def item_indices(self, step: int, micro: int, batch_size: int) -> tuple[int, list[int]]:
        """(phase, item indices of the phase) of this process's rows of micro-batch `micro` of update `step`."""
        index = self.phase_index(step)
        phase = self.config.train.phases[index]
        update = step - self.phase_first_step(index)
        first = update * int(phase.global_batch_size) + micro * batch_size * self.processes.world_size \
            + self.processes.rank * batch_size
        return index, list(range(first, first + batch_size))

    def _learning_rate(self, step: int) -> float:
        lr = self.config.train.lr
        max_steps = int(self.config.train.max_steps)
        if str(lr.shape) == "wsd":
            decay = lr.decay_steps
            decay = int(self.config.train.phases[-1].steps) if decay is None else int(decay)
            return wsd_learning_rate(step, peak=float(lr.peak), floor=float(lr.floor),
                                     warmup_steps=int(lr.warmup_steps), max_steps=max_steps, decay_steps=decay)
        return learning_rate(step, peak=float(lr.peak), floor=float(lr.floor), warmup_steps=int(lr.warmup_steps),
                             max_steps=max_steps, shape=str(lr.shape))

    def _phase_end(self, step: int) -> int | None:
        """The index of the phase that ends after update `step` (1-based count), when it is not the last one."""
        end = 0
        phases = self.config.train.phases
        for index, phase in enumerate(list(phases)[:-1]):
            end += int(phase.steps)
            if step == end:
                return index
        return None

    def checkpoint_due(self, step: int) -> bool:
        return self._phase_end(step) is not None

    def evaluation_due(self, step: int) -> bool:
        """The end of a phase is evaluated on that phase's validation set (the numbers at the end of the 2k phase)."""
        return self._phase_end(step) is not None

    def stop_session(self) -> str | None:
        index = self._phase_end(self.step)
        if index is None or not self.config.train.stop_at_phase_end:
            return None
        phases = self.config.train.phases
        return (f"phase {phases[index].name} done at update {self.step} (checkpoint written, also in "
                f"{self.run_dir / PHASES_DIR}); resume with --resume to continue with phase {phases[index + 1].name}")

    def save_checkpoint(self) -> Path:
        path = super().save_checkpoint()
        index = self._phase_end(self.step)
        if index is not None and self.processes.is_main:
            target = self.run_dir / PHASES_DIR / f"{self.config.train.phases[index].name}.pt"
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".tmp")
            shutil.copyfile(path, temporary)
            os.replace(temporary, target)
            print(f"[generator] end of phase {self.config.train.phases[index].name}: {path.name} kept as {target}",
                  flush=True)
        return path

    # --- build ----------------------------------------------------------------------------------------------------

    def build(self) -> None:
        config = self.config
        if config.data.source != "packed":
            raise NotImplementedError(
                "data.source pairs_v2 (the fine-tune on pairs v2) needs the pairs v2 loader, not built yet. "
                "Hook: a source yielding repo_data.RepoBatch with the pairs' ctx_end and absent windows "
                "(RepoTrainer.host_batch); the loss and the layout already take them")
        self.attention = str(config.train.attention)
        if self.attention == "flex" and self.device.type != "cuda" and not self.evaluate_only:
            raise ValueError(f"train.attention flex needs CUDA (training on {self.device.type}): FlexAttention has no "
                             f"backward on CPU or MPS. Use train.attention split (the fallback) or dense there")
        if self.attention == "flex" and self.device.type == "cuda":
            _use_compiled_flex()
        self.split_chunk = int(config.train.split_chunk)
        self.split_kernel = str(config.train.split_kernel)
        self.loss_chunk_windows = int(config.train.loss_chunk_windows)
        self.vqvae, self.tokenizer_config, self.tokenizer_fingerprint = load_frozen_tokenizer(
            config.tokenizer.path, self.device)
        self.model = build_repo_model(self.vqvae, config.model)
        init_repo_model(self.model, str(config.train.init))
        self.model.to(self.device)
        self.levels = tuple(self.model.levels)
        self.window = int(self.model.window)
        self.positions_per_window = self.window
        for index, phase in enumerate(config.train.phases):
            if int(phase.seq_len) % self.window:
                raise ValueError(f"train.phases.{index}.seq_len ({phase.seq_len}) is not a multiple of the "
                                 f"compressor's window ({self.window})")
        seed = int(config.seed)
        loader_seed = seed if config.data.loader_seed is None else int(config.data.loader_seed)
        options = {"buffer_parts": int(config.data.buffer_parts), "verify": bool(config.data.verify),
                   "eos": int(config.data.eos_token_id)}
        self.train_data = PackedSplit(list(config.data.train), loader_seed, **options)
        self.valid_data = PackedSplit(list(config.data.valid), int(config.data.valid_seed), **options)
        if self.train_data.split != "train":
            raise ValueError(f"data.train must be packed passes of the train split; {self.train_data.dirs[0]} is of "
                             f"the {self.train_data.split} split")
        if self.valid_data.split == "train":
            raise ValueError(f"data.valid must be a held-out split (validation), not the train split "
                             f"({self.valid_data.dirs[0]})")
        for split in (self.train_data, self.valid_data):
            for phase in config.train.phases:
                split.pieces_per_sequence(int(phase.seq_len))  # refuses a length the packed sequences do not cut into
        self.train_windows = _Count(self.train_data.n_sequences * self.train_data.seq_len // self.window)
        self._phase_starts = None
        self._phase_seen: int | None = None
        self._valid_items: dict[int, list] = {}
        self._epoch_warned = 0
        self._valid_sample: list | None = None
        if not self.evaluate_only:
            self.check_data_budget()
        corruption = config.train.corruption
        self.rates = corruption_rates(len(self.levels) - 1, float(corruption.start), float(corruption.end))
        self.sizes = codebook_sizes(self.vqvae)
        self.weights = position_weights(self.levels, float(config.train.loss_alpha)).to(self.device)
        self.weight_ema = None
        self.init_record = None
        self.unigram = None
        self.best_record, self._checkpoint_best, self._best_loaded = None, None, False
        if self.processes.is_main and not self.evaluate_only:
            print(f"[generator] ncm-repo: {self.train_data.n_sequences:,} training sequences of "
                  f"{self.train_data.seq_len} tokens in {self.train_data.n_parts} parts; phases "
                  + ", ".join(f"{p.name} ({p.steps} updates x {p.global_batch_size} x {p.seq_len})"
                              for p in config.train.phases)
                  + f"; attention {self.attention}", flush=True)

    def parameter_groups(self) -> list[dict]:
        options = self.config.train.optimizer
        return optimizer_groups(self.model, float(options.weight_decay), bool(options.decay_1d))

    def training_module(self) -> torch.nn.Module:
        return self.model

    # --- start, state ---------------------------------------------------------------------------------------------

    def on_fresh_start(self) -> None:
        if self.config.train.init_from:
            self.init_record = init_repo_from(self.model, str(self.config.train.init_from),
                                              self.tokenizer_fingerprint,
                                              OmegaConf.select(self.config, "train.init_from_weights"))
            print(f"[generator] weights from {self.init_record['path']} ({self.init_record['weights']} weights)",
                  flush=True)
        if self.ema_enabled and self.processes.is_main:
            self.weight_ema = self._new_weight_ema()

    def extra_state(self) -> dict:
        state = {
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "tokenizer_path": str(Path(self.config.tokenizer.path).resolve()),
            "tokenizer_relative_path": relative_to_working_directory(self.config.tokenizer.path),
            "tokenizer_config": self.tokenizer_config,
            "phase": str(self.phase(max(self.step - 1, 0)).name),
            "train_data": [list(item) for item in self.train_data.fingerprints],
        }
        if self.init_record is not None:
            state["init_from"] = self.init_record
        if self.weight_ema is not None:
            state[EMA_STATE_KEY] = self.weight_ema.state_dict()
        return state

    def load_extra_state(self, state: dict) -> None:
        if state["tokenizer_fingerprint"] != self.tokenizer_fingerprint:
            raise ValueError(f"{self.config.tokenizer.path} is not the compressor this run was trained on "
                             f"(it was {state['tokenizer_path']})")
        saved = [tuple(item) for item in state.get("train_data", [])]
        if saved and saved != list(self.train_data.fingerprints) and not self.evaluate_only:
            print(f"[resume] warning: the training data are another packing than the checkpoint's ({saved} -> "
                  f"{self.train_data.fingerprints}): the items of the next updates differ from the run's", flush=True)
        self.init_record = state.get("init_from")
        self._load_weight_ema(state.get(EMA_STATE_KEY))

    # --- batches --------------------------------------------------------------------------------------------------

    def host_batch(self, step: int, micro: int, batch_size: int):
        """This process's rows of micro-batch `micro` of update `step` in host memory (`RepoBatch.tensors()`): the
        phase's items (stateless, `repo_data`) and their corruption draws. Depends on nothing but its arguments."""
        index, items = self.item_indices(step, micro, batch_size)
        phase = self.config.train.phases[index]
        length = int(phase.seq_len)
        start = self.phase_starts()[index]
        sequences = []
        for item in items:
            epoch, group, position = self.train_data.locate(start, length, item)
            if epoch > self._epoch_warned and self.processes.is_main:
                self._epoch_warned = epoch
                print(f"[generator] warning: update {step + 1} reads the training data again (epoch {epoch} of the "
                      f"packed passes, a new part order): the phases ask for more sequences than the packing holds",
                      flush=True)
            sequences.append(self.train_data.group_item(epoch, group, length, position))
        batch = batch_of(sequences, self.window)
        batch.replacements = self.corruption_draws(index, items, length // self.window)
        return batch.tensors()

    def corruption_draws(self, phase: int, items: list[int], windows: int) -> torch.Tensor | None:
        """The corruption of every window of `items` ([items x windows, conditioning codes], -1 = kept), each item's
        from (seed, phase, item) alone. None without corruption."""
        if not any(rate > 0.0 for rate in self.rates):
            return None
        draws = [corruption_replacements(self.levels, self.sizes, self.rates,
                                         cpu_generator(int(self.config.seed), STREAM_REPO_CORRUPTION, phase, item),
                                         windows) for item in items]
        return torch.cat(draws, dim=0)

    @torch.no_grad()
    def prepare(self, batch: RepoBatch, attention: str | None = None, timings: dict | None = None) -> dict:
        """The model's inputs of a batch on the device (outside compiled code): targets (clean codes, all levels),
        code inputs (from the corrupted codes when the batch has draws), the layout, its block mask or split plan,
        and which windows are present. With `timings` the seconds of the codes and of the layout with its mask are
        added to it (the device synchronised around each)."""
        attention = attention or self.attention
        clock = _Clock(self.device) if timings is not None else None
        raw_doc, windows = batch.raw_doc, batch.windows
        count, per_sequence, width = windows.shape
        with no_autocast(windows.device.type):
            codes = encode_codes(self.vqvae, windows.reshape(count * per_sequence, width))
        targets = codes.view(count, per_sequence, -1)
        conditioning = codes if batch.replacements is None else apply_replacements(codes, batch.replacements,
                                                                                   self.levels)
        code_inputs = code_inputs_from_codes(self.vqvae, conditioning.view(count, per_sequence, -1))
        if clock is not None:
            timings["codes_s"] = timings.get("codes_s", 0.0) + clock.lap()
        variant = self.model.positions
        if batch.ctx_end is None:
            layout = pretraining_layout(raw_doc, self.levels, self.window, variant)
        else:
            layout = build_layout(raw_doc, batch.ctx_end, self.levels, self.window, variant)
        prepared = {"raw": batch.raw, "code_inputs": code_inputs, "layout": layout, "targets": targets,
                    "present": layout.ctx_end != ABSENT, "block_mask": None, "split_plan": None}
        if attention == "flex":
            prepared["block_mask"] = layout.block_mask(self.model.flex_block_size)
        elif attention == "split":
            prepared["split_plan"] = SplitPlan.from_layout(layout, self.split_chunk)
        if clock is not None:
            timings["layout_s"] = timings.get("layout_s", 0.0) + clock.lap()
        return prepared

    def forward_hidden(self, prepared: dict, checkpointing: str = "off", attention: str | None = None,
                       model=None) -> torch.Tensor:
        model = self.forward_model if model is None else model
        with self.precision.autocast():
            return model(prepared["raw"], prepared["code_inputs"], prepared["layout"],
                         attention=attention or self.attention, block_mask=prepared["block_mask"],
                         return_hidden=True, checkpointing=checkpointing, split_plan=prepared["split_plan"],
                         split_kernel=self.split_kernel)

    def loss_of(self, prepared: dict, hidden: torch.Tensor) -> tuple[torch.Tensor, dict]:
        loss, per_position, _ = repo_loss(self.model, hidden, prepared["targets"], prepared["present"], self.weights,
                                          self.loss_chunk_windows, self.precision.autocast)
        by_level = torch.stack([chunk.mean() for chunk in torch.split(per_position, list(self.levels))])
        return loss, {"cross_entropy": per_position.mean(), "cross_entropy_by_level": by_level}

    def micro_batch_loss(self, batch, step: int, micro: int) -> tuple[torch.Tensor, dict]:
        index = self.phase_index(step)
        if index != self._phase_seen:
            phase = self.config.train.phases[index]
            if self._phase_seen is not None and self.processes.is_main:
                print(f"[generator] phase {phase.name} from update {step + 1}: {phase.global_batch_size} sequences of "
                      f"{phase.seq_len} tokens per update, batch {phase.batch_size}, checkpointing "
                      f"{phase.checkpointing}", flush=True)
            self._phase_seen = index
        phase = self.config.train.phases[index]
        prepared = self.prepare(RepoBatch.from_tensors(batch))
        hidden = self.forward_hidden(prepared, str(phase.checkpointing))
        return self.loss_of(prepared, hidden)

    # --- evaluation -----------------------------------------------------------------------------------------------

    def valid_items(self, index: int) -> list:
        """The fixed validation items of phase `index`: the first sequences of the split's stratified spread sample
        (`PackedSplit.spread_sample`, `data.valid_seed`) that its `eval_sequences` need, cut into its pieces. The
        sample is drawn once for the largest need of all phases, so every phase reads the same text."""
        if index not in self._valid_items:
            phases = self.config.train.phases
            per = [self.valid_data.pieces_per_sequence(int(p.seq_len)) for p in phases]
            if self._valid_sample is None:
                need = max(-(-int(p.eval_sequences) // n) for p, n in zip(phases, per, strict=True))
                self._valid_sample = self.valid_data.spread_sample(need, int(self.config.data.valid_seed))
            phase, count = phases[index], int(phases[index].eval_sequences)
            sequences = self._valid_sample[:-(-count // per[index])]
            items = []
            for sequence in sequences:
                items.extend([sequence] if per[index] == 1 else
                             pieces(sequence, int(phase.seq_len), eos=int(self.config.data.eos_token_id)))
            self._valid_items[index] = items[:count]
        return self._valid_items[index]

    @torch.no_grad()
    def _validation_metrics(self) -> dict:
        index = self.phase_index(max(self.step - 1, 0))
        phase = self.config.train.phases[index]
        items, size = self.valid_items(index), int(phase.eval_batch_size)
        was_training = self.model.training
        self.model.eval()
        sums = torch.zeros(sum(self.levels), dtype=torch.float64)
        windows = 0
        buckets = {name: [0.0, 0] for _, _, name in CONTEXT_BUCKETS}
        try:
            for start in range(0, len(items), size):
                batch = batch_of(items[start:start + size], self.window)
                tensors = tuple(t.to(self.device) if t is not None else None for t in batch.tensors())
                prepared = self.prepare(RepoBatch.from_tensors(tensors))
                hidden = self.forward_hidden(prepared, model=self.model)
                targets, present = prepared["targets"], prepared["present"]
                per = torch.empty(targets.shape, dtype=torch.float32, device=targets.device)
                for first in range(0, targets.shape[1], self.loss_chunk_windows):  # one chunk's logits at a time
                    part = slice(first, first + self.loss_chunk_windows)
                    with self.precision.autocast():
                        logits = self.model.head_logits(hidden[:, part])
                    per[:, part] = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                                   targets[:, part].reshape(-1), reduction="none"
                                                   ).view(targets[:, part].shape)
                per = per * present[..., None]
                sums += per.sum(dim=(0, 1)).double().cpu()
                windows += int(present.sum())
                layout = prepared["layout"]
                starts = doc_starts(layout.doc[:, :layout.raw_length])
                ends = layout.ctx_end.clamp(min=0)
                context = (ends - starts.gather(1, ends) + 1).cpu()
                window_ce = per.mean(dim=-1).cpu()
                for low, high, name in CONTEXT_BUCKETS:
                    chosen = present.cpu() & (context >= low) & ((context < high) if high is not None else True)
                    buckets[name][0] += float(window_ce[chosen].sum())
                    buckets[name][1] += int(chosen.sum())
        finally:
            self.model.train(was_training)
        per_position = sums / max(windows, 1)
        by_level = [float(chunk.mean()) for chunk in torch.split(per_position, list(self.levels))]
        return {"cross_entropy": float(per_position.mean()), "cross_entropy_by_level": by_level, "windows": windows,
                "cross_entropy_by_context": {name: (total / count if count else None)
                                             for name, (total, count) in buckets.items()},
                "phase": str(phase.name)}

    def evaluate(self) -> dict:
        """Validation cross-entropy of the phase's fixed validation subset (clean conditioning), by level and by
        context bucket (tokens of the window's document before it in the sequence); with a weight EMA also of the
        averaged weights."""
        index = self.phase_index(max(self.step - 1, 0))
        if not self.valid_items(index):  # eval_sequences 0: nothing to score
            return {"valid_windows": 0, "valid_phase": str(self.config.train.phases[index].name)}
        metrics = self._validation_metrics()
        result = {"valid_cross_entropy": metrics["cross_entropy"],
                  "valid_cross_entropy_by_level": metrics["cross_entropy_by_level"],
                  "valid_cross_entropy_by_context": metrics["cross_entropy_by_context"],
                  "valid_windows": metrics["windows"], "valid_phase": metrics["phase"]}
        if self.weight_ema is not None:
            with self.weight_ema.swapped_into(self.model):
                averaged = self._validation_metrics()
            result["valid_cross_entropy_ema"] = averaged["cross_entropy"]
            result["valid_cross_entropy_ema_by_level"] = averaged["cross_entropy_by_level"]
        return result

    @staticmethod
    def _eval_line(metrics: dict) -> str:
        return " ".join(f"{k} {v:.4f}" for k, v in metrics.items() if isinstance(v, float)) \
            + f" (phase {metrics.get('valid_phase')})"


def _use_compiled_flex() -> None:
    """Upstream's attention calls `models.common._flex_attention`; uncompiled it materialises every score (2.4 G per
    head at 8k). Point it at a compiled FlexAttention (the fused kernel), for evaluation and for an uncompiled
    training forward alike; inside a compiled model the call is traced as before. Upstream's files are not touched."""
    import models.common
    from torch.nn.attention.flex_attention import flex_attention

    if not getattr(models.common._flex_attention, "_ncm_compiled", False):
        compiled = torch.compile(flex_attention, dynamic=False)
        compiled._ncm_compiled = True
        models.common._flex_attention = compiled


def init_repo_from(model, path: str, tokenizer_fingerprint: str, weights: str | None) -> dict:
    """`train.init_from` for an ncm-repo model: the weights of an ncm-repo run (its newest checkpoint), checkpoint or
    export, raw or its EMA (`initialization._init_source`), on the same compressor; the state must fit exactly."""
    from ncm_train.initialization import _init_source

    source, state, fingerprint, model_config, chosen, _ = _init_source(path, weights)
    if (model_config or {}).get("arch") != "ncm-repo":
        raise ValueError(f"train.init_from: {source} is not an ncm-repo generator")
    if fingerprint is not None and fingerprint != tokenizer_fingerprint:
        raise ValueError(f"train.init_from: {source} was trained on another compressor")
    model.load_state_dict(state, strict=True)
    return {"path": str(source), "weights": chosen}
