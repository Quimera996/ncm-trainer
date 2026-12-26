"""Stage 2: train the next-concept transformer on the codes of a frozen tokenizer."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from omegaconf import OmegaConf

from ncm_train.checkpoint import load_checkpoint, state_fingerprint
from ncm_train.codes_cache import CodesCache, open_codes
from ncm_train.conditioning import generator_inputs, generator_inputs_from_codes, predicted_lengths, require_supported
from ncm_train.corruption import corruption_rates, corruption_replacements
from ncm_train.data import (
    STREAM_CORRUPTION,
    STREAM_UNIGRAM,
    TokenWindows,
    WindowPairs,
    generator_windows,
    short_prompt_summary,
    tokenizer_vocab,
)
from ncm_train.evaluation import continuation_metrics, generator_metrics
from ncm_train.export import ema_text
from ncm_train.generator_forward import GeneratorForward, chunked_generator_loss, level_layout
from ncm_train.initialization import init_from_checkpoint, init_generator
from ncm_train.losses import generator_loss, position_weights
from ncm_train.runtime import cpu_generator, no_autocast, release_cached_memory
from ncm_train.trainer import Trainer
from ncm_train.upstream import build_generator, build_vqvae, codebook_sizes, encode_codes, level_lengths
from ncm_train.weight_ema import CHECKPOINT_KEY as EMA_STATE_KEY
from ncm_train.weight_ema import WeightEma


def load_frozen_tokenizer(path: str | Path, device: torch.device) -> tuple[torch.nn.Module, dict, str]:
    """Load an exported `tokenizer.pt` (ours or the official one) as a frozen, eval-mode VQ-VAE.

    The file describes itself: its `inference.config` holds the architecture. Returns the model,
    that config and a fingerprint of the weights.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Tokenizer checkpoint not found: {path}")
    checkpoint = load_checkpoint(path)
    tokenizer_config = checkpoint["inference"]["config"]
    vqvae = build_vqvae(tokenizer_config["vqvae"])
    vqvae.load_state_dict(checkpoint["model"], strict=True)
    vqvae.requires_grad_(False)
    vqvae.to(device).eval()
    return vqvae, tokenizer_config, state_fingerprint(checkpoint["model"])


def relative_to_working_directory(path: str | Path) -> str | None:
    """`path` relative to the current directory, without following symbolic links; None when there
    is no such path (another drive on Windows)."""
    try:
        return os.path.relpath(os.path.abspath(path))
    except ValueError:
        return None


@torch.no_grad()
def level0_unigram(vqvae: torch.nn.Module, windows: TokenWindows | WindowPairs, num_windows: int, seed: int,
                   batch_size: int = 256, codes: CodesCache | None = None) -> torch.Tensor:
    """Frequency of the first level's codes over `num_windows` random training windows.

    The generator does not predict the first level: sampling draws it from this distribution
    (stored in the export as `inference.level0_unigram`). With `codes` (the cached codes of
    `windows`) the same windows' codes are read instead of encoded. With continuation (`windows` are
    `WindowPairs`) it is counted on the successor windows; a continuation model predicts its first level
    and does not use it.
    """
    device = next(vqvae.parameters()).device
    first_length, first_size = level_lengths(vqvae)[0], codebook_sizes(vqvae)[0]
    counts = torch.zeros(first_size, dtype=torch.float64)
    done, batch_index = 0, 0
    while done < num_windows:
        size = min(batch_size, num_windows - done)
        if codes is None:
            batch = windows.sample(seed, 0, batch_index, size, stream=STREAM_UNIGRAM)
            with no_autocast(device.type):
                first = encode_codes(vqvae, torch.from_numpy(batch).to(device))[:, :first_length]
        else:
            indices = windows.sample_indices(seed, 0, batch_index, size, stream=STREAM_UNIGRAM)
            first = torch.from_numpy(codes.get(indices)[:, :first_length])
        counts += torch.bincount(first.reshape(-1).cpu(), minlength=first_size).double()
        done, batch_index = done + size, batch_index + 1
    if counts.sum() <= 0:
        raise ValueError(f"No window was counted for the first-level unigram (num_windows={num_windows})")
    return (counts / counts.sum()).float()


class GeneratorTrainer(Trainer):
    stage = "generator"
    positions_name = "codes"
    prefetches_windows = True  # train.prefetch_batches: windows or cached codes, and the corruption draws

    def build(self) -> None:
        config = self.config
        # here, where the training device is known (a config with it may be loaded anywhere: a launch, an evaluation)
        if config.train.flex_attention and self.device.type != "cuda" and not self.evaluate_only:
            raise ValueError(
                f"train.flex_attention needs CUDA (training on {self.device.type}): FlexAttention has no backward on "
                f"CPU or MPS. Use train.level_attention there, or leave both off")
        self.vqvae, self.tokenizer_config, self.tokenizer_fingerprint = load_frozen_tokenizer(
            config.tokenizer.path, self.device
        )
        self.continuation = bool(config.continuation.enabled)
        self.model = build_generator(self.vqvae, config.model)
        require_supported(self.model, conditional=self.continuation)
        init_generator(self.model, str(config.train.init))
        self.model.to(self.device)
        lengths = level_lengths(self.vqvae)
        self.predicted_lengths = predicted_lengths(self.vqvae, self.model)
        self.positions_per_window = sum(self.predicted_lengths)
        window_length = int(self.vqvae.context_length)
        # with continuation: pairs of a prompt window and the window after it (the successor is what is learnt); with
        # continuation.short_prompt_fraction also short pairs (a file's first tokens as the prompt, padded and masked)
        self.short_prompts = self.continuation and float(config.continuation.short_prompt_fraction) > 0
        self.prefix_pad_token_id = int(config.model.prefix_pad_token_id) if self.short_prompts else None
        vocab = None
        if self.short_prompts and float(config.continuation.short_prompt_line_end) > 0:
            vocab = tokenizer_vocab(config.tokenizer.path)  # read once for both splits
        self.train_windows = generator_windows(config, "train", window_length, vocab=vocab)
        self.valid_windows = generator_windows(config, "valid", window_length, vocab=vocab)
        for split, pairs in (("train", self.train_windows), ("valid", self.valid_windows)):
            if self.short_prompts and pairs.short_count == 0:  # else sampling and evaluating them fail later
                raise ValueError(
                    f"continuation.short_prompt_fraction is {float(config.continuation.short_prompt_fraction)}, but "
                    f"the {split} split has no short pairs: no story holds continuation.min_prompt_tokens "
                    f"({int(config.continuation.min_prompt_tokens)}) tokens and {pairs.min_successor_tokens} more "
                    f"(the successor's least tokens). Lower continuation.min_prompt_tokens or "
                    f"continuation.min_successor_tokens, or set continuation.short_prompt_fraction: 0")
        if self.short_prompts and self.processes.is_main:
            for split, pairs in (("train", self.train_windows), ("valid", self.valid_windows)):
                print(f"[generator] {split}: {pairs.full_count:,} full pairs, {pairs.short_count:,} short pairs "
                      f"(prompts of {short_prompt_summary(pairs)})", flush=True)
        self.init_record: dict | None = None
        self.eos_token_id = int(config.data.eos_token_id)
        corruption = config.train.corruption
        self.rates = corruption_rates(len(lengths) - 1, float(corruption.start), float(corruption.end))
        self.weights = position_weights(self.predicted_lengths, float(config.train.loss_alpha)).to(self.device)
        self.lengths, self.sizes = lengths, codebook_sizes(self.vqvae)
        self.attention = "flex" if config.train.flex_attention else "level" if config.train.level_attention \
            else "default"
        self.loss_chunk_windows = int(config.train.loss_chunk_windows)
        if self.attention == "flex" and not config.train.compile and not self.evaluate_only and self.processes.is_main:
            print("[generator] warning: train.flex_attention without train.compile runs FlexAttention unfused: it "
                  "builds the whole score matrix of every layer, slower and larger than the default attention",
                  flush=True)
        self.unigram: torch.Tensor | None = None
        # train.ema: the running average of the weights; made at a fresh start or from a checkpoint, in the first
        # process only (the weights are the same in every process after each update). `ncm-train evaluate` takes
        # it from the checkpoint it scores, whatever train.ema.enabled says
        self.weight_ema: WeightEma | None = None
        self.train_codes: CodesCache | None = None
        self.valid_codes: CodesCache | None = None
        if config.data.codes_dir:
            self.train_codes, self.valid_codes = self._open_codes(str(config.data.codes_dir))

    def _open_codes(self, codes_dir: str) -> tuple[CodesCache | None, CodesCache | None]:
        """The cached codes of the training windows (required for training; not opened by
        `ncm-train evaluate`) and of the validation windows (used when there; otherwise evaluation
        encodes as without a cache)."""
        found = {"train": None}
        splits = [("valid", self.valid_windows, False)]
        if not self.evaluate_only:
            splits.insert(0, ("train", self.train_windows, True))
        for split, windows, required in splits:
            found[split] = open_codes(codes_dir, split, self.vqvae, self.tokenizer_fingerprint, windows,
                                      self.config.data[f"{split}_bin"], required=required)
        parts = [] if found["train"] is None else [f"{len(found['train']):,} training windows"]
        parts.append(f"{len(found['valid']):,} validation windows" if found["valid"] is not None
                     else "no validation codes there, evaluation encodes its windows")
        print(f"[generator] codes cache {codes_dir}: {'; '.join(parts)}", flush=True)
        return found["train"], found["valid"]

    def on_fresh_start(self) -> None:
        if self.config.train.init_from:
            model_config = OmegaConf.to_container(self.config.model, resolve=True)
            self.init_record = init_from_checkpoint(
                self.model, str(self.config.train.init_from), self.tokenizer_fingerprint, model_config,
                weights=OmegaConf.select(self.config, "train.init_from_weights"))
            if self.attention == "level":
                level_layout(self.model)  # the mask the model attends with, checked again after the load
            weights = {"ema": "its weight EMA", "raw": "its raw weights"}.get(
                self.init_record.get("weights"), "it does not record whether raw or EMA")
            if self.init_record.get("weights_ema"):
                weights += f": {ema_text(self.init_record['weights_ema'])}"
            print(f"[generator] weights from {self.init_record['path']} ({weights}); freshly initialised: "
                  f"{', '.join(self.init_record['new_keys']) or 'none'}; buffers are this model's own "
                  f"({', '.join(self.init_record['own_buffers'])})", flush=True)
            if not self.init_record["tokenizer_fingerprint_recorded"]:
                print(f"[generator] warning: {self.init_record['path']} does not record the tokenizer it was "
                      f"trained on; make sure it is {self.config.tokenizer.path}", flush=True)
            if not self.init_record["model_config_recorded"]:
                print(f"[generator] warning: {self.init_record['path']} does not record its model config; only the "
                      f"weight names and shapes were compared", flush=True)
        count = int(self.config.train.level0_unigram_windows)
        self.unigram = level0_unigram(self.vqvae, self.train_windows, count, int(self.config.seed),
                                      codes=self.train_codes)
        release_cached_memory(self.device)
        print(
            f"[generator] first-level unigram over {count} windows: "
            f"{int((self.unigram > 0).sum())} of {self.unigram.numel()} codes in use",
            flush=True,
        )
        if self.ema_enabled and self.processes.is_main:
            self.weight_ema = self._new_weight_ema()  # a copy of the initial weights
            options = self.config.train.ema
            size = sum(t.numel() * t.element_size() for t in self.weight_ema.average.values()) / 1e6
            print(f"[generator] weight EMA: decay {float(options.decay)}"
                  f"{' with warm-up' if options.warmup else ''}, {size:.0f} MB on {self.weight_ema.device}",
                  flush=True)

    @property
    def ema_enabled(self) -> bool:
        return bool(OmegaConf.select(self.config, "train.ema.enabled", default=False))

    def _new_weight_ema(self, state: dict | None = None) -> WeightEma:
        """The average with the config's settings: a copy of the current weights, or a checkpoint's average."""
        options = self.config.train.ema
        return WeightEma(self.model, float(options.decay), bool(options.warmup),
                         self.device if options.device == "model" else "cpu", state=state)

    def after_update(self) -> None:
        if self.weight_ema is not None:
            self.weight_ema.update(self.model)

    def extra_state(self) -> dict:
        init = {} if self.init_record is None else {"init_from": self.init_record}
        state = {
            **init,
            "level0_unigram": self.unigram,
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "tokenizer_path": str(Path(self.config.tokenizer.path).resolve()),
            # also the path from the working directory (symbolic links kept): the export looks there
            # on another machine, where the resolved path above (in a container, say) does not exist
            "tokenizer_relative_path": relative_to_working_directory(self.config.tokenizer.path),
            "tokenizer_config": self.tokenizer_config,
        }
        if self.weight_ema is not None:
            state[EMA_STATE_KEY] = self.weight_ema.state_dict()
        return state

    def load_extra_state(self, state: dict) -> None:
        if self.attention == "level":
            # the mask is a buffer of the checkpoint, loaded after the layout was checked against the built model
            level_layout(self.model)
        if state["tokenizer_fingerprint"] != self.tokenizer_fingerprint:
            raise ValueError(
                f"{self.config.tokenizer.path} is not the tokenizer this run was trained on "
                f"(it was {state['tokenizer_path']})"
            )
        self.unigram = state["level0_unigram"]
        self.init_record = state.get("init_from")
        self._load_weight_ema(state.get(EMA_STATE_KEY))

    def _load_weight_ema(self, saved: dict | None) -> None:
        """Take over the checkpoint's weight EMA.

        Training (a resume): a run has an EMA from its first update or never, so `train.ema.enabled` must
        say what the checkpoint holds (every process checks; the first one loads).

        `ncm-train evaluate` (`evaluate_only`): the checkpoint decides, whatever `train.ema.enabled` says.
        When it holds an EMA both weights are scored, when it holds none the raw weights alone; a line says
        so when the config says otherwise. `train.ema.device` still places the average."""
        if self.evaluate_only:
            if self.ema_enabled != (saved is not None):
                print(f"[generator] train.ema.enabled is {str(self.ema_enabled).lower()}, the checkpoint holds "
                      f"{'a' if saved is not None else 'no'} weight EMA: scoring "
                      f"{'the raw and the averaged weights' if saved is not None else 'the raw weights only'}",
                      flush=True)
            self.weight_ema = None if saved is None else self._new_weight_ema(saved)
            return
        if self.ema_enabled and saved is None:
            raise ValueError(
                "the checkpoint holds no weight EMA, but train.ema.enabled is true: an EMA cannot start in the "
                "middle of a run (it would start from the weights of this checkpoint, not average the run). "
                "Continue with train.ema.enabled=false, or start a new run with the EMA on")
        if not self.ema_enabled and saved is not None:
            raise ValueError(
                "the checkpoint holds a weight EMA, but train.ema.enabled is false: continuing would drop it. "
                "Pass train.ema.enabled=true as when the run was started (`ncm-train export --weights raw` exports "
                "the raw weights of such a run)")
        if saved is not None and self.processes.is_main:
            self.weight_ema = self._new_weight_ema(saved)

    def training_module(self) -> torch.nn.Module:
        """The model, or with `train.level_attention`, `train.flex_attention` or `train.loss_chunk_windows` a
        `GeneratorForward` around it (then, with the chunked loss, the forward returns the hidden states:
        `loss_from_hidden`)."""
        if self.attention == "default" and not self.loss_chunk_windows:
            return self.model
        self.loss_from_hidden = self.loss_chunk_windows > 0
        return GeneratorForward(self.model, self.device, attention=self.attention,
                                return_hidden=self.loss_from_hidden, conditional=self.continuation)

    def host_batch(self, step: int, micro: int, batch_size: int) -> tuple[torch.Tensor | None, ...]:
        """Micro-batch `micro` of update `step` in host memory: its token windows (or with a codes cache the cached
        codes of the same windows) and its corruption draws (`corruption_replacements`, None without corruption).
        With continuation the prompts of the same pairs come first: (prompts, successor windows or their codes,
        corruption draws).
        Depends on nothing but its arguments: the windows are sampled statelessly and the corruption draws come
        from a generator of their own, seeded from (seed, update, micro-batch), so it may run ahead
        (`train.prefetch_batches`) and draws the same numbers as on time."""
        prompts = None
        if self.continuation:
            # the pairs of the same indices `TokenWindows.sample` would draw: prompts, and successors or their codes
            indices = self.train_indices(step, micro, batch_size)
            prompts = torch.from_numpy(self.train_windows.prompts(indices))
            data = torch.from_numpy(self.train_windows.get(indices) if self.train_codes is None
                                    else self.train_codes.get(indices))
        elif self.train_codes is None:
            data = super().host_batch(step, micro, batch_size)
        else:
            data = torch.from_numpy(self.train_codes.get(self.train_indices(step, micro, batch_size)))
        replacements = None
        if any(rate > 0.0 for rate in self.rates):
            noise = cpu_generator(int(self.config.seed), STREAM_CORRUPTION, step, micro)
            # several processes: this process's rows of the corruption of the whole micro-batch
            rows = None
            if self.processes.enabled:
                rows = (self.processes.rank * batch_size, self.processes.world_size * batch_size)
            replacements = corruption_replacements(self.lengths, self.sizes, self.rates, noise, batch_size, rows)
        if self.continuation:
            return prompts, data, replacements
        return data, replacements

    def micro_batch_loss(self, batch: tuple[torch.Tensor, torch.Tensor | None], step: int,
                         micro: int) -> tuple[torch.Tensor, dict]:
        prompts = None
        if self.continuation:
            prompts, data, replacements = batch
        else:
            data, replacements = batch
        make = generator_inputs if self.train_codes is None else generator_inputs_from_codes
        inputs, targets = make(self.vqvae, self.model, data, self.eos_token_id, self.rates, None, None, replacements,
                               prompts=prompts)
        with self.precision.autocast():
            if self.short_prompts:
                # every batch of a run with short prompts carries the mask (all False for full prompts): one graph
                output = self.forward_model(inputs, prefix_pad_mask=prompts == self.prefix_pad_token_id)
            else:
                output = self.forward_model(inputs)
        # the hidden states (a `GeneratorForward` with the chunked loss) or the logits (the model itself; also
        # inside `eager_reference`, the eager model of `ncm-train benchmark --check-grads`)
        if self.loss_from_hidden:
            loss, per_position = chunked_generator_loss(self.model, output, targets, self.weights,
                                                        self.loss_chunk_windows, self.precision.autocast)
        else:
            loss, per_position = generator_loss(output, targets, self.weights)
        by_level = torch.stack([
            chunk.mean() for chunk in torch.split(per_position, self.predicted_lengths)
        ])
        return loss, {"cross_entropy": per_position.mean(), "cross_entropy_by_level": by_level}

    def _validation_batches(self):
        """The validation windows of one evaluation pass, in order (their cached codes with a codes cache)."""
        batch_size, max_windows = int(self.config.eval.batch_size), int(self.config.eval.max_windows)
        if self.valid_codes is None:
            return self.valid_windows.in_order(batch_size, max_windows)
        indices = self.valid_windows.evaluation_indices(max_windows)
        return (self.valid_codes.get(indices[start : start + batch_size])
                for start in range(0, len(indices), batch_size))

    def _validation_metrics(self) -> dict:
        if self.continuation:
            batch_size, max_windows = int(self.config.eval.batch_size), int(self.config.eval.max_windows)
            return continuation_metrics(self.vqvae, self.model, self.valid_windows, self.eos_token_id,
                                        self.precision, batch_size, max_windows, codes=self.valid_codes,
                                        short_windows=max_windows if self.short_prompts else None)
        return generator_metrics(self.vqvae, self.model, self._validation_batches(), self.eos_token_id,
                                 self.precision, encoded=self.valid_codes is not None)

    def evaluate(self) -> dict:
        """Validation cross-entropy of the weights being trained; with a weight EMA also of the averaged
        weights, on the same windows (`valid_cross_entropy_ema`, a second pass). For that pass the average is
        copied into the model and the model's own weights are put back afterwards, bit for bit
        (`WeightEma.swapped_into`). With continuation, the metrics of `continuation_metrics`; the averaged
        weights add their cross-entropy (also after the first level) and their mismatched-prompt cross-entropy. With
        short prompts (`continuation.short_prompt_fraction`) the `valid_short_*` metrics of the short validation pairs
        follow, the averaged weights adding `valid_short_cross_entropy_ema` and its values by prompt length."""
        metrics = self._validation_metrics()
        if self.continuation:
            result = {f"valid_{name}": value for name, value in metrics.items() if name != "predicted_level_lengths"}
        else:
            result = {
                "valid_cross_entropy": metrics["cross_entropy"],
                "valid_cross_entropy_by_level": metrics["cross_entropy_by_level"],
                "valid_windows": metrics["windows"],
            }
        if self.weight_ema is not None:
            with self.weight_ema.swapped_into(self.model):
                averaged = self._validation_metrics()
            result["valid_cross_entropy_ema"] = averaged["cross_entropy"]
            result["valid_cross_entropy_ema_by_level"] = averaged["cross_entropy_by_level"]
            if self.continuation:
                result["valid_cross_entropy_after_first_ema"] = averaged["cross_entropy_after_first"]
                result["valid_mismatched_cross_entropy_ema"] = averaged["mismatched_cross_entropy"]
            if self.short_prompts:
                result["valid_short_cross_entropy_ema"] = averaged["short_cross_entropy"]
                result["valid_short_cross_entropy_by_prompt_length_ema"] = \
                    averaged["short_cross_entropy_by_prompt_length"]
        return result

