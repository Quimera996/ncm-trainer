"""Check a checkpoint directory in the upstream layout: the official one or one we exported.

Tokenizer: exact-token reconstruction accuracy on validation windows (full hierarchy, and cumulative
per level), codebook utilization per level, and per level the entropy of its codes and of a code given
the code to its left (how predictable a level's codes are from their neighbours). Generator (when
`generator.pt` is present): which weights the file says it holds (raw or EMA), and the validation
cross-entropy per level and in total, with clean conditioning.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from ncm_train.checkpoint import load_checkpoint
from ncm_train.conditioning import is_continuation_model, require_supported
from ncm_train.data import open_window_set, open_windows
from ncm_train.evaluation import generator_metrics, stored_utilization, tokenizer_metrics
from ncm_train.export import (
    FINGERPRINT_KEY,
    GENERATOR_FILE,
    TOKENIZER_FILE,
    WEIGHTS_EMA_KEY,
    WEIGHTS_KEY,
    ema_text,
)
from ncm_train.generator_trainer import load_frozen_tokenizer
from ncm_train.runtime import pick_device, pick_precision
from ncm_train.upstream import build_generator, level_lengths, use_upstream


def load_generator(checkpoint_dir: Path, vqvae: torch.nn.Module, device: torch.device):
    """Load `generator.pt` on top of an already loaded tokenizer; None when the file is absent."""
    path = Path(checkpoint_dir) / GENERATOR_FILE
    if not path.is_file():
        return None, None
    checkpoint = load_checkpoint(path)
    if (checkpoint["inference"]["config"]["model"] or {}).get("arch") == "ncm-repo":
        raise ValueError(f"{path} holds an ncm-repo generator (M3): this command measures upstream-architecture "
                         f"generators only; sample it with `ncm-train continue`")
    model = build_generator(vqvae, checkpoint["inference"]["config"]["model"]).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval(), checkpoint["inference"]


def run_check(checkpoint_dir: str | Path, data_config, *, device: str = "auto", precision: str = "fp32",
              max_windows: int = 0, generator_windows: int = 0, batch_size: int = 16,
              upstream_path: str | None = None, ignore_pad: bool = True) -> dict:
    """Compute the metrics on the first validation windows of `data_config` (0 windows = all of them).

    `data_config` is the `data` block of a finalized training config, so the window set is the one
    that config trains on. The tokenizer is measured on those windows; with `ignore_pad` (the
    config's `train.ignore_pad_in_loss`) positions holding the pad token are left out of accuracy and
    cross-entropy, as in training. The generator is trained on full windows only, so when
    `data_config` pads short stories the generator is measured on the same window set with short
    stories left out.

    Memory grows with `batch_size`: the generator's attention alone takes about 125 MB per window at
    TinyStories size, so 16 windows need about 3 GB.
    """
    use_upstream(upstream_path)
    checkpoint_dir = Path(checkpoint_dir)
    torch_device = pick_device(device)
    vqvae, _, fingerprint = load_frozen_tokenizer(checkpoint_dir / TOKENIZER_FILE, torch_device)
    windows = open_window_set(data_config, "valid", int(vqvae.context_length))  # .bin files or data.packed
    generator_windows_set = windows
    if windows.spec.mode == "story_start" and windows.spec.short_stories == "pad":
        full_only = OmegaConf.merge(data_config, {"window": {"short_stories": "skip"}})
        generator_windows_set = open_windows(full_only, "valid", int(vqvae.context_length))
    pad = data_config.get("pad_token_id")
    # Everything that can refuse the directory comes before the passes over the data, so a refusal
    # costs seconds and no numbers are computed only to be thrown away.
    model, inference = load_generator(checkpoint_dir, vqvae, torch_device)
    pairing = None
    if model is not None:
        recorded = inference.get(FINGERPRINT_KEY)
        if recorded is not None and recorded != fingerprint:
            raise ValueError(
                f"{checkpoint_dir / GENERATOR_FILE} was trained on another tokenizer than the "
                f"{TOKENIZER_FILE} next to it (recorded fingerprint {recorded[:12]}, this tokenizer "
                f"{fingerprint[:12]}). The two files do not belong together."
            )
        pairing = "matches" if recorded is not None else "not recorded"
        # upstream's other conditional models (XSum, Sudoku, WMT14): require_supported refuses them
        if is_continuation_model(model.predict_level0, model.prefix_len, vqvae.context_length):
            raise ValueError(f"{checkpoint_dir / GENERATOR_FILE} is a continuation model (prefix_len "
                             f"{model.prefix_len}): `ncm-train check` measures unconditional generators; use "
                             f"`ncm-train continue-eval`")
        require_supported(model)
    result = {
        "checkpoint_dir": str(checkpoint_dir),
        "device": str(torch_device),
        "level_lengths": level_lengths(vqvae),
        "window_mode": f"{windows.spec.mode}/{windows.spec.short_stories}",
        "tokenizer": tokenizer_metrics(
            vqvae, windows.in_order(batch_size, max_windows),
            ignore_token_id=int(pad) if ignore_pad and pad is not None else None, code_entropy=True),
        "tokenizer_training_utilization": stored_utilization(vqvae),
    }
    if model is not None:
        result["tokenizer_pairing"] = pairing
        spec = generator_windows_set.spec
        result["generator_window_mode"] = f"{spec.mode}/{spec.short_stories}"
        result["generator"] = generator_metrics(
            vqvae, model, generator_windows_set.in_order(batch_size, generator_windows),
            int(data_config.eos_token_id), pick_precision(precision, torch_device),
        )
        unigram = inference.get("level0_unigram")
        if unigram is not None:
            result["generator"]["level0_unigram_support"] = int((unigram > 0).sum())
        # which weights the file says it holds: raw, ema, or not recorded (the official file, older exports)
        result["generator"]["weights"] = inference.get(WEIGHTS_KEY, "not recorded")
        if inference.get(WEIGHTS_EMA_KEY):
            result["generator"]["weights_ema"] = dict(inference[WEIGHTS_EMA_KEY])
    return result


def _percent(values) -> str:
    return " ".join(f"{100 * v:6.2f}" for v in values)


def _nats(values) -> str:
    """One number per level; a level that has none (one code per window: no left neighbour) shows a dash."""
    return " ".join("     -" if v is None else f"{v:6.3f}" for v in values)


def format_report(result: dict) -> str:
    tokenizer = result["tokenizer"]
    lines = [
        f"checkpoint        {result['checkpoint_dir']}",
        f"device            {result['device']}",
        f"level lengths     {' '.join(f'{n:6d}' for n in result['level_lengths'])}",
        "",
        f"TOKENIZER ({tokenizer['windows']} windows, {result['window_mode']}; {tokenizer['positions']} text "
        f"positions counted, {tokenizer['ignored_positions']} pad positions left out)",
        f"  reconstruction accuracy, full hierarchy   {100 * tokenizer['accuracy']:.4f} %",
        f"  token cross-entropy, full hierarchy       {tokenizer['cross_entropy']:.5f}",
        f"  accuracy, levels 1..k decoded (%)         {_percent(tokenizer['accuracy_by_level'])}",
        f"  codebook utilization on these windows (%) {_percent(tokenizer['utilization_by_level'])}",
        f"    mean over levels                        {100 * tokenizer['utilization_mean']:.2f} %",
        f"  code perplexity / codebook size (%)       {_percent(tokenizer['perplexity_by_level'])}",
        f"    mean over levels                        {100 * tokenizer['perplexity_mean']:.2f} %",
    ]
    if "code_entropy_given_left_by_level" in tokenizer:
        lines += [
            f"  code entropy (nats)                       {_nats(tokenizer['code_entropy_by_level'])}",
            f"  code entropy given left neighbour (nats)  {_nats(tokenizer['code_entropy_given_left_by_level'])}",
            "    (from pair counts on these windows: biased low on few windows, compare on the same windows only)",
        ]
    stored = result.get("tokenizer_training_utilization")
    if stored:
        lines += [
            f"  codebook entries hit in training (%)      {_percent(stored['utilization_by_level'])}",
            f"    mean over levels                        {100 * stored['utilization_mean']:.2f} %",
        ]
    generator = result.get("generator")
    if generator:
        by_level = " ".join(f"{v:6.3f}" for v in generator["cross_entropy_by_level"])
        weights = str(generator.get("weights", "not recorded"))
        if generator.get("weights_ema"):
            weights += f" ({ema_text(generator['weights_ema'])})"
        lines += [
            "",
            f"GENERATOR ({generator['windows']} windows, {result['generator_window_mode']}; clean conditioning, "
            f"levels 2..K)",
            f"  trained on the tokenizer.pt next to it    {result['tokenizer_pairing']}",
            f"  weights in generator.pt                   {weights}",
            f"  validation cross-entropy, all positions   {generator['cross_entropy']:.4f}",
            f"  cross-entropy by level                    {by_level}",
            f"  top-1 code accuracy by level (%)          {_percent(generator['accuracy_by_level'])}",
        ]
        if "level0_unigram_support" in generator:
            lines.append(f"  first-level unigram: codes in use         {generator['level0_unigram_support']}")
    else:
        lines += ["", "GENERATOR  no generator.pt in this directory"]
    return "\n".join(lines)


def write_report(result: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
