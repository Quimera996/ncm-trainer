"""Continuation: write the window that follows a prompt window, and measure how well it is done.

A continuation generator (config `continuation.enabled`) has the prompt window's tokens as its prefix
(`model.prefix_len` = the window length) and predicts every level of the next window, the first one included
(`model.predict_level0`). Its export is a normal upstream checkpoint directory, so upstream's own `Generator`
samples it: `generate(None, prompt_tokens)`.

`continue_prompt`   `ncm-train continue`: tokenize a text, keep its last window as the prompt, sample the next
                    window (or several, each prompted by the one before) and decode it.
`continue_jsonl`    `ncm-train continue --prompts-jsonl`: the same for every prompt of a JSONL file (one JSON object
                    per line with at least `name` and `prompt`, as MultiPL-E's problems), written as JSONL
                    `{"name": ..., "completions": [...]}`: the decoded continuations alone, without the prompt.
`evaluate_export`   `ncm-train continue-eval`: on the validation pairs of a config, the cross-entropy of the next
                    window given its prompt (and given a mismatched prompt), the same windows under an unconditional
                    generator (`--baseline`), and how close a greedy continuation comes to the real next window.

An export of the M3 generator (`model.arch: ncm-repo`) loads as our own runtime instead (`repo_runtime.RepoRuntime`):
its prompt is the whole text up to the model's context (8,064 tokens at 8k), never padded, each window appended to it;
one EOS only for a file start (`file_start`: file = EOS, none = no head), as every file, repo or document starts in
training, optionally followed by the file's path header. `continue_prompt`, `continue_jsonl` and the ruby-eval models
take both kinds; `continue-eval` measures upstream-architecture models only.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf


@contextlib.contextmanager
def _upstream_device(device: torch.device):
    """Upstream's loaders pick their device from $NCM_DEVICE; set it for the block."""
    before = os.environ.get("NCM_DEVICE")
    os.environ["NCM_DEVICE"] = str(device)
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("NCM_DEVICE", None)
        else:
            os.environ["NCM_DEVICE"] = before


def load_runtime(checkpoint_dir: str | Path, device: str = "auto", precision: str = "fp32"):
    """The export loaded by upstream's own inference class (`utils.generation.Generator`): no compile, no CUDA
    graphs, a key/value cache. Refuses a model that is not a continuation model, and one whose
    `model.prefix_pad_token_id` is set to another id than the tokenizer's pad token (upstream masks every prompt
    position holding that id, so prompts holding it would be masked). An export without a
    `model.prefix_pad_token_id` loads, and its prompts are refused when they need padding (`require_prompt_pad`):
    full-window prompts need no mask."""
    from ncm_train.conditioning import is_continuation_model
    from ncm_train.runtime import pick_device
    from ncm_train.upstream import use_upstream

    use_upstream()
    from utils.generation import Generator

    from ncm_train.repo_runtime import is_repo_config, load_repo_runtime

    checkpoint_dir = Path(checkpoint_dir)
    config = OmegaConf.load(checkpoint_dir / "config.yaml")
    if is_repo_config(config):  # the M3 generator: our own runtime (upstream's Generator cannot run it)
        with contextlib.redirect_stdout(sys.stderr):
            return load_repo_runtime(checkpoint_dir, device, precision)
    if not config.model.get("predict_level0", False) or int(config.model.prefix_len) < 2:
        raise ValueError(f"{checkpoint_dir} holds an unconditional generator (model.prefix_len "
                         f"{config.model.prefix_len}); continuation needs a model trained with continuation.enabled")
    window = int(config.tokenizer.vqvae.context_length)
    if not is_continuation_model(config.model.predict_level0, config.model.prefix_len, window):
        raise ValueError(f"{checkpoint_dir} holds a conditional model whose prefix (model.prefix_len "
                         f"{config.model.prefix_len}) is not one tokenizer window ({window} tokens): not a "
                         f"continuation model trained with continuation.enabled (as upstream's WMT14); use upstream "
                         f"generate.py")
    options = argparse.Namespace(precision=precision, kv_cache=True, resize_matmul=False, compile=False,
                                 cuda_graphs=False)
    # upstream's loader prints parameter counts: to stderr, so stdout holds the results alone
    with _upstream_device(pick_device(device)), contextlib.redirect_stdout(sys.stderr):
        runtime = Generator(config, checkpoint_dir, options)
    prefix_pad = config.model.get("prefix_pad_token_id")
    runtime.prompt_pad_problem = None
    # a short prompt is padded with the tokenizer's pad; upstream masks prompt positions holding prefix_pad_token_id
    if prefix_pad is not None and int(prefix_pad) != runtime.pad:
        raise ValueError(f"{checkpoint_dir}: model.prefix_pad_token_id ({prefix_pad}) is not the tokenizer's pad token "
                         f"({runtime.pad}): short prompts would not be masked, and prompts holding {prefix_pad} "
                         f"would be")
    if prefix_pad is None:
        runtime.prompt_pad_problem = (f"{checkpoint_dir}: model.prefix_pad_token_id ({prefix_pad}) is not the "
                                      f"tokenizer's pad token ({runtime.pad}): short prompts would not be masked")
    runtime.provenance = export_provenance(checkpoint_dir, config)
    runtime.provenance.update(device=str(runtime.device), precision="bf16" if runtime._use_bf16 else "fp32")
    return runtime


def export_provenance(checkpoint_dir: Path, config) -> dict:
    """Which export the samples come from: its directory and which weights its `generator.pt` holds (`inference.
    weights`, `ema` or `raw`, as `ncm-train export` writes it; 'not recorded' in an export that does not say, as the
    official files) with the EMA's record, and for a model trained with short prompts their record (`short_prompts`,
    absent otherwise). Read memory-mapped: only the `inference` block is touched."""
    from ncm_train.export import SHORT_PROMPTS_KEY, WEIGHTS_EMA_KEY, WEIGHTS_KEY

    path = checkpoint_dir / config.checkpoints.generator
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError:  # a file in torch's legacy (non-zip) format cannot be memory-mapped
        payload = torch.load(path, map_location="cpu", weights_only=True)
    inference = payload.get("inference") or {}
    provenance = {"checkpoint_dir": str(checkpoint_dir), "weights": inference.get(WEIGHTS_KEY) or "not recorded",
                  "weights_ema": inference.get(WEIGHTS_EMA_KEY)}
    if inference.get(SHORT_PROMPTS_KEY) is not None:
        provenance["short_prompts"] = dict(inference[SHORT_PROMPTS_KEY])
    return provenance


def prompt_window(ids: list[int], length: int, pad: int,
                  short_prompts: dict | None = None) -> tuple[list[int], str | None]:
    """The prompt the model is given: the last `length` tokens, or all of them padded at the end with `pad`. A note
    comes with a padded prompt the model was not trained on: any, for a model trained on full prompt windows only;
    one under `min_prompt_tokens` for a model trained with short prompts (`short_prompts`, the export's record)."""
    if len(ids) >= length:
        return list(ids[-length:]), None
    padded = list(ids) + [pad] * (length - len(ids))
    if short_prompts is None:
        note = (f"the prompt has {len(ids)} tokens, fewer than the {length} the model was trained with; it is padded "
                f"at the end and the result may be worse")
    elif len(ids) < int(short_prompts["min_prompt_tokens"]):
        note = (f"the prompt has {len(ids)} tokens, fewer than the {short_prompts['min_prompt_tokens']} of the "
                f"shortest prompts the model was trained with; it is padded at the end and the result may be worse")
    else:
        note = None
    return padded, note


def require_prompt_pad(runtime, ids: list[int], length: int) -> None:
    """Refuse a prompt shorter than the window (`length`) when the export cannot mask its padding (`load_runtime`'s
    `prompt_pad_problem`); a full-window prompt is never padded."""
    problem = getattr(runtime, "prompt_pad_problem", None)
    if problem is not None and len(ids) < length:
        raise ValueError(problem)


def smallest_codebook(model) -> int:
    """How many codes the smallest of the model's output heads chooses from: every level's head (`vocab_sizes`)
    and, in a conditional model, the first level's own head (`predict_level0`), over the tokenizer's first
    codebook. Upstream's top-k sampling (`torch.topk`) fails on a head with fewer codes than k."""
    from ncm_train.repo_model import NcmRepoModel
    from ncm_train.upstream import codebook_sizes

    if isinstance(model, NcmRepoModel):  # level 0's head and the tied heads of levels 1 .. K-1: every codebook
        return min(codebook_sizes(model.vqvae_local[0]))
    sizes = [int(size) for size in model.vocab_sizes]
    if getattr(model, "predict_level0", False):
        sizes.append(int(model.vqvae_local[0].vq.vqvae_vocab_sizes[0]))
    return min(sizes)


def set_sampling(runtime, temperature: float | None, top_k: int | None, top_p: float | None) -> dict:
    """Override the export's sampling settings where given; returns the settings in use."""
    if temperature is not None and not temperature >= 0:
        raise ValueError(f"temperature must be >= 0 (0 = greedy), got {temperature}")
    if top_k is not None and top_k < 0:
        raise ValueError(f"top-k must be >= 0 (0 = all), got {top_k}")
    if top_k is not None and top_k > (smallest := smallest_codebook(runtime.model)):
        raise ValueError(f"top-k must be at most {smallest}, the codes of the model's smallest codebook, got {top_k}")
    if top_p is not None and not 0 < top_p <= 1:
        raise ValueError(f"top-p must be in (0, 1], got {top_p}")
    for name, value in (("temperature", temperature), ("top_k", top_k), ("top_p", top_p)):
        if value is not None:
            runtime.sampling[name] = value
    return {key: runtime.sampling[key] for key in ("temperature", "top_k", "top_p")}


_set_sampling = set_sampling  # the old name


def prompt_capacity(runtime) -> int:
    """The most prompt tokens the model is given: M2's prompt window (`model.prefix_len`), or an ncm-repo model's
    context (`max_context` minus one window)."""
    from ncm_train.repo_runtime import is_repo_runtime

    return int(runtime.capacity) if is_repo_runtime(runtime) else int(runtime.config.model.prefix_len)


def set_file_start(runtime, file_start: str | None, default: str) -> str | None:
    """What the prompts start with (`repo_runtime.FILE_STARTS`: file = EOS, none = no head): `file_start` when
    given, else `default`. ncm-repo models only; giving it for another model is refused (M2 prompts are a window and
    never got one). Returns the setting in use (None for an M2 runtime); the runtime's provenance records it, so the
    commands' summaries do."""
    from ncm_train.repo_runtime import FILE_STARTS, is_repo_runtime

    if not is_repo_runtime(runtime):
        if file_start is not None:
            raise ValueError("--file-start applies to ncm-repo models only")
        return None
    mode = default if file_start is None else file_start
    if mode not in FILE_STARTS:
        raise ValueError(f"--file-start must be one of {', '.join(FILE_STARTS)}, got {mode!r}")
    runtime.file_start = mode
    runtime.provenance["file_start"] = runtime.file_start
    return runtime.file_start


def repo_prompt(runtime, ids: list[int]) -> tuple[list[int], str | None]:
    """An ncm-repo prompt as the model is given it: its last `capacity` tokens, with a note when it was cut."""
    fitted, cut = runtime.generator.fit_ids(ids)
    note = (f"the prompt has {len(ids)} tokens, more than the {runtime.capacity} the model reads; its first "
            f"{len(ids) - runtime.capacity} are left out") if cut else None
    return fitted, note


@torch.no_grad()
def _sample_windows(runtime, prompt: list[int], samples: int, windows: int, batch_size: int | None) -> list[list[int]]:
    """The token ids `samples` continuations of the prompt window `prompt` write: `windows` windows each, every
    window prompted by the window before it; a sample stops at its end-of-story token (kept). Samples are drawn
    `batch_size` at a time (None = all at once), in order, from torch's global generator: the caller seeds it."""
    from ncm_train.repo_runtime import is_repo_runtime

    if is_repo_runtime(runtime):  # the whole prompt, each window appended to it (no window cut)
        return runtime.continue_ids(prompt, samples, windows, batch_size)
    length = int(runtime.config.model.prefix_len)
    step = samples if batch_size is None else int(batch_size)
    written: list[list[int]] = []
    for first in range(0, samples, step):
        count = min(step, samples - first)
        histories = [list(prompt) for _ in range(count)]
        rows: list[list[int]] = [[] for _ in range(count)]
        open_rows = list(range(count))
        for _ in range(windows):
            if not open_rows:
                break
            prefix = torch.tensor([histories[row][-length:] for row in open_rows], dtype=torch.long,
                                  device=runtime.device)
            tokens = runtime.generate_tokens(prefix, None).tolist()
            still_open = []
            for row, window in zip(open_rows, tokens, strict=True):
                if runtime.eos in window:
                    rows[row] += window[: window.index(runtime.eos) + 1]
                    continue
                rows[row] += window
                histories[row] += window
                still_open.append(row)
            open_rows = still_open
        written += rows
    return written


@torch.no_grad()
def continue_prompt(runtime, text: str, samples: int = 1, windows: int = 1, seed: int = 7,
                    temperature: float | None = None, top_k: int | None = None, top_p: float | None = None,
                    batch_size: int | None = None, file_start: str | None = None, path: str | None = None) -> dict:
    """Continue `text`: `samples` continuations of `windows` windows each, every window prompted by the window
    before it (the text's last window first); a sample stops at its end-of-story token. Sampling settings default
    to the export's `generation` block; temperature 0 is greedy. `batch_size`: samples drawn at a time (None = all
    at once). An empty prompt (no tokens) is refused before any sampling.

    An ncm-repo model is prompted with the whole text (up to its context) and every window it writes; `file_start`
    (`file`: EOS, `none`: the default) puts the EOS a file start has in training before the text, and `path` the
    file's path header after it (with `path` the default is `file`). Both are refused for an
    M2 model. `prompt_tokens` counts the head (`head_tokens` of them)."""
    from ncm_train.repo_runtime import is_repo_runtime

    repo = is_repo_runtime(runtime)
    if path is not None and not repo:
        raise ValueError("--path applies to ncm-repo models only")
    if path is not None and file_start == "none":
        raise ValueError("a path header follows the EOS of a file start: --path cannot go with --file-start none")
    set_file_start(runtime, file_start, default="file" if path is not None else "none")
    length = prompt_capacity(runtime)
    sampling = set_sampling(runtime, temperature, top_k, top_p)
    head = runtime.prompt_head(path=path) if repo else []
    text_ids = runtime.tokenizer.pre_tokenizer.encode(text)
    if not text_ids:  # as `continue_prompts` refuses an empty prompt of a --prompts-jsonl file
        raise ValueError("prompt is empty")
    ids = head + list(text_ids)
    if repo:
        prompt, note = repo_prompt(runtime, ids)
    else:
        require_prompt_pad(runtime, ids, length)
        prompt, note = prompt_window(ids, length, runtime.pad,
                                     getattr(runtime, "provenance", {}).get("short_prompts"))
    torch.manual_seed(seed)
    written = _sample_windows(runtime, prompt, samples, windows, batch_size)
    return {
        **getattr(runtime, "provenance", {}),
        "prompt": runtime.decode(prompt, cut_at_eos=False),
        "prompt_tokens": len(ids),
        "note": note,
        "sampling": sampling,
        **({"file_start": runtime.file_start, "path": path, "head_tokens": len(head)} if repo else {}),
        "continuations": [{"text": runtime.decode(row), "token_ids": row} for row in written],
    }


# --- many prompts (`ncm-train continue --prompts-jsonl`), e.g. MultiPL-E problems for pass@k ------------------------


def read_prompts(path: str | Path) -> list[dict]:
    """The prompts of a JSONL file: one JSON object per line with a `name` and a `prompt` (strings; other keys are
    ignored, as the rest of a MultiPL-E problem). Names must be unique; blank lines are skipped."""
    path = Path(path)
    prompts, seen = [], set()
    # lines end at "\n" only: str.splitlines() would also break at U+2028, U+0085, ... inside a JSON string
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{number}: not JSON ({error.msg})") from None
        if not isinstance(row, dict) or not isinstance(row.get("name"), str) or not isinstance(row.get("prompt"), str):
            raise ValueError(f"{path}:{number}: needs a JSON object with string fields name and prompt")
        if row["name"] in seen:
            raise ValueError(f"{path}:{number}: name {row['name']!r} given twice")
        seen.add(row["name"])
        prompts.append({"name": row["name"], "prompt": row["prompt"]})
    if not prompts:
        raise ValueError(f"{path}: no prompts")
    return prompts


def prompt_seed(seed: int, name: str) -> int:
    """The seed of one prompt's samples: from `seed` and the prompt's name, so a prompt gets the same samples
    whatever else the file holds and in whatever order."""
    return int.from_bytes(hashlib.sha256(f"{int(seed)}\0{name}".encode()).digest()[:8], "little") & (2**63 - 1)


def split_trailing_whitespace(text: str) -> tuple[str, str]:
    """`text` without its trailing whitespace, and that whitespace. The pre-tokenizer joins a line break with the
    indentation after it (`\\s+(?!\\S)`), so in training a method body starts with one "\\n    " token; a prompt
    that ends in "\\n" (every MultiPL-E prompt) would end in a lone "\\n" token, a context the model rarely saw
    followed by code."""
    stripped = text.rstrip()
    return stripped, text[len(stripped):]


def heal_completion(text: str, suffix: str) -> tuple[str, bool]:
    """The completion of a prompt whose trailing whitespace `suffix` was held back from the model: the model's text
    minus that whitespace, so that prompt + completion is the model's text. False when the model's text does not
    start with it (e.g. it wrote "end" or "\\n\\n" right after the signature): the text is then kept as written,
    after the prompt's own whitespace. An empty text (the model stopped at once) is no mismatch."""
    if text.startswith(suffix):
        return text[len(suffix):], True
    return text, not text


FIT_RULES = ("tokens", "comments")
_DEF_LINE = re.compile(r"^\s*def\s")


def fit_prompt(text: str, encode, length: int, rule: str = "tokens") -> tuple[list[int], dict]:
    """The token ids of a prompt `text` (its trailing whitespace already held back) for a window of `length` tokens,
    and how it was fitted. `rule`:

    tokens    the text's ids; a longer prompt is cut to its last `length` tokens by `prompt_window` (as before)
    comments  while it is over `length` tokens, whole comment lines are dropped from the top, keeping the `def` line
              (the last line starting with `def`) and at least one line above it, as the M2.1 data builder fits a
              function prompt (`m21.pairs.fit_function`); still too long, the token cut as `tokens`

    The record: {"rule": "whole" (it fits), "comments" (lines dropped) or "last tokens" (cut by tokens),
    "prompt_tokens": the text's own count, "dropped_lines": lines dropped from the top}. Results of the two rules
    differ for long prompts only; compare runs made with the same rule."""
    if rule not in FIT_RULES:
        raise ValueError(f"the prompt fit rule must be one of {', '.join(FIT_RULES)}, got {rule!r}")
    ids = list(encode(text))
    record = {"rule": "whole", "prompt_tokens": len(ids), "dropped_lines": 0}
    if len(ids) <= length:
        return ids, record
    if rule == "comments":
        lines = text.split("\n")
        definition = next((i for i in range(len(lines) - 1, -1, -1) if _DEF_LINE.match(lines[i])), len(lines) - 1)
        for drop in range(1, definition):  # at least one line above the def line stays
            fitted = list(encode("\n".join(lines[drop:])))
            if len(fitted) <= length:
                return fitted, {**record, "rule": "comments", "dropped_lines": drop}
    return ids, {**record, "rule": "last tokens"}


def continue_jsonl(runtime, prompts: list[dict], samples: int, windows: int = 1, seed: int = 7,
                   temperature: float | None = None, top_k: int | None = None, top_p: float | None = None,
                   batch_size: int | None = None, fit: str = "tokens",
                   file_start: str | None = None) -> Iterator[dict]:
    """Continue every prompt of `prompts` (`read_prompts`): yields one record per prompt, in order,

        {"name", "completions": [decoded text of each sample's windows, without the prompt],
         "prompt_tokens": tokens of the prompt given to the model, "padded": whether it was shorter than a window,
         "whitespace_mismatch": samples whose text does not start with the prompt's trailing whitespace}

    the JSONL line `ncm-m2-eval passk` (and MultiPL-E's own format) reads: the completion is appended to the prompt
    exactly as given. The prompt's trailing whitespace (the "\\n" after a signature) is held back from the model
    and taken off the front of each sample's text (`split_trailing_whitespace`, `heal_completion`). A prompt
    shorter than the window is padded at the end, as `continue_prompt` does (and as `continuation.
    short_prompt_fraction` trains short prompts, cut at a line end with that whitespace after the cut, so the
    successor starts with it). Each prompt's samples are seeded with `prompt_seed(seed, name)`: the same seed,
    batch size and device give the same completions (the batch size changes the samples).

    The sampling settings and every prompt are checked here, before the first record is asked for, so a bad
    setting or an empty prompt fails before any output is written. `fit`: how a prompt over the window is fitted
    (`fit_prompt`); with `comments` each record also holds `prompt_fit` (the default, `tokens`, writes the records of
    before, unchanged).

    An ncm-repo model reads each prompt whole (up to its context, never padded: `padded` is always false), after the
    file-start head of `file_start` (default `file`: a MultiPL-E prompt is a standalone file, so one EOS as before
    every file, repo or document in training); each record then also holds `head_tokens`, the part of
    `prompt_tokens` that is the head.
    `file_start` is refused for an M2 model."""
    from ncm_train.repo_runtime import is_repo_runtime

    repo = is_repo_runtime(runtime)
    set_file_start(runtime, file_start, default="file")
    length = prompt_capacity(runtime)
    set_sampling(runtime, temperature, top_k, top_p)
    head = runtime.prompt_head() if repo else []
    encode = runtime.tokenizer.pre_tokenizer.encode
    encoded = []
    for item in prompts:
        text, suffix = split_trailing_whitespace(item["prompt"])
        ids, fitted = fit_prompt(text, lambda part: head + list(encode(part)), length, fit)
        if len(ids) == len(head):  # no text tokens
            raise ValueError(f"prompt {item['name']!r} is empty")
        require_prompt_pad(runtime, ids, length)
        encoded.append((item["name"], ids, suffix, fitted))

    @torch.no_grad()
    def records() -> Iterator[dict]:
        for name, ids, suffix, fitted in encoded:
            prompt = repo_prompt(runtime, ids)[0] if repo else prompt_window(ids, length, runtime.pad)[0]
            torch.manual_seed(prompt_seed(seed, name))
            written = _sample_windows(runtime, prompt, samples, windows, batch_size)
            healed = [heal_completion(runtime.decode(row), suffix) for row in written]
            record = {"name": name, "completions": [text for text, _ in healed],
                      "prompt_tokens": fitted["prompt_tokens"], "padded": not repo and len(ids) < length,
                      "whitespace_mismatch": sum(not aligned for _, aligned in healed)}
            if repo:
                record["head_tokens"] = len(head)
            if fit != "tokens":
                record["prompt_fit"] = {**fitted, "tokens_given": min(len(ids), length)}
            yield record

    return records()


def edit_distance(first: list[int], second: list[int]) -> int:
    """Levenshtein distance between two token sequences (insertions, deletions, substitutions)."""
    previous = list(range(len(second) + 1))
    for i, a in enumerate(first, 1):
        current = [i]
        for j, b in enumerate(second, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def compare_tokens(generated: np.ndarray, reference: np.ndarray, real: np.ndarray, eos: int) -> dict:
    """How close generated windows come to the real ones, on each reference's own tokens (`real` of them, its
    end-of-story token included; padding is not compared). A generated window is cut after its first
    end-of-story token for the edit distance.

    exact_match     share of windows equal to the reference on all its tokens
    token_accuracy  share of the reference's tokens matched at the same position
    edit_distance   token edit distance divided by the reference's length (0 = equal), mean over windows"""
    exact, matched, distances, total = 0, 0, [], 0
    for row, ref, count in zip(generated, reference, real, strict=True):
        count = int(count)
        same = row[:count] == ref[:count]
        exact += int(same.all())
        matched += int(same.sum())
        total += count
        cut = row.tolist()
        if eos in cut:
            cut = cut[: cut.index(eos) + 1]
        distances.append(edit_distance(cut, ref[:count].tolist()) / count)
    return {"exact_match": exact / len(real), "token_accuracy": matched / total,
            "edit_distance": float(np.mean(distances))}


@torch.no_grad()
def _greedy_tokens(model, vqvae, prompts: torch.Tensor, first: torch.Tensor | None = None) -> torch.Tensor:
    """Greedy windows: every level's most likely codes (`first`: given first-level codes, for an unconditional
    model), decoded to the most likely tokens."""
    _, latent = model.generate(first, prompts, temperature=0, top_k=0, top_p=1.0, use_kv_cache=True,
                               return_latent=True)
    return vqvae.decoder(latent).argmax(dim=-1)


def _load_baseline(given: Path, vqvae, device: torch.device, fingerprint: str, checkpoint_dir: Path):
    """The unconditional generator of `--baseline`: an export directory (its `generator.pt`) or a generator file of
    an export, loaded from exactly that file. Returns the model, its `inference` block and the file. A missing file,
    one that is not an exported generator (no `inference` block, as a training checkpoint) or one trained on another
    tokenizer than `fingerprint` (checked before the model is built) is a ValueError."""
    import pickle

    from ncm_train.checkpoint import load_checkpoint
    from ncm_train.export import FINGERPRINT_KEY, GENERATOR_FILE
    from ncm_train.upstream import build_generator

    path = given / GENERATOR_FILE if given.is_dir() else given
    if not path.is_file():
        raise ValueError(f"--baseline {given}: no {GENERATOR_FILE} there; give the export directory of an "
                         f"unconditional generator or its {GENERATOR_FILE}")
    try:
        checkpoint = load_checkpoint(path)
    except (RuntimeError, pickle.UnpicklingError, EOFError) as error:
        raise ValueError(f"--baseline {path} is not an exported generator: {error}") from error
    inference = checkpoint.get("inference") if isinstance(checkpoint, dict) else None
    if not isinstance(inference, dict) or "model" not in checkpoint or "model" not in (inference.get("config") or {}):
        raise ValueError(f"--baseline {path} is not an exported generator (no inference block: a training checkpoint? "
                         f"export it with ncm-train export)")
    recorded = inference.get(FINGERPRINT_KEY)
    if recorded is not None and recorded != fingerprint:
        raise ValueError(f"--baseline {path} was trained on another tokenizer than {checkpoint_dir}'s")
    model = build_generator(vqvae, inference["config"]["model"]).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval(), inference, path


def evaluate_export(checkpoint_dir: str | Path, config, baseline: str | Path | None = None, max_windows: int = 256,
                    greedy_windows: int = 64, batch_size: int = 16, device: str = "auto",
                    precision: str = "fp32") -> dict:
    """`ncm-train continue-eval`: the continuation metrics of an exported continuation model on the validation pairs
    of `config` (a continuation config: its data and pairing), with an unconditional export as `baseline`.

    continuation     `evaluation.continuation_metrics` on the first `max_windows` pairs, and on the first
                     `max_windows` short pairs (`short_*`: a file's first tokens as a padded prompt, cut by the config's
                     `continuation.min_prompt_tokens` and `short_prompt_line_end`, whatever its
                     `short_prompt_fraction`), by prompt length too; the cuts are fixed (`data.SHORT_PROMPT_SEED`)
    baseline         the same successor windows under the unconditional generator: its cross-entropy of levels
                     2..K (compare `continuation.cross_entropy_after_first`) and of the first level under its
                     unigram (compare `continuation.cross_entropy_by_level[0]`)
    greedy           on the first `greedy_windows` pairs: the greedy continuation against the real next window
                     (`compare_tokens`), the codec's own reconstruction of that window (the best any generator of
                     this tokenizer can do), and with a baseline its greedy window (most likely first code)
    """
    from ncm_train.check import load_generator
    from ncm_train.conditioning import is_continuation_model, require_supported
    from ncm_train.data import generator_windows, tokenizer_vocab
    from ncm_train.evaluation import continuation_metrics, generator_metrics
    from ncm_train.export import FINGERPRINT_KEY, GENERATOR_FILE, TOKENIZER_FILE, WEIGHTS_EMA_KEY, WEIGHTS_KEY
    from ncm_train.generator_trainer import load_frozen_tokenizer
    from ncm_train.pairs import PromptPairs
    from ncm_train.runtime import pick_device, pick_precision
    from ncm_train.upstream import encode_codes, level_lengths, use_upstream

    if not config.continuation.enabled:
        raise ValueError("continue-eval needs a continuation config (continuation.enabled: true): its validation "
                         "pairs are measured")
    use_upstream(config.upstream.path)
    checkpoint_dir = Path(checkpoint_dir)
    torch_device = pick_device(device)
    numbers = pick_precision(precision, torch_device)
    vqvae, _, fingerprint = load_frozen_tokenizer(checkpoint_dir / TOKENIZER_FILE, torch_device)
    model, inference = load_generator(checkpoint_dir, vqvae, torch_device)
    if model is None:
        raise FileNotFoundError(f"No {GENERATOR_FILE} in {checkpoint_dir}")
    require_supported(model, conditional=True)
    if not model.predict_level0:
        raise ValueError(f"{checkpoint_dir} holds an unconditional generator; give it as --baseline")
    if not is_continuation_model(model.predict_level0, model.prefix_len, vqvae.context_length):
        raise ValueError(f"{checkpoint_dir} holds a conditional model whose prefix (model.prefix_len "
                         f"{model.prefix_len}) is not one tokenizer window ({vqvae.context_length} tokens): not a "
                         f"continuation model trained with continuation.enabled")
    recorded = inference.get(FINGERPRINT_KEY)
    if recorded is not None and recorded != fingerprint:
        raise ValueError(f"The generator in {checkpoint_dir} was trained on another tokenizer than the one beside it")
    base = None
    if baseline is not None:
        base, base_inference, base_path = _load_baseline(Path(baseline), vqvae, torch_device, fingerprint,
                                                         checkpoint_dir)
        require_supported(base)
    # short pairs too, measured whatever the config's short_prompt_fraction (a model trained on full prompts only
    # included), cut with the export's own BPE vocabulary; not without a prompt pad id to mask them by
    prompt_pad = config.model.get("prefix_pad_token_id")
    if prompt_pad is not None and model.prefix_pad_id != int(prompt_pad):
        raise ValueError(f"the config's model.prefix_pad_token_id ({prompt_pad}) is not the one of {checkpoint_dir} "
                         f"({model.prefix_pad_id}): short prompts would be padded with an id it does not mask")
    short_note = None if prompt_pad is not None else "not measured: model.prefix_pad_token_id is not set"
    try:
        vocab = None
        if short_note is None and float(config.continuation.short_prompt_line_end) > 0:
            vocab = tokenizer_vocab(checkpoint_dir / TOKENIZER_FILE)
        pairs = generator_windows(config, "valid", int(vqvae.context_length), short_prompts=short_note is None,
                                  vocab=vocab)
    except (ValueError, OSError) as error:
        if short_note is not None or float(config.continuation.short_prompt_fraction) > 0:
            raise
        # a config that does not train short prompts may not allow them (e.g. min_prompt_tokens not below the
        # window), or the export may lack the BPE vocabulary their line-end cuts need (a hand-assembled directory)
        short_note = f"not measured: {error}"
        pairs = generator_windows(config, "valid", int(vqvae.context_length), short_prompts=False)
    if short_note is None and pairs.short_count == 0:
        short_note = (f"not measured: no short pairs (no validation story holds continuation.min_prompt_tokens "
                      f"({int(config.continuation.min_prompt_tokens)}) tokens and {pairs.min_successor_tokens} more)")
    # which weights each file holds (`inference.weights`, as `continue` reports them) and the EMA's record
    # pairs from files (data.pairs_dir): every prompt has the data's own length, padded and masked
    pairs_prompt_pad = int(prompt_pad) if isinstance(pairs, PromptPairs) else None
    result = {"checkpoint_dir": str(checkpoint_dir), "weights": inference.get(WEIGHTS_KEY) or "not recorded",
              "weights_ema": inference.get(WEIGHTS_EMA_KEY), "pairs": pairs.full_count,
              "short_pairs": short_note or pairs.short_count,
              "continuation": continuation_metrics(vqvae, model, pairs, int(config.data.eos_token_id), numbers,
                                                   batch_size, max_windows,
                                                   short_windows=None if short_note else max_windows,
                                                   prompt_pad_token_id=pairs_prompt_pad)}
    eos, first_length = int(config.data.eos_token_id), level_lengths(vqvae)[0]
    indices = pairs.evaluation_indices(max_windows)
    if base is not None:
        batches = (pairs.get(indices[start : start + batch_size]) for start in range(0, len(indices), batch_size))
        metrics = generator_metrics(vqvae, base, batches, eos, numbers)
        unigram = base_inference["level0_unigram"].double().clamp_min(1e-30)
        first_ce, count = 0.0, 0
        for start in range(0, len(indices), batch_size):
            tokens = torch.from_numpy(pairs.get(indices[start : start + batch_size])).to(torch_device)
            codes = encode_codes(vqvae, tokens)[:, :first_length].cpu()
            first_ce += float(-unigram[codes].log().sum())
            count += codes.numel()
        # the path as given (an export directory or a generator file) and the file loaded from it
        result["baseline"] = {"checkpoint_dir": str(baseline), "file": str(base_path),
                              "weights": base_inference.get(WEIGHTS_KEY) or "not recorded",
                              "weights_ema": base_inference.get(WEIGHTS_EMA_KEY),
                              "cross_entropy_after_first": metrics["cross_entropy"],
                              "cross_entropy_by_level": metrics["cross_entropy_by_level"],
                              "first_level_unigram_cross_entropy": first_ce / count}
    chosen = pairs.evaluation_indices(greedy_windows)
    greedy = {"windows": len(chosen)}
    rows = {"continuation": [], "codec": [], "baseline": []}
    for start in range(0, len(chosen), batch_size):
        part = chosen[start : start + batch_size]
        prompts = torch.from_numpy(pairs.prompts(part)).to(torch_device)
        truth = torch.from_numpy(pairs.get(part)).to(torch_device)
        with numbers.autocast():
            rows["continuation"].append(_greedy_tokens(model, vqvae, prompts).cpu().numpy())
            rows["codec"].append(vqvae.decode(encode_codes(vqvae, truth)).argmax(dim=-1).cpu().numpy())
            if base is not None:
                first = torch.full((len(part), first_length), int(unigram.argmax()), device=torch_device)
                null = torch.full((len(part), 1), eos, dtype=torch.long, device=torch_device)
                rows["baseline"].append(_greedy_tokens(base, vqvae, null, first).cpu().numpy())
    reference, real = pairs.get(chosen), pairs.successor_lengths(chosen)
    for name, parts in rows.items():
        if parts:
            greedy[name] = compare_tokens(np.concatenate(parts), reference, real, eos)
    result["greedy"] = greedy
    return result
