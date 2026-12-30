"""Export trained models in the layout of the official checkpoints.

    <out>/tokenizer.pt     {"model": state_dict, "inference": {"config": {pre_tokenizer, vqvae}}}
    <out>/generator.pt     {"model": state_dict, "inference": {"level0_unigram": probabilities,
                                                               "config": {model, generation, checkpoints},
                                                               "tokenizer_fingerprint": hash,
                                                               "weights": "raw" | "ema"}}
    <out>/config.yaml      the upstream model config (task, checkpoints, data, model, tokenizer, generation)
    <out>/generation.yaml  a config for upstream `generate.py` that points at config.yaml
    <out>/<pre-tokenizer files>, e.g. the BPE vocabulary and merges
    <out>/prompts.pickle, references.pickle
                           continuation runs only: validation prompts and the windows that follow them, as token
                           ids, the inputs of upstream `generate.py` (its `data.test` and `data.test_refs`).
                           Real windows of the run's validation data, readable with the shipped BPE: left out with
                           `data_samples=False` (--no-data-samples), for an export of private data you publish

`tokenizer_fingerprint` and `weights` are the keys the official files do not have; upstream ignores
them. The first is a hash of the weights of the tokenizer the generator was trained on: `ncm-train
check` and the export use it to refuse a `tokenizer.pt` / `generator.pt` pair that does not belong
together. The second says which weights `model` holds: `raw`, the weights the optimizer trained, or
`ema`, their running average (`train.ema`; then `weights_ema` holds its decay, warm-up and number of
updates; the decay and warm-up are those of the session that wrote the checkpoint, and a resume may have
changed them along the way). The `model` state dict has the same keys either way. A run with an EMA is exported with the
averaged weights unless `--weights raw`; a run without one has raw weights only. A continuation run trained with short
prompts (`continuation.short_prompt_fraction` above 0) also records `short_prompts` ({fraction, min_prompt_tokens,
line_end}), so `ncm-train continue` knows a padded prompt of at least that many tokens is one it was trained on.

A generator export needs the tokenizer the run was trained on. It is taken from `--tokenizer` when
given, else from the export directory, else from the path the run recorded (absolute), the path
relative to the training directory it recorded, or the run config's `tokenizer.path` (both from the
current directory), whichever first holds those weights. A run trained in a container (Modal) records
a container path; then one of the others, or `--tokenizer`, finds it.

Upstream `generate.py --config configs/generation/<task>.yaml --checkpoint-dir <out>` then runs on the
result unchanged, as long as the architecture is the one that upstream config describes. For any other
architecture use `generate.py --config <out>/generation.yaml`; that file names the export directory
by its absolute path, so after copying or moving the export pass `--checkpoint-dir` as well.

An ncm-repo generator (the M3 architecture, `model.arch: ncm-repo`; `export_repo_model` for a model in memory, or a
generator run whose config says so) is exported as

    <out>/tokenizer.pt     as above, unchanged (upstream format), with its pre-tokenizer files
    <out>/generator.pt     {"model": state_dict under upstream's names (ctx_wte, transformer.*, lm_head_l0, lm_heads,
                                     lvl_1L),
                            "inference": {"config": {model, generation, checkpoints}, "tokenizer_fingerprint": hash,
                                          "weights": "raw" | "ema"}}
    <out>/config.yaml      task, checkpoints, model (the ncm-repo block, with `arch: ncm-repo`),
                           tokenizer, generation (sampling defaults, plus our runtime's `max_context` and
                           `slide_tokens`)

and nothing for upstream `generate.py`, which cannot run it (no generation.yaml, no prompts; an earlier export's are
removed). `ncm-train continue` and `ruby-eval` load it with our runtime (`repo_runtime.RepoRuntime`).

Every export is staged: all files are written under temporary names first and renamed into place
only when everything is there. A failure while they are written leaves the directory as it was. The
renames then happen one after another and are not one atomic step: if one of them fails (a file
locked by another program, say) the export stops, removes its temporary files and names the files it
had already replaced.
"""

from __future__ import annotations

import copy
import os
import pickle
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from omegaconf import OmegaConf

from ncm_train.checkpoint import atomic_save, latest_checkpoint, load_checkpoint, state_fingerprint
from ncm_train.upstream import build_generator, build_vqvae, use_upstream, warn_if_other_commit
from ncm_train.weight_ema import CHECKPOINT_KEY as EMA_STATE_KEY
from ncm_train.weight_ema import averaged_state

TOKENIZER_FILE = "tokenizer.pt"
GENERATOR_FILE = "generator.pt"
CONFIG_FILE = "config.yaml"
GENERATION_FILE = "generation.yaml"
UNIGRAM_REFERENCE = f"{GENERATOR_FILE}:inference.level0_unigram"
FINGERPRINT_KEY = "tokenizer_fingerprint"
# Where a generator run's tokenizer was, relative to the working directory of training (newer runs).
RELATIVE_PATH_KEY = "tokenizer_relative_path"
WEIGHTS_KEY = "weights"            # in generator.pt's `inference`: which weights `model` holds
WEIGHTS_EMA_KEY = "weights_ema"    # with `ema`: {decay, warmup, updates} of the average
WEIGHT_CHOICES = ("raw", "ema")
SHORT_PROMPTS_KEY = "short_prompts"  # in generator.pt's `inference`, runs trained with short prompts only
# Continuation exports: validation prompts for upstream `generate.py` (how many, and the file names).
CONTINUATION_PROMPTS = 16
PROMPTS_FILE = "prompts.pickle"
REFERENCES_FILE = "references.pickle"
STAGED_SUFFIX = ".staged"
# The pre-tokenizer settings upstream rewrites to files inside the checkpoint directory,
# and the name each file has under `checkpoints`.
PRE_TOKENIZER_FILES = {"vocab_file_path": "bpe_vocab", "merges_file_path": "bpe_merges"}


@dataclass
class _Staged:
    """Files of one export, collected before any of them is written."""

    payloads: dict[str, dict] = field(default_factory=dict)  # file name -> torch payload
    copies: dict[str, Path] = field(default_factory=dict)    # file name -> file to copy
    texts: dict[str, str] = field(default_factory=dict)      # file name -> text
    blobs: dict[str, bytes] = field(default_factory=dict)    # file name -> bytes
    removes: list[str] = field(default_factory=list)          # file names to delete from the directory
    removed: list[str] = field(default_factory=list)          # those of `removes` that were there (install)

    def install(self, out_dir: Path) -> None:
        """Write everything under temporary names, then rename into place; then delete the files of `removes`
        the directory holds (those deleted are in `removed`)."""
        out_dir.mkdir(parents=True, exist_ok=True)
        staged = []
        try:
            for name, payload in self.payloads.items():
                staged.append((out_dir / (name + STAGED_SUFFIX), out_dir / name))
                atomic_save(payload, staged[-1][0])
            for name, source in self.copies.items():
                staged.append((out_dir / (name + STAGED_SUFFIX), out_dir / name))
                shutil.copyfile(source, staged[-1][0])
            for name, text in self.texts.items():
                staged.append((out_dir / (name + STAGED_SUFFIX), out_dir / name))
                staged[-1][0].write_text(text, encoding="utf-8")
            for name, blob in self.blobs.items():
                staged.append((out_dir / (name + STAGED_SUFFIX), out_dir / name))
                staged[-1][0].write_bytes(blob)
        except BaseException:
            for temporary, _ in staged:
                temporary.unlink(missing_ok=True)
            raise
        replaced = []
        try:
            for temporary, final in staged:
                os.replace(temporary, final)
                replaced.append(final.name)
        except BaseException as error:
            for temporary, _ in staged:
                temporary.unlink(missing_ok=True)
            pending = [final.name for _, final in staged if final.name not in replaced]
            raise RuntimeError(
                f"The export into {out_dir} stopped while renaming files into place ({error}). Already "
                f"replaced: {', '.join(replaced) or 'none'}. Not replaced: {', '.join(pending)}. The "
                f"directory may now hold files of two exports; run the export again."
            ) from error
        for name in self.removes:
            if (out_dir / name).is_file():
                (out_dir / name).unlink()
                self.removed.append(name)


def _activate_upstream(checkpoint: dict, what: str) -> None:
    """Find upstream the normal way ($NCM_UPSTREAM, then the default locations); when that finds
    nothing, use the checkout the run recorded. Warn when its commit is not the recorded one."""
    try:
        use_upstream()
    except FileNotFoundError:
        recorded = (checkpoint.get("upstream") or {}).get("root") or (
            checkpoint["config"].get("upstream") or {}).get("path")
        if not recorded:
            raise
        use_upstream(recorded)
    warn_if_other_commit(checkpoint.get("upstream"), what)


def _run_checkpoint(run: str | Path, stage: str) -> dict:
    """Load the newest checkpoint of a run directory (or a checkpoint file given directly)."""
    run = Path(run)
    path = run if run.is_file() else latest_checkpoint(run / "checkpoints")
    if path is None:
        raise FileNotFoundError(f"No checkpoints under {run / 'checkpoints'}")
    checkpoint = load_checkpoint(path)
    if checkpoint.get("stage") != stage:
        raise ValueError(f"{path} is a {checkpoint.get('stage')} checkpoint, expected {stage}")
    _activate_upstream(checkpoint, f"the {stage} run {run}")
    print(f"[export] {stage}: {path} (step {checkpoint['step']})", flush=True)
    return checkpoint


def _float_cpu(state: dict) -> dict:
    return {name: tensor.detach().cpu() for name, tensor in state.items()}


def recorded_fingerprint(generator_path: Path) -> str | None:
    """The fingerprint of the tokenizer a `generator.pt` was trained on; None when it holds none
    (the official checkpoint, or an export made before the fingerprint was stored)."""
    return load_checkpoint(generator_path)["inference"].get(FINGERPRINT_KEY)


def _pre_tokenizer_names(pre_tokenizer: dict) -> dict[str, str]:
    """`checkpoints` name -> file name of every pre-tokenizer file the config refers to."""
    return {name: Path(pre_tokenizer[key]).name for key, name in PRE_TOKENIZER_FILES.items() if key in pre_tokenizer}


def _stage_tokenizer(checkpoint: dict, out_dir: Path, overwrite: bool,
                     replaces_generator: bool) -> tuple[_Staged, dict]:
    """Collect the files of a tokenizer export; returns them and the `tokenizer.pt` payload.

    Refuses (unless `overwrite`) to replace a `tokenizer.pt` that holds other weights: a generator
    run may have been trained on it and names it by its path. Refuses likewise to put a tokenizer
    next to a `generator.pt` trained on other weights, unless that file is replaced in the same export.
    """
    config = checkpoint["config"]
    state = _float_cpu(checkpoint["model"])
    fingerprint = state_fingerprint(state)
    tokenizer_path, generator_path = out_dir / TOKENIZER_FILE, out_dir / GENERATOR_FILE
    advice = "Export into another directory, or pass --overwrite-tokenizer."
    if not overwrite and tokenizer_path.is_file():
        if state_fingerprint(load_checkpoint(tokenizer_path)["model"]) != fingerprint:
            raise FileExistsError(
                f"{tokenizer_path} holds other tokenizer weights; a generator run may depend on that file. {advice}"
            )
    if not overwrite and not replaces_generator and generator_path.is_file():
        recorded = recorded_fingerprint(generator_path)
        if recorded != fingerprint:
            trained_on = "another tokenizer" if recorded else "a tokenizer whose fingerprint is not recorded"
            raise FileExistsError(
                f"{generator_path} was trained on {trained_on}. Writing this tokenizer next to it would leave "
                f"a pair that does not belong together. {advice}"
            )
    vqvae_config = copy.deepcopy(config["vqvae"])
    vqvae_config["checkpoint_path"] = TOKENIZER_FILE
    pre_tokenizer = copy.deepcopy(config["pre_tokenizer"])
    build_vqvae(vqvae_config).load_state_dict(state, strict=True)  # fails here rather than at inference
    staged = _Staged()
    for name, source in (config.get("export_files") or {}).items():
        source = Path(source)
        if not source.is_file():
            raise FileNotFoundError(f"export_files.{name}: {source} not found")
        staged.copies[source.name] = source
    for key in PRE_TOKENIZER_FILES:
        if key in pre_tokenizer:
            pre_tokenizer[key] = Path(pre_tokenizer[key]).name
            if pre_tokenizer[key] not in staged.copies and not (out_dir / pre_tokenizer[key]).is_file():
                raise FileNotFoundError(
                    f"pre_tokenizer.{key} names {pre_tokenizer[key]}, which export_files did not provide"
                )
    payload = {"model": state, "inference": {"config": {"pre_tokenizer": pre_tokenizer, "vqvae": vqvae_config}}}
    staged.payloads[TOKENIZER_FILE] = payload
    return staged, payload


def _given_tokenizer(given: str | Path) -> Path:
    """The `tokenizer.pt` that `--tokenizer` names: the file itself, or the one in the directory."""
    path = Path(given)
    if path.is_dir():
        path = path / TOKENIZER_FILE
    if not path.is_file():
        raise FileNotFoundError(f"--tokenizer {given}: no {TOKENIZER_FILE} there. Nothing was written.")
    return path


def _tokenizer_candidates(generator: dict) -> list[tuple[str, Path]]:
    """Where the tokenizer a generator was trained on may be, in the order they are tried: the path the
    run recorded (absolute, often inside a container), the path relative to the training directory it
    recorded (newer checkpoints), the run config's `tokenizer.path`. Relative paths are taken from the
    current directory."""
    extra, config = generator["extra"], generator["config"]
    candidates = [("the training-time path", Path(extra["tokenizer_path"]))]
    if extra.get(RELATIVE_PATH_KEY):
        candidates.append(("the path relative to the training directory", Path(extra[RELATIVE_PATH_KEY])))
    if (config.get("tokenizer") or {}).get("path"):
        candidates.append(("the run config's tokenizer.path", Path(config["tokenizer"]["path"])))
    unique, seen = [], set()
    for how, path in candidates:
        key = os.path.abspath(path)
        if key not in seen:
            seen.add(key)
            unique.append((how, path))
    return unique


def _find_training_tokenizer(generator: dict, required: bool) -> tuple[Path, dict, str] | None:
    """The first candidate (see `_tokenizer_candidates`) that holds the weights the generator was
    trained on, its checkpoint and which candidate it is. When none does: an error naming --tokenizer
    if `required`, else None."""
    fingerprint = generator["extra"]["tokenizer_fingerprint"]
    notes, other_weights = [], False
    for how, path in _tokenizer_candidates(generator):
        if not path.is_file():
            notes.append(f"{how} {path} is gone")
            continue
        checkpoint = load_checkpoint(path)
        if state_fingerprint(checkpoint["model"]) == fingerprint:
            return path, checkpoint, how
        notes.append(f"{how} {path} holds other tokenizer weights")
        other_weights = True
    if not required:
        return None
    error = ValueError if other_weights else FileNotFoundError
    raise error(
        f"The tokenizer this generator was trained on was not found: {'; '.join(notes)}. Pass --tokenizer PATH "
        f"(that tokenizer.pt, or an export directory holding it and its pre-tokenizer files). Nothing was written."
    )


def _stage_existing_tokenizer(out_dir: Path, generator: dict, staged: _Staged,
                              given: str | Path | None = None) -> dict:
    """Find the tokenizer a generator was trained on: `given` (--tokenizer) when there is one, which must
    hold those weights; else in `out_dir`; else at one of the paths the run names (`_tokenizer_candidates`).
    A tokenizer not yet in `out_dir` is staged for copying. Every pre-tokenizer file must be in `out_dir`,
    beside that tokenizer or where the tokenizer's config names it (a path with a directory, taken from the
    current directory); a missing one is an error before anything is written. Returns the tokenizer
    checkpoint."""
    fingerprint = generator["extra"]["tokenizer_fingerprint"]
    recorded = generator["extra"]["tokenizer_path"]
    target = out_dir / TOKENIZER_FILE
    source, checkpoint = None, None
    if given is not None:
        source = _given_tokenizer(given)
        checkpoint = load_checkpoint(source)
        found = state_fingerprint(checkpoint["model"])
        if found != fingerprint:
            raise ValueError(
                f"--tokenizer {source} is not the tokenizer this generator was trained on: its weights have the "
                f"fingerprint {found[:12]}..., the generator was trained on {fingerprint[:12]}... (recorded as "
                f"{recorded}). Nothing was written."
            )
        print(f"[export] tokenizer: {source} (--tokenizer)", flush=True)
    if target.is_file():
        existing = load_checkpoint(target)
        if state_fingerprint(existing["model"]) != fingerprint:
            raise ValueError(f"{target} is not the tokenizer this generator was trained on ({recorded})")
        checkpoint = existing
    else:
        if source is None:
            source, checkpoint, how = _find_training_tokenizer(generator, required=True)
            print(f"[export] tokenizer: {source} ({how})", flush=True)
        staged.copies[TOKENIZER_FILE] = source
    pre_tokenizer = checkpoint["inference"]["config"]["pre_tokenizer"]
    missing = [key for key in PRE_TOKENIZER_FILES
               if key in pre_tokenizer and not (out_dir / Path(pre_tokenizer[key]).name).is_file()]
    if missing and source is None:  # the tokenizer is in out_dir: look beside the training-time one
        found = _find_training_tokenizer(generator, required=False)
        source = found[0] if found else Path(recorded)
    for key in missing:
        file_name = Path(pre_tokenizer[key]).name
        places = [source.parent / file_name]
        if Path(pre_tokenizer[key]).parent != Path("."):  # the config names a path, not a bare file name
            places.append(Path(pre_tokenizer[key]))
        found_file = next((place for place in places if place.is_file()), None)
        if found_file is None:
            raise FileNotFoundError(
                f"The pre-tokenizer file {file_name} is neither in {out_dir} nor at "
                f"{' or '.join(str(place) for place in places)} (beside the tokenizer {source}"
                f"{' or as its config names it' if len(places) > 1 else ''}). Nothing was written."
            )
        staged.copies[file_name] = found_file
    return checkpoint


def _choose_weights(checkpoint: dict, wanted: str | None, where: str) -> str:
    """Which weights of a generator checkpoint to export: `wanted` (--weights) when given, else the weight
    EMA when the checkpoint holds one, else the raw weights. Asking for an EMA that is not there is an error.
    Prints the choice."""
    if wanted is not None and wanted not in WEIGHT_CHOICES:
        raise ValueError(f"weights must be raw or ema, got {wanted!r}")
    saved = checkpoint["extra"].get(EMA_STATE_KEY)
    if wanted == "ema" and saved is None:
        raise ValueError(
            f"--weights ema: {where} holds no weight EMA (the run was trained with train.ema.enabled=false). "
            f"Leave --weights out to export its raw weights. Nothing was written.")
    weights = wanted or ("ema" if saved is not None else "raw")
    if weights == "ema":
        note = ema_text(_ema_record(checkpoint))
    elif saved is not None:
        note = "--weights raw; the checkpoint also holds an EMA, exported by default"
    else:
        note = "the checkpoint holds no EMA"
    print(f"[export] generator weights: {weights} ({note})", flush=True)
    return weights


def _ema_record(checkpoint: dict) -> dict:
    """What an export says about the weight EMA it holds: the run's decay and warm-up (the values of the
    session that wrote the checkpoint) and the number of EMA updates."""
    options = (checkpoint["config"].get("train") or {}).get("ema") or {}
    return {"decay": float(options["decay"]), "warmup": bool(options["warmup"]),
            "updates": int(checkpoint["extra"][EMA_STATE_KEY]["updates"])}


def ema_text(record: dict) -> str:
    """An export's `weights_ema` record in words."""
    return f"decay {record['decay']}{' with warm-up' if record['warmup'] else ''}, {record['updates']} updates"


def short_prompt_record(config: dict) -> dict | None:
    """What `generator.pt` records of a run trained with short prompts (`continuation.short_prompt_fraction` above
    0), for `ncm-train continue`: the share and the least prompt length. None for every other run (its export is as
    before)."""
    continuation = config.get("continuation") or {}
    fraction = float(continuation.get("short_prompt_fraction") or 0.0)
    if continuation.get("enabled") and (config.get("data") or {}).get("pairs_dir"):
        # pairs from files (data.pairs_dir): every prompt has the data's own length, padded and masked; `continue`
        # notes prompts under continuation.min_prompt_tokens (the shortest the continuation model it starts from saw)
        return {"fraction": 1.0, "min_prompt_tokens": int(continuation.get("min_prompt_tokens") or 1),
                "line_end": 0.0, "pairs_files": True}
    if not continuation.get("enabled") or fraction <= 0:
        return None
    return {"fraction": fraction, "min_prompt_tokens": int(continuation["min_prompt_tokens"]),
            "line_end": float(continuation["short_prompt_line_end"])}


def _continuation_inputs(config: dict, window_length: int) -> tuple[list, list] | None:
    """The first `CONTINUATION_PROMPTS` validation pairs of a continuation run, as upstream `generate.py` reads its
    inputs: prompts (token ids) and references (the successor's tokens of the story). None, with a warning, when the
    run's validation data cannot be read here."""
    from ncm_train.data import generator_windows

    try:
        pairs = generator_windows(OmegaConf.create(config), "valid", window_length, short_prompts=False)
    except (OSError, ValueError) as error:
        print(f"[export] warning: no {PROMPTS_FILE} written, the run's validation data cannot be read ({error}); "
              f"upstream generate.py needs prompts for a continuation model (or use `ncm-train continue`)",
              flush=True)
        return None
    indices = pairs.evaluation_indices(CONTINUATION_PROMPTS)
    prompts = [row.tolist() for row in pairs.prompts(indices)]
    references = [row[:count].tolist() for row, count in zip(pairs.get(indices), pairs.successor_lengths(indices),
                                                               strict=True)]
    return prompts, references


def _stage_generator(checkpoint: dict, out_dir: Path, staged: _Staged, tokenizer: dict | None = None,
                     given_tokenizer: str | Path | None = None, weights: str = "raw",
                     data_samples: bool = True) -> None:
    """Collect the files of a generator export into `staged`. `tokenizer` is the payload of a
    tokenizer exported in the same call; without it the tokenizer is looked up (`given_tokenizer`
    first: the --tokenizer option). `weights` (`_choose_weights`): `raw` exports the checkpoint's model as
    it is, `ema` the same state dict with the trainable parameters replaced by their running average.
    `data_samples` False: a continuation export without the validation prompts and references (and without
    `data` / `data_dir` pointing at them); those files are deleted from `out_dir` on install."""
    config, extra = checkpoint["config"], checkpoint["extra"]
    if tokenizer is None:
        tokenizer = _stage_existing_tokenizer(out_dir, checkpoint, staged, given=given_tokenizer)
    if (config.get("model") or {}).get("arch") == "ncm-repo":
        _stage_repo_generator(staged, config["model"], _float_cpu(checkpoint["model"]), tokenizer,
                              extra["tokenizer_fingerprint"], weights, extra.get(EMA_STATE_KEY),
                              config.get("generation"), config.get("task", "ncm-repo"))
        return
    tokenizer_config = copy.deepcopy(tokenizer["inference"]["config"])
    tokenizer_config["vqvae"]["checkpoint_path"] = TOKENIZER_FILE

    files = {"generator": GENERATOR_FILE, "tokenizer": TOKENIZER_FILE,
             **_pre_tokenizer_names(tokenizer_config["pre_tokenizer"])}
    generation = {**copy.deepcopy(config["generation"]), "level0_unigram": UNIGRAM_REFERENCE}
    model_config = copy.deepcopy(config["model"])

    state = _float_cpu(checkpoint["model"])
    vqvae = build_vqvae(tokenizer_config["vqvae"])
    vqvae.load_state_dict(tokenizer["model"], strict=True)
    model = build_generator(vqvae, model_config)
    model.load_state_dict(state, strict=True)
    inference = {
        "level0_unigram": extra["level0_unigram"].detach().cpu().float(),
        "config": {"model": model_config, "generation": generation, "checkpoints": files},
        FINGERPRINT_KEY: extra["tokenizer_fingerprint"],
        WEIGHTS_KEY: weights,
    }
    short = short_prompt_record(config)
    if short is not None:
        inference[SHORT_PROMPTS_KEY] = short
    if weights == "ema":
        # through the model, so the keys, the buffers and any shared parameter are the raw state dict's
        state = averaged_state(model, extra[EMA_STATE_KEY])
        inference[WEIGHTS_EMA_KEY] = _ema_record(checkpoint)

    staged.payloads[GENERATOR_FILE] = {"model": state, "inference": inference}
    data, data_dir = {}, {}
    if not data_samples:  # and none left in the directory by an earlier export into it
        staged.removes += [PROMPTS_FILE, REFERENCES_FILE]
    if (config.get("continuation") or {}).get("enabled") and not data_samples:
        print(f"[export] no {PROMPTS_FILE} / {REFERENCES_FILE} written (--no-data-samples): upstream generate.py "
              f"has no prompts for this continuation model; use `ncm-train continue`", flush=True)
    elif (config.get("continuation") or {}).get("enabled"):
        inputs = _continuation_inputs(config, int(tokenizer_config["vqvae"]["context_length"]))
        if inputs is not None:
            staged.blobs[PROMPTS_FILE] = pickle.dumps(inputs[0])
            staged.blobs[REFERENCES_FILE] = pickle.dumps(inputs[1])
            data = {"test": PROMPTS_FILE, "test_refs": REFERENCES_FILE}
            data_dir = {"data_dir": str(out_dir.resolve())}
            print(f"[export] warning: {PROMPTS_FILE} and {REFERENCES_FILE} contain {len(inputs[0])} windows of your "
                  f"validation data (readable with the exported BPE); do not upload this export if the data is "
                  f"private. Leave them out with --no-data-samples", flush=True)
    full_config = {
        "task": config["task"],
        "checkpoints": files,
        "data": data,
        "model": model_config,
        "tokenizer": tokenizer_config,
        "generation": generation,
    }
    if config.get("export_eval"):
        full_config["eval"] = copy.deepcopy(config["export_eval"])
    staged.texts[CONFIG_FILE] = OmegaConf.to_yaml(OmegaConf.create(full_config))
    staged.texts[GENERATION_FILE] = OmegaConf.to_yaml(OmegaConf.create({
        "model_config": CONFIG_FILE,
        "checkpoint_dir": str(out_dir.resolve()),
        **data_dir,
        "samples": 4,
        "batch_size": 4,
        "seed": 7,
        "generation": {"cut_at_eos": True},
    }))


# The `generation` block of an ncm-repo export: what our runtime reads, with its defaults (`repo_runtime`).
REPO_GENERATION = {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "max_context": 8192, "slide_tokens": None}
REPO_SLIDE_TOKENS = 1024  # the runtime's default (`repo_runtime.DEFAULT_SLIDE_TOKENS`), at most max_context - window


def _repo_generation(given: dict | None, window: int) -> dict:
    """The `generation` block of an ncm-repo export: `given` over `REPO_GENERATION` (an explicit null is the default;
    slide_tokens defaults to 1,024, at most max_context - window). Keys the runtime does not read are refused, except
    a CFG scale of 0 (M2 configs carry one)."""
    given = {key: value for key, value in dict(given or {}).items() if value is not None}
    if float(given.pop("cfg_scale", 0.0) or 0.0) != 0.0:
        raise ValueError("generation.cfg_scale: the ncm-repo runtime has no classifier-free guidance; set it to 0")
    unknown = sorted(set(given) - set(REPO_GENERATION))
    if unknown:
        raise ValueError(f"generation.{unknown[0]}: the ncm-repo runtime reads only {', '.join(REPO_GENERATION)}")
    generation = {**REPO_GENERATION, **given}
    if generation["slide_tokens"] is None:
        generation["slide_tokens"] = min(REPO_SLIDE_TOKENS, int(generation["max_context"]) - int(window))
    return generation


def _stage_repo_generator(staged: _Staged, model_block, state: dict, tokenizer: dict, fingerprint: str,
                          weights: str = "raw", ema_state: dict | None = None, generation: dict | None = None,
                          task: str = "ncm-repo") -> None:
    """Collect `generator.pt` and `config.yaml` of an ncm-repo export into `staged` (the tokenizer is staged by the
    caller): the model is built on `tokenizer` (a tokenizer.pt payload) and loaded with `state` first, so a state that
    does not fit fails here rather than at inference. `weights` ema: `ema_state` (the run's `WeightEma` state)
    replaces the trainable parameters, as for an M2 export."""
    from ncm_train.repo_model import NcmRepoModel, complete_model_block

    tokenizer_config = copy.deepcopy(tokenizer["inference"]["config"])
    tokenizer_config["vqvae"]["checkpoint_path"] = TOKENIZER_FILE
    files = {"generator": GENERATOR_FILE, "tokenizer": TOKENIZER_FILE,
             **_pre_tokenizer_names(tokenizer_config["pre_tokenizer"])}
    block = OmegaConf.to_container(complete_model_block(model_block), resolve=True)
    vqvae = build_vqvae(tokenizer_config["vqvae"])
    vqvae.load_state_dict(tokenizer["model"], strict=True)
    vqvae.requires_grad_(False)
    model = NcmRepoModel(vqvae.eval(), block)
    model.load_state_dict(state, strict=True)
    if weights == "ema":
        state = averaged_state(model, ema_state)
    generation = _repo_generation(generation, int(tokenizer_config["vqvae"]["context_length"]))
    inference = {"config": {"model": block, "generation": generation, "checkpoints": files},
                 FINGERPRINT_KEY: fingerprint, WEIGHTS_KEY: weights}
    staged.payloads[GENERATOR_FILE] = {"model": state, "inference": inference}
    # upstream generate.py cannot run this model: no generation.yaml or prompts, and none left from an earlier export
    staged.removes += [GENERATION_FILE, PROMPTS_FILE, REFERENCES_FILE]
    staged.texts[CONFIG_FILE] = OmegaConf.to_yaml(OmegaConf.create({
        "task": task, "checkpoints": files, "model": block, "tokenizer": tokenizer_config, "generation": generation}))


def export_repo_model(out_dir: str | Path, model, tokenizer: str | Path, generation: dict | None = None,
                      task: str = "ncm-repo") -> Path:
    """Export an ncm-repo model held in memory (`repo_model.NcmRepoModel`, raw weights) into `out_dir`, beside the
    tokenizer it was built on: `tokenizer` is that `tokenizer.pt` (or an export directory holding it and its
    pre-tokenizer files), copied in with those files. A model built on other compressor weights is refused.
    `generation`: sampling defaults and runtime settings (`REPO_GENERATION`). Returns the `generator.pt` path."""
    out_dir = Path(out_dir)
    source = _given_tokenizer(tokenizer)
    fingerprint = state_fingerprint(load_checkpoint(source)["model"])
    built_on = state_fingerprint(_float_cpu(model.vqvae_local[0].state_dict()))
    if built_on != fingerprint:
        raise ValueError(f"the model was built on other compressor weights than {source}'s. Nothing was written.")
    staged = _Staged()
    record = {"extra": {"tokenizer_fingerprint": fingerprint, "tokenizer_path": str(source)}, "config": {}}
    tokenizer_checkpoint = _stage_existing_tokenizer(out_dir, record, staged, given=source)
    _stage_repo_generator(staged, model.config, _float_cpu(model.state_dict()), tokenizer_checkpoint, fingerprint,
                          generation=generation, task=task)
    staged.install(out_dir)
    _report(out_dir, staged)
    return out_dir / GENERATOR_FILE


def _report(out_dir: Path, staged: _Staged) -> None:
    names = [*staged.payloads, *staged.copies, *staged.texts, *staged.blobs]
    print(f"[export] wrote {', '.join(names)} into {out_dir}", flush=True)
    if staged.removed:
        print(f"[export] removed {', '.join(staged.removed)} from {out_dir} (left by an earlier export; "
              f"--no-data-samples)", flush=True)
    if GENERATION_FILE in staged.texts:
        print(
            f"[export] note: {GENERATION_FILE} names this directory by its absolute path. After copying or "
            f"moving the export, pass --checkpoint-dir <new place> to upstream generate.py"
            f"{' (and --data-dir <new place>: the prompts are there)' if PROMPTS_FILE in staged.blobs else ''}.",
            flush=True,
        )


def export(out_dir: str | Path, tokenizer_run: str | Path | None = None,
           generator_run: str | Path | None = None, overwrite_tokenizer: bool = False,
           tokenizer: str | Path | None = None, weights: str | None = None, data_samples: bool = True) -> None:
    """Export a tokenizer run, a generator run, or both into `out_dir`.

    With both, the generator run must have been trained on that tokenizer run; this is checked
    first, and the pair is then renamed into place together. `tokenizer` (a `tokenizer.pt`, or an
    export directory holding one and its pre-tokenizer files) names the tokenizer a generator run
    was trained on, for when the path the run recorded is gone (a run trained elsewhere); it must
    hold the weights the generator was trained on. `weights` (--weights) chooses the generator's
    weights: `raw`, or `ema` (the weight EMA of a run trained with `train.ema`, refused when the
    checkpoint holds none); None takes the EMA when there is one, else the raw weights. The choice is
    printed and written into `generator.pt`. `data_samples` False (--no-data-samples) leaves out the
    validation prompts and references a continuation export otherwise carries (real windows of the data), and
    deletes those an earlier export left in `out_dir`.
    """
    if tokenizer_run is None and generator_run is None:
        raise ValueError("Nothing to export: give a tokenizer run, a generator run, or both")
    if tokenizer is not None and (tokenizer_run is not None or generator_run is None):
        raise ValueError("--tokenizer names the tokenizer of a generator run: give it with --generator-run "
                         "and without --tokenizer-run")
    if weights is not None and generator_run is None:
        raise ValueError("--weights chooses the weights of a generator run: give it with --generator-run")
    if not data_samples and generator_run is None:
        raise ValueError("--no-data-samples is about a generator run's export: give it with --generator-run")
    given_tokenizer = tokenizer
    out_dir = Path(out_dir)
    tokenizer = _run_checkpoint(tokenizer_run, "tokenizer") if tokenizer_run is not None else None
    generator = _run_checkpoint(generator_run, "generator") if generator_run is not None else None
    if tokenizer is not None and generator is not None:
        if generator["extra"]["tokenizer_fingerprint"] != state_fingerprint(_float_cpu(tokenizer["model"])):
            raise ValueError(
                f"The generator run {generator_run} was not trained on the tokenizer of {tokenizer_run} "
                f"(it was {generator['extra']['tokenizer_path']}). Nothing was written."
            )
    if generator is not None:
        weights = _choose_weights(generator, weights, f"the newest checkpoint of {generator_run}"
                                  if Path(generator_run).is_dir() else str(generator_run))
    staged, payload = _Staged(), None
    if tokenizer is not None:
        staged, payload = _stage_tokenizer(
            tokenizer, out_dir, overwrite=overwrite_tokenizer, replaces_generator=generator is not None)
    if generator is not None:
        _stage_generator(generator, out_dir, staged, tokenizer=payload, given_tokenizer=given_tokenizer,
                         weights=weights, data_samples=data_samples)
    staged.install(out_dir)
    generator_path = out_dir / GENERATOR_FILE
    if tokenizer is not None and generator is None and generator_path.is_file():
        if recorded_fingerprint(generator_path) != state_fingerprint(payload["model"]):
            print(f"[export] warning: {generator_path} was not trained on the tokenizer just written", flush=True)
    _report(out_dir, staged)


def export_tokenizer(run: str | Path, out_dir: str | Path, overwrite: bool = False) -> Path:
    """Write `tokenizer.pt` and the pre-tokenizer files of a tokenizer run into `out_dir`."""
    export(out_dir, tokenizer_run=run, overwrite_tokenizer=overwrite)
    return Path(out_dir) / TOKENIZER_FILE


def export_generator(run: str | Path, out_dir: str | Path, tokenizer: str | Path | None = None,
                     weights: str | None = None, data_samples: bool = True) -> Path:
    """Write `generator.pt`, `config.yaml` and `generation.yaml` of a generator run into `out_dir`.

    `out_dir` must already hold the tokenizer the generator was trained on, or that tokenizer must be
    `tokenizer` or at a path the run names (the recorded one, or the run config's `tokenizer.path`
    from the current directory): it is then copied in, with its pre-tokenizer files. `weights`: see
    `export`.
    """
    export(out_dir, generator_run=run, tokenizer=tokenizer, weights=weights, data_samples=data_samples)
    return Path(out_dir) / GENERATOR_FILE
