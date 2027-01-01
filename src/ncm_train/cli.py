"""Command line: `ncm-train tokenizer | generator | evaluate | export | check | generate | encode-codes | benchmark |
m3-bench | continue | continue-eval | compressor-gate | ruby-eval | m3-read | m3-pack`.

`generator` with an ncm-repo config (`model.arch: ncm-repo` or a `model_file`, configs/m3/train_m3*.yaml) trains the
M3 generator (ncm_train/repo_trainer.py).

Training also runs as several processes on the GPUs of one machine:
`torchrun --standalone --nproc_per_node=N -m ncm_train.cli tokenizer|generator ...`."""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import sys
from pathlib import Path


def _add_train_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, help="training config (YAML)")
    parser.add_argument("--resume", action="store_true",
                        help="continue from the newest checkpoint in run_dir (starts fresh when there is none)")
    parser.add_argument("--machine",
                        help="known-good settings for a machine: a name from configs/machines (h100, t4, "
                             "rtx4070-12gb, ...) or a YAML path; applied before the overrides")
    parser.add_argument("overrides", nargs="*", help="config overrides, e.g. train.batch_size=64 run_dir=runs/x")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ncm-train", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    _add_train_args(commands.add_parser("tokenizer", help="train the multiscale VQ-VAE tokenizer (stage 1)"))
    _add_train_args(commands.add_parser("generator", help="train the next-concept transformer (stage 2)"))

    evaluate = commands.add_parser(
        "evaluate", help="evaluate one saved checkpoint of a run with its config's eval settings; the eval "
                         "record is appended to the run's metrics.jsonl (refused when that step already has one)")
    evaluate.add_argument("--config", required=True, help="the run's training config (YAML)")
    evaluate.add_argument("--machine", help="machine settings, as for training")
    evaluate.add_argument("--step", type=int, help="the checkpoint's update (default: the newest)")
    evaluate.add_argument("--eval-log", help="append the eval record to this .jsonl file in the run directory "
                                             "instead of metrics.jsonl (both are checked for the step)")
    evaluate.add_argument("overrides", nargs="*", help="config overrides, as for training")

    export = commands.add_parser("export", help="write a run in the layout of the official checkpoints")
    export.add_argument("--out", required=True, help="checkpoint directory to write")
    export.add_argument("--tokenizer-run", help="run_dir of a tokenizer run (or one of its checkpoint files)")
    export.add_argument("--generator-run", help="run_dir of a generator run (or one of its checkpoint files)")
    export.add_argument("--tokenizer",
                        help="with --generator-run: the tokenizer it was trained on, a tokenizer.pt or an export "
                             "directory holding one (pre-tokenizer files are taken from beside it); for a run "
                             "trained elsewhere, whose recorded path is gone. Refused unless it holds the "
                             "weights the generator was trained on")
    export.add_argument("--weights", choices=["raw", "ema"],
                        help="with --generator-run: which weights to export, the trained ones (raw) or their "
                             "running average (ema, of a run trained with train.ema.enabled=true; refused when "
                             "the checkpoint holds none). Default: ema when the checkpoint holds one, else raw")
    export.add_argument("--no-data-samples", dest="data_samples", action="store_false",
                        help="with --generator-run of a continuation run: leave out prompts.pickle and "
                             "references.pickle (16 real validation windows, readable with the exported BPE). "
                             "Use it for an export of private data you publish; upstream generate.py then has no "
                             "prompts for it (ncm-train continue still works)")
    export.add_argument("--overwrite-tokenizer", action="store_true",
                        help="write tokenizer.pt even when the directory holds a generator.pt trained on other "
                             "tokenizer weights (that generator.pt then no longer matches)")

    check = commands.add_parser("check", help="tokenizer and generator metrics of a checkpoint directory")
    check.add_argument("--checkpoint-dir", required=True, help="official checkpoint directory, or one we exported")
    check.add_argument("--config", required=True,
                       help="a training config (tokenizer or generator stage): its validation data, window "
                            "set and treatment of pad positions are used")
    check.add_argument("--max-windows", type=int, default=0,
                       help="validation windows for the tokenizer metrics (default: all)")
    check.add_argument("--generator-windows", type=int, default=2048,
                       help="validation windows for the generator metrics (default: 2048; 0 = all)")
    check.add_argument("--batch-size", type=int, default=16,
                       help="windows per batch (default 16: about 3 GB with the TinyStories generator)")
    check.add_argument("--device", default="auto")
    check.add_argument("--precision", default="fp32", choices=["auto", "bf16", "fp16", "fp32"])
    check.add_argument("--out", help="also write the numbers as JSON")

    generate = commands.add_parser(
        "generate", help="sample text from a checkpoint directory with upstream's sampler (as upstream "
                         "generate.py), optionally with a temperature per level")
    generate.add_argument("--checkpoint-dir", required=True, help="official checkpoint directory, or one we exported")
    generate.add_argument("--config", help="generation config in upstream's format (default: generation.yaml in "
                                           "the checkpoint directory, as `export` writes it); its checkpoint_dir "
                                           "is ignored")
    generate.add_argument("--samples", type=int, help="number of samples (default: the config's)")
    generate.add_argument("--batch-size", type=int, help="samples per batch (default: the config's)")
    generate.add_argument("--seed", type=int, help="random seed (default: the config's)")
    generate.add_argument("--temperature", type=float,
                          help="temperature of every level without its own (default: the config's; 0 = argmax)")
    generate.add_argument("--top-k", type=int, help="keep the k most likely codes (0 = all; sampled levels only)")
    generate.add_argument("--top-p", type=float, help="nucleus sampling (1 = off; sampled levels only)")
    generate.add_argument(
        "--level-temperature", action="append", dest="level_temperatures", metavar="LEVEL:T[,LEVEL:T...]",
        help="temperature of single levels, 1-based levels 2..K (level 1 is drawn from the stored unigram), e.g. "
             "9:0,10:0,11:0,12:0; 0 = the most likely code (argmax), where top-k and top-p do not apply; may be "
             "repeated. Changes the sampling procedure: Gen. PPL measured with it is not comparable to upstream "
             "evaluate.py at default settings")
    generate.add_argument("--device", default="auto",
                          help="cuda, mps or cpu (default auto: $NCM_DEVICE, else CUDA, then MPS, then CPU)")
    generate.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp32"],
                          help="auto and bf16: BF16 autocast on CUDA, FP32 elsewhere (upstream's default); fp32")
    generate.add_argument("--format", default="text", choices=["text", "jsonl"],
                          help="what is printed: text as upstream generate.py prints it, or one JSON record "
                               "per sample")
    generate.add_argument("--out", help="also write the records as JSONL to this file (refused if it exists)")
    for flag, what in (("kv-cache", "reuse the prefix's keys and values across levels"),
                       ("resize-matmul", "fixed matrices for the codec's resizing"),
                       ("compile", "compile generator blocks and codec decoder (CUDA only)"),
                       ("cuda-graphs", "capture and replay inference per batch shape (CUDA only)")):
        generate.add_argument(f"--{flag}", action=argparse.BooleanOptionalAction, default=True,
                              help=f"upstream's speed switch: {what} (default: on, as upstream)")

    encode = commands.add_parser(
        "encode-codes", help="encode the windows of a generator config once with its frozen tokenizer, for "
                             "data.codes_dir; resumable (run again to continue an interrupted encode)")
    encode.add_argument("--config", required=True, help="a generator config: its data, windows and tokenizer.path")
    encode.add_argument("--split", choices=["train", "valid", "both"], default="both")
    encode.add_argument("--out", help="directory for the codes (default: data.codes_dir of the config)")
    encode.add_argument("--device", default="auto")
    encode.add_argument("--overwrite", action="store_true",
                        help="replace codes in --out (finished or not) that were made for another tokenizer, "
                             "upstream commit, window set or data; codes that fit this run are kept")
    encode.add_argument("--limit", type=int,
                        help="stop after this many windows (an unfinished encode that a later run continues; "
                             "for timing)")
    encode.add_argument("overrides", nargs="*", help="config overrides, e.g. tokenizer.path=...")

    bench = commands.add_parser(
        "benchmark", help="short training sessions comparing speed options: windows/s, peak memory and the "
                          "time per part of an update, one row per variant (no checkpoints, no evaluation)")
    bench.add_argument("--config", required=True, help="a tokenizer or generator config")
    bench.add_argument("--machine", help="machine settings, applied before the overrides")
    bench.add_argument("--variant", action="append", dest="variants", default=[], metavar="'NAME: KEY=VALUE ...'",
                       help="one variant: a name, a colon, then its overrides (repeat for more variants); "
                            "default: one variant with no overrides")
    bench.add_argument("--warmup", type=int, default=5, help="updates before timing starts (compile happens here)")
    bench.add_argument("--steps", type=int, default=20, help="timed updates (windows/s is their median)")
    bench.add_argument("--profile-steps", type=int, default=10,
                       help="updates after the timed ones with a synchronised timer around each part (0 = none)")
    bench.add_argument("--run-dir", help="where the scratch run directories go (default: the system's temp dir)")
    bench.add_argument("--out", help="also write the results as JSON")
    bench.add_argument("--check-grads", action="store_true",
                       help="after each compiled variant, compare one accumulated update's gradients and loss "
                            "with eager's (dropout off); the row says grads ok or grads MISMATCH")
    bench.add_argument("overrides", nargs="*", help="config overrides for every variant")

    cont = commands.add_parser(
        "continue", help="continue a text with an exported continuation model: its last window is the prompt, the "
                         "next window is sampled and decoded")
    cont.add_argument("--checkpoint-dir", required=True,
                      help="export directory of a continuation run, or of an ncm-repo (M3) model: that one reads the "
                           "whole prompt up to its context and every window it writes")
    source = cont.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt-file", help="text file to continue")
    source.add_argument("--prompt", help="text to continue")
    source.add_argument("--prompts-jsonl",
                        help="JSONL file of prompts to continue, one JSON object per line with name and prompt (as "
                             "MultiPL-E's problems); needs --out, written as JSONL {name, completions: [...]}, the "
                             "continuations without the prompt")
    cont.add_argument("--samples", type=int, default=1, help="continuations of the same prompt (default 1)")
    cont.add_argument("--batch-size", type=int,
                      help="samples drawn at a time (default: all samples of a prompt at once); the samples depend "
                           "on it: the same seed with another batch size gives other samples")
    cont.add_argument("--windows", type=int, default=1,
                      help="windows to write, each prompted by the one before (default 1; stops at the end token)")
    cont.add_argument("--seed", type=int, default=7)
    cont.add_argument("--temperature", type=float, help="default: the export's generation.temperature; 0 = greedy")
    cont.add_argument("--top-k", type=int)
    cont.add_argument("--top-p", type=float)
    cont.add_argument("--device", default="auto")
    cont.add_argument("--precision", default="fp32", choices=["fp32", "bf16"], help="bf16 is used on CUDA only")
    cont.add_argument("--fit-prompt", choices=["tokens", "comments"], default="tokens",
                      help="with --prompts-jsonl, a prompt over 128 tokens: tokens = keep its last 128 tokens "
                           "(default, as before); comments = drop whole comment lines from the top first, keeping the "
                           "def line and one comment line, as the M2.1 pairs were made (then the token cut). Compare "
                           "runs made with the same rule")
    cont.add_argument("--out", help="also write the result as JSON; with --prompts-jsonl the completions as JSONL "
                                    "(required, refused if it exists) and the run's summary as <out>.meta.json")
    cont.add_argument("--file-start", choices=["file", "none"],
                      help="ncm-repo models: file = the prompt starts a file (or a repo, or a document), so it gets "
                           "the one EOS every start has in training; none = text inside a file (no head). Default: "
                           "file with --prompts-jsonl (MultiPL-E prompts are standalone files) or --path, else none")
    cont.add_argument("--path", help="ncm-repo models, --prompt / --prompt-file: the file's path, written as its path "
                                     "header after the EOS (implies --file-start file)")

    cont_eval = commands.add_parser(
        "continue-eval", help="continuation metrics of an exported continuation model on a config's validation "
                              "pairs: cross-entropy given the prompt (and a mismatched one), an unconditional "
                              "baseline, and greedy continuations against the real next windows")
    cont_eval.add_argument("--checkpoint-dir", required=True, help="export directory of a continuation run")
    cont_eval.add_argument("--config", required=True, help="the continuation config: its validation pairs")
    cont_eval.add_argument("--baseline", help="export directory of an unconditional generator of the same tokenizer")
    cont_eval.add_argument("--max-windows", type=int, default=256, help="pairs for the cross-entropy (0 = all)")
    cont_eval.add_argument("--greedy-windows", type=int, default=64, help="pairs for the greedy continuations")
    cont_eval.add_argument("--batch-size", type=int, default=16)
    cont_eval.add_argument("--device", default="auto")
    cont_eval.add_argument("--precision", default="fp32", choices=["auto", "bf16", "fp16", "fp32"])
    cont_eval.add_argument("--out", help="also write the numbers as JSON")
    cont_eval.add_argument("overrides", nargs="*", help="config overrides")

    gate = commands.add_parser(
        "compressor-gate", help="reconstruct whole held-out files with a compressor export, window by window as its "
                                "training cut them, and score the text: byte and character accuracy, exact files, "
                                "Prism parse rate of the originals and the reconstructions (src/ncm_train/"
                                "compressor_gate.py)")
    gate.add_argument("--export", required=True, help="compressor export directory (tokenizer.pt and its BPE files)")
    gate.add_argument("--files", required=True, help="JSON lines, one held-out file per line: id, path, text")
    gate.add_argument("--layout", required=True, choices=["file-pad", "packed"],
                      help="how training cut windows: file-pad (M2: each file from its first token, padded) or "
                           "packed (M3: EOS, path header, file, EOS, one stream)")
    gate.add_argument("--no-headers", action="store_true", help="packed layout without the path headers")
    gate.add_argument("--baseline", help="the M2 result (--out of a run on the same files): adds the gate verdict")
    gate.add_argument("--no-parse", action="store_true", help="skip the Prism parse (no Ruby needed)")
    gate.add_argument("--no-levels", action="store_true", help="skip the accuracy per decoded level prefix")
    gate.add_argument("--limit", type=int, default=0, help="only the first N files (0 = all)")
    gate.add_argument("--batch-size", type=int, default=16, help="windows per forward (64: ~3.3 GB at 32k on CPU)")
    gate.add_argument("--device", default="auto")
    gate.add_argument("--ruby", default="ruby", help="the Ruby binary (>= 3.4, with Prism)")
    gate.add_argument("--out", help="write the summary as JSON")
    gate.add_argument("--per-file", help="write one JSON line per file (scores, no text)")
    repo_eval = commands.add_parser(
        "repo-eval", help="ncm-repo models: target-window cross-entropy of a repo-completion set per context "
                          "(none, same file, 1k .. 8k of repo, unrelated control, related file), with paired "
                          "bootstrap intervals")
    repo_eval.add_argument("--set", required=True, help="the set directory (manifest.json, tokens.npy, targets.jsonl)")
    repo_eval.add_argument("--checkpoint-dir", action="append", required=True,
                           help="export directory of an ncm-repo model; repeat to compare checkpoints (the first is "
                                "the reference, e.g. the end of the 2k phase)")
    repo_eval.add_argument("--label", action="append", help="a name per --checkpoint-dir (default: its folder name)")
    repo_eval.add_argument("--out", required=True, help="folder for report.json, report.md and per_target.jsonl")
    repo_eval.add_argument("--contexts", help="comma-separated context names (default: all the set has)")
    repo_eval.add_argument("--limit", type=int, help="only the first N targets (smoke runs)")
    repo_eval.add_argument("--targets", default="targets.jsonl",
                           help="the set's target list (default %(default)s; the set may hold others, e.g. targets "
                                "whose window is in the training data, for a separate report)")
    repo_eval.add_argument("--batch-size", type=int, default=1, help="streams of one length run together")
    repo_eval.add_argument("--device", default="auto")
    repo_eval.add_argument("--precision", default="fp32", choices=["fp32", "bf16"])
    repo_eval.add_argument("--bootstrap", type=int, default=10000, help="bootstrap resamples")
    repo_eval.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    repo_eval.add_argument("--no-greedy", dest="greedy", action="store_false",
                           help="skip the greedy windows (token accuracy, exact line, edit similarity, identifiers)")

    from ncm_train.ruby_eval.cli import add_parser as add_ruby_eval

    add_ruby_eval(commands)

    bench = commands.add_parser("m3-bench", help="speed and memory of the ncm-repo (M3) trainer per variant "
                                                 "(configs/m3/bench.yaml; ncm_train/repo_benchmark.py)")
    bench.add_argument("--config", required=True, help="an ncm-repo training config with bench.variants")
    bench.add_argument("--variant", action="append", dest="variants", help="run only this variant (repeatable)")
    bench.add_argument("--warmup", type=int, help="untimed updates per variant (default: bench.warmup_steps)")
    bench.add_argument("--steps", type=int, help="timed updates per variant (default: bench.steps)")
    bench.add_argument("--check-grads", action="store_true",
                       help="also compare one micro-batch's gradients with the eager reference per variant")
    bench.add_argument("--run-dir", help="where the variants' run directories go (default: a temporary one)")
    bench.add_argument("--out", help="append one JSON line per variant to this file")
    bench.add_argument("overrides", nargs="*", help="config overrides applied to every variant")

    from ncm_train.m3data.cli import add_parser as add_m3data

    add_m3data(commands)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command in ("m3-read", "m3-pack"):  # data only: no torch, no process group
        from ncm_train.m3data.cli import run as run_m3data

        run_m3data(args)
        return
    from ncm_train.distributed import launch_environment, launched_world_size, quiet_other_processes, shutdown

    try:
        if args.command in ("tokenizer", "generator"):
            quiet_other_processes(launch_environment())
        elif launched_world_size() > 1:  # other commands look at WORLD_SIZE only; a stray RANK is ignored
            raise SystemExit(f"ncm-train {args.command} runs in one process; only training (tokenizer, generator) "
                             f"runs as several (WORLD_SIZE={launched_world_size()})")
    except ValueError as error:
        raise SystemExit(f"ncm-train {args.command}: {error}") from error
    try:
        _run(args)
    finally:
        shutdown()


def _trainer_class(config):
    """The trainer of a config: the tokenizer's, the generator's, or the ncm-repo (M3) generator's."""
    if config.stage == "tokenizer":
        from ncm_train.tokenizer_trainer import TokenizerTrainer

        return TokenizerTrainer
    if (config.get("model") or {}).get("arch") == "ncm-repo":
        from ncm_train.repo_trainer import RepoTrainer

        return RepoTrainer
    from ncm_train.generator_trainer import GeneratorTrainer

    return GeneratorTrainer


def _run(args: argparse.Namespace) -> None:
    if args.command in ("tokenizer", "generator"):
        from ncm_train.config import load_config, machine_path, machine_settings

        try:
            config = load_config(args.config, args.overrides, machine=args.machine)
        except ValueError as error:
            raise SystemExit(f"ncm-train {args.command}: {error}") from error
        if args.machine:
            settings = machine_settings(args.machine, config.stage)
            given = ", ".join(f"{key}={value}" for key, value in settings.items()) or "none for this stage"
            print(f"[config] machine settings {machine_path(args.machine).stem}: {given}", flush=True)
        if config.stage != args.command:
            raise SystemExit(f"{args.config} is a {config.stage} config, not a {args.command} config")
        TrainerClass = _trainer_class(config)
        try:
            trainer = TrainerClass(config, resume=args.resume)
        except (FileExistsError, FileNotFoundError, ValueError, NotImplementedError) as error:
            raise SystemExit(f"ncm-train {args.command}: {error}") from error
        summary = trainer.fit()
        print(json.dumps(summary), flush=True)
    elif args.command == "evaluate":
        from ncm_train.config import load_config

        try:
            config = load_config(args.config, args.overrides, machine=args.machine)
        except ValueError as error:
            raise SystemExit(f"ncm-train evaluate: {error}") from error
        TrainerClass = _trainer_class(config)
        try:
            result = TrainerClass(config, evaluate_only=True).evaluate_checkpoint(args.step, args.eval_log)
        except (FileExistsError, FileNotFoundError, ValueError) as error:
            raise SystemExit(f"ncm-train evaluate: {error}") from error
        print(json.dumps({"event": "evaluated", **result}), flush=True)
    elif args.command == "generate":
        _generate(args)
    elif args.command == "encode-codes":
        from ncm_train.codes_cache import encode_for_config
        from ncm_train.config import load_config

        try:
            config = load_config(args.config, args.overrides)
            splits = ("train", "valid") if args.split == "both" else (args.split,)
            results = encode_for_config(config, splits, out=args.out, device=args.device, limit=args.limit,
                                        overwrite=args.overwrite)
        except (FileNotFoundError, ValueError) as error:
            raise SystemExit(f"ncm-train encode-codes: {error}") from error
        print(json.dumps({"event": "encoded", "splits": results}), flush=True)
    elif args.command == "m3-bench":
        from ncm_train.repo_benchmark import run_repo_benchmark

        try:
            run_repo_benchmark(args.config, args.overrides, args.variants, warmup=args.warmup, steps=args.steps,
                               check_grads=args.check_grads, run_root=args.run_dir, out=args.out)
        except (FileExistsError, FileNotFoundError, ValueError) as error:
            raise SystemExit(f"ncm-train m3-bench: {error}") from error
    elif args.command == "benchmark":
        from ncm_train.benchmark import format_table, parse_variant, run_benchmark, write_results

        try:
            results = run_benchmark(args.config, [parse_variant(text) for text in args.variants], args.overrides,
                                    machine=args.machine, warmup=args.warmup, steps=args.steps,
                                    profile_steps=args.profile_steps, run_dir=args.run_dir,
                                    check_grads=args.check_grads)
        except (FileExistsError, FileNotFoundError, ValueError) as error:
            raise SystemExit(f"ncm-train benchmark: {error}") from error
        print(format_table(results), flush=True)
        if args.out:
            write_results(results, args.out)
    elif args.command == "continue" and args.prompts_jsonl:
        _continue_jsonl(args)
    elif args.command == "continue":
        from pathlib import Path

        from ncm_train.continuation import continue_prompt, load_runtime

        try:
            # a text file's final line break is not part of the prompt
            text = Path(args.prompt_file).read_text(encoding="utf-8").rstrip("\r\n") if args.prompt_file \
                else args.prompt
            for name in ("samples", "windows", "batch_size"):
                if getattr(args, name) is not None and getattr(args, name) < 1:
                    raise ValueError(f"--{name.replace('_', '-')} must be at least 1")
            runtime = load_runtime(args.checkpoint_dir, args.device, args.precision)
            result = continue_prompt(runtime, text, samples=args.samples, windows=args.windows, seed=args.seed,
                                     temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                                     batch_size=args.batch_size, file_start=args.file_start, path=args.path)
        except (FileNotFoundError, ValueError) as error:
            raise SystemExit(f"ncm-train continue: {error}") from error
        if result["note"]:
            print(f"[continue] note: {result['note']}", flush=True)
        print(f"[prompt] {result['prompt']}", flush=True)
        for number, sample in enumerate(result["continuations"], 1):
            print(f"[continuation {number}] {sample['text']}", flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif args.command == "continue-eval":
        from pathlib import Path

        from ncm_train.config import load_config
        from ncm_train.continuation import evaluate_export

        try:
            config = load_config(args.config, args.overrides)
            result = evaluate_export(args.checkpoint_dir, config, baseline=args.baseline,
                                     max_windows=args.max_windows, greedy_windows=args.greedy_windows,
                                     batch_size=args.batch_size, device=args.device, precision=args.precision)
        except (FileNotFoundError, ValueError, NotImplementedError) as error:
            raise SystemExit(f"ncm-train continue-eval: {error}") from error
        print(json.dumps(result, indent=2), flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    elif args.command == "compressor-gate":
        _compressor_gate(args)
    elif args.command == "repo-eval":
        from ncm_train.repo_eval import run as run_repo_eval

        if args.batch_size < 1 or args.bootstrap < 1 or (args.limit is not None and args.limit < 1):
            raise SystemExit("ncm-train repo-eval: --batch-size, --bootstrap and --limit must be at least 1")
        contexts = [name.strip() for name in args.contexts.split(",") if name.strip()] if args.contexts else None
        try:
            run_repo_eval(args.set, args.checkpoint_dir, args.out, labels=args.label, contexts=contexts,
                          limit=args.limit, batch_size=args.batch_size, device=args.device, precision=args.precision,
                          resamples=args.bootstrap, seed=args.seed, greedy=args.greedy, targets_file=args.targets)
        except (FileNotFoundError, ValueError) as error:
            raise SystemExit(f"ncm-train repo-eval: {error}") from error
    elif args.command == "ruby-eval":
        from ncm_train.ruby_eval.cli import run as run_ruby_eval

        run_ruby_eval(args)
    elif args.command == "export":
        from ncm_train.export import export

        try:
            export(args.out, tokenizer_run=args.tokenizer_run, generator_run=args.generator_run,
                   overwrite_tokenizer=args.overwrite_tokenizer, tokenizer=args.tokenizer, weights=args.weights,
                   data_samples=args.data_samples)
        except (FileExistsError, FileNotFoundError, ValueError) as error:
            raise SystemExit(f"ncm-train export: {error}") from error
    else:
        from ncm_train.check import format_report, run_check, write_report
        from ncm_train.config import load_config

        try:
            # the finalized config: stage defaults and validation apply, so the validation windows
            # and the treatment of pad positions are the ones a run with this config trains with
            config = load_config(args.config)
            result = run_check(
                args.checkpoint_dir, config.data, device=args.device, precision=args.precision,
                max_windows=args.max_windows, generator_windows=args.generator_windows,
                batch_size=args.batch_size, upstream_path=config.upstream.path,
                ignore_pad=bool(config.train.get("ignore_pad_in_loss", True)),
            )
        except (ValueError, NotImplementedError) as error:
            raise SystemExit(f"ncm-train check: {error}") from error
        print(format_report(result))
        if args.out:
            write_report(result, args.out)


def _compressor_gate(args: argparse.Namespace) -> None:
    from ncm_train.compressor_gate import gate_verdict, read_files, render, run_gate

    try:
        files = read_files(args.files)
        if args.limit:
            files = files[: args.limit]
        baseline = json.loads(Path(args.baseline).read_text()) if args.baseline else None
        summary, records = run_gate(args.export, files, args.layout, headers=not args.no_headers, device=args.device,
                                    batch_size=args.batch_size, per_level=not args.no_levels, parse=not args.no_parse,
                                    ruby=args.ruby, log=lambda line: print(line, file=sys.stderr, flush=True))
        if baseline is not None:
            summary["verdict"] = gate_verdict(summary, baseline)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"ncm-train compressor-gate: {error}") from error
    print(render(summary), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.per_file:
        with open(args.per_file, "w", encoding="utf-8") as fh:
            for record in records:
                fh.write(json.dumps(record) + "\n")


def completion_line(record: dict) -> str:
    """One JSONL line of the completions file. ASCII-escaped: a raw U+2028, U+2029 or U+0085 inside a completion
    would be a line break to readers that split with str.splitlines()."""
    return json.dumps(record) + "\n"


def _continue_jsonl(args: argparse.Namespace) -> None:
    """`ncm-train continue --prompts-jsonl`: completions of every prompt of a file, as JSONL, then a summary, printed
    and written beside it as `<out>.meta.json`. The completions go to `<out>.<pid>-<random>.partial` first and are
    renamed to `<out>` when every prompt is done, so a failed run leaves no file that looks finished and does not
    block the retry. The name is the run's own: two runs started on one `--out` never write into one file."""
    import os
    import secrets
    import time

    from ncm_train.continuation import continue_jsonl, load_runtime, prompt_capacity, read_prompts
    from ncm_train.repo_runtime import is_repo_runtime

    out = Path(args.out) if args.out else None
    try:
        if out is None:
            raise ValueError("--prompts-jsonl needs --out (the completions file)")
        if args.path is not None:
            raise ValueError("--path names one prompt's file: give it with --prompt or --prompt-file")
        meta = out.with_name(out.name + ".meta.json")
        partial = out.with_name(f"{out.name}.{os.getpid()}-{secrets.token_hex(3)}.partial")
        for path in (out, meta):
            if path.exists():
                raise FileExistsError(f"Output already exists: {path}")
        for name in ("samples", "windows", "batch_size"):
            if getattr(args, name) is not None and getattr(args, name) < 1:
                raise ValueError(f"--{name.replace('_', '-')} must be at least 1")
        prompts = read_prompts(args.prompts_jsonl)
        runtime = load_runtime(args.checkpoint_dir, args.device, args.precision)
        # checks the sampling settings and encodes every prompt now: a bad flag or an empty prompt writes nothing
        records = continue_jsonl(runtime, prompts, samples=args.samples, windows=args.windows, seed=args.seed,
                                 temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                                 batch_size=args.batch_size, fit=args.fit_prompt, file_start=args.file_start)
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        raise SystemExit(f"ncm-train continue: {error}") from error
    length, repo = prompt_capacity(runtime), is_repo_runtime(runtime)
    out.parent.mkdir(parents=True, exist_ok=True)
    started, padded, longer, mismatched = time.monotonic(), 0, 0, 0
    try:
        with partial.open("x", encoding="utf-8") as stream:
            for number, record in enumerate(records, 1):
                stream.write(completion_line(record))
                stream.flush()
                padded += int(record["padded"])
                fitted = record.get("prompt_fit")
                longer += int(record["prompt_tokens"] > length if fitted is None else fitted["rule"] == "last tokens")
                mismatched += record["whitespace_mismatch"]
                print(f"[continue] {number}/{len(prompts)} {record['name']}: {record['prompt_tokens']} prompt tokens"
                      f"{' (padded)' if record['padded'] else ''}", file=sys.stderr, flush=True)
    except ValueError as error:
        raise SystemExit(f"ncm-train continue: {error} (partial completions in {partial})") from error
    if out.exists():
        raise SystemExit(f"ncm-train continue: {out} appeared while running; the completions are in {partial}")
    partial.rename(out)
    if padded:
        print(f"[continue] note: {padded} of {len(prompts)} prompts have fewer than the {length} tokens the model was "
              f"trained with; they are padded at the end and the result may be worse", file=sys.stderr, flush=True)
    if mismatched:
        print(f"[continue] note: {mismatched} of {len(prompts) * args.samples} samples do not start with their "
              f"prompt's trailing whitespace; kept as written", file=sys.stderr, flush=True)
    provenance = runtime.provenance
    summary = {"prompts": len(prompts), "samples_per_prompt": args.samples,
               "batch_size": min(args.batch_size or args.samples, args.samples), "windows": args.windows,
               "seed": args.seed,
               "window_tokens": runtime.window if repo else length,
               **({"context_tokens": length, "file_start": runtime.file_start} if repo else {}),
               "fit_prompt": args.fit_prompt, "padded_prompts": padded,
               "prompts_cut_to_last_window": longer,
               "whitespace_mismatch_samples": mismatched,
               "sampling": {key: runtime.sampling[key] for key in ("temperature", "top_k", "top_p")},
               **provenance, "prompts_jsonl": str(args.prompts_jsonl), "out": str(out),
               "seconds": round(time.monotonic() - started, 1)}
    with meta.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def _generate(args: argparse.Namespace) -> None:
    from ncm_train.generate import format_text, generate, parse_level_temperatures

    out = Path(args.out) if args.out else None
    try:
        if out is not None and out.exists():
            raise FileExistsError(f"Output already exists: {out}")
        settings, records = generate(
            args.checkpoint_dir, config=args.config, samples=args.samples, batch_size=args.batch_size,
            seed=args.seed, temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
            level_temperatures=parse_level_temperatures(args.level_temperatures), device=args.device,
            precision=args.precision, kv_cache=args.kv_cache, compile=args.compile,
            resize_matmul=args.resize_matmul, cuda_graphs=args.cuda_graphs)
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        raise SystemExit(f"ncm-train generate: {error}") from error
    print(settings.describe(), file=sys.stderr, flush=True)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
    width = max(40, min(100, shutil.get_terminal_size((96, 24)).columns))
    with out.open("x", encoding="utf-8") if out is not None else contextlib.nullcontext() as stream:
        for number, record in enumerate(records, 1):
            line = json.dumps(record, ensure_ascii=False)
            print(line if args.format == "jsonl" else format_text(record, number, width) + "\n", flush=True)
            if stream is not None:
                stream.write(line + "\n")
                stream.flush()


if __name__ == "__main__":
    main()
