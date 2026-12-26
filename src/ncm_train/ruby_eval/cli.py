"""Command line: `ncm-train ruby-eval reference | syntax | judge-ppl | texts | prompts | passk`.

`syntax` and `judge-ppl` score a samples JSONL (`ncm-train generate --format jsonl`, or {"text": ...}) next to
real held-out windows: `--reference FILE` (written by `reference`) or N windows of a training config's
validation split (`--config`, default configs/ruby/generator.yaml) drawn with `--seed`. Reports: JSON to `--out`
(and stdout), a Markdown table to stderr. `texts` writes the file a llama.cpp judge reads (`llama-perplexity
-f`) and counts repeats. `prompts` and `passk`: MultiPL-E Ruby pass@k of a continuation model. Guide:
docs/ruby.md."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

from ncm_train.ruby_eval import samples as samples_mod

DEFAULT_CONFIG = "configs/ruby/generator.yaml"


def _fail(command: str, message: object) -> SystemExit:
    return SystemExit(f"ncm-train ruby-eval {command}: {message}")


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def _reference_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("reference windows")
    group.add_argument("--reference", help="reference JSONL (from `reference`); default: drawn from --config")
    group.add_argument("--config", default=DEFAULT_CONFIG,
                       help=f"training config whose windows are drawn (default {DEFAULT_CONFIG}: full 128-token "
                            f"windows, as the generator trains on)")
    group.add_argument("--vocab", help="BPE vocabulary pickle (default: the one beside the config's tokenizer.path, "
                                       "or export_files.bpe_vocab of a compressor config)")
    group.add_argument("--split", default="valid", choices=["valid", "train"])
    group.add_argument("--reference-n", type=int, default=1000, help="windows to draw (0: no reference)")
    group.add_argument("--seed", type=int, default=0, help="seed of the window draw")
    group.add_argument("--keep-after-eos", action="store_true", help="do not cut at <|endoftext|> (cut_at_eos false)")


def add_parser(commands) -> argparse.ArgumentParser:
    """The `ruby-eval` command and its subcommands, on the subparsers of `ncm-train`."""
    parser = commands.add_parser("ruby-eval", help="Ruby evaluation: syntax, judge perplexity, pass@k "
                                                   "(docs/ruby.md)", description=__doc__)
    sub = parser.add_subparsers(dest="ruby_command", required=True)

    ref = sub.add_parser("reference", help="write N decoded held-out windows to a JSONL")
    _reference_args(ref)
    ref.add_argument("--out", required=True)

    syn = sub.add_parser("syntax", help="Prism parse errors of samples vs reference windows (Ruby >= 3.4)")
    syn.add_argument("samples", nargs="?", help="samples JSONL (omit: reference only)")
    _reference_args(syn)
    syn.add_argument("--ruby", default="ruby", help="Ruby >= 3.4 (Prism)")
    syn.add_argument("--batch-size", type=int, default=256, help="texts per message to the Ruby process")
    syn.add_argument("--out", help="write the JSON report here")

    ppl = sub.add_parser("judge-ppl", help="Hugging Face judge-LM perplexity of samples vs reference windows")
    ppl.add_argument("samples", nargs="?", help="samples JSONL (omit: reference only)")
    _reference_args(ppl)
    ppl.add_argument("--model", default=None, help="Hugging Face model id (default Qwen/Qwen2.5-Coder-0.5B)")
    ppl.add_argument("--revision", help="model revision (commit) to pin")
    ppl.add_argument("--batch-size", type=int, default=2, help="texts per forward (2: under 4 GB RSS on CPU)")
    ppl.add_argument("--max-length", type=int, default=512, help="judge tokens per text (longer: truncated)")
    ppl.add_argument("--device", default="auto", help="auto (cuda, mps, cpu), cpu, mps, cuda")
    ppl.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples for the 95 %% CI (0: none)")
    ppl.add_argument("--out", help="write the JSON report here")

    texts = sub.add_parser("texts", help="the texts of a samples or reference JSONL as one file for "
                                         "llama-perplexity, plus distinct 4-grams and doubled words")
    texts.add_argument("samples", help="samples JSONL (or a reference JSONL from `reference`)")
    texts.add_argument("--out", required=True, help="text file to write: the texts, a blank line between two")

    prompts = sub.add_parser("prompts", help="MultiPL-E Ruby problems as JSONL for `ncm-train continue "
                                             "--prompts-jsonl`")
    prompts.add_argument("--dataset", required=True, help="humaneval-rb, mbpp-rb, or a problems parquet / JSONL")
    prompts.add_argument("--data-dir", default="data/multipl-e")
    prompts.add_argument("--out", required=True, help="JSONL to write (refused if it exists)")

    pk = sub.add_parser("passk", help="MultiPL-E Ruby pass@k of completions (runs the programs: see docs/ruby.md)")
    pk.add_argument("--dataset", required=True, help="humaneval-rb, mbpp-rb, or a problems parquet / JSONL")
    pk.add_argument("--data-dir", default="data/multipl-e")
    pk.add_argument("--completions", required=True, help="JSONL {name, completions: [...]} or a MultiPL-E parquet")
    pk.add_argument("--workers", type=int, help="parallel programs (default min(8, CPUs))")
    pk.add_argument("--timeout", type=float, default=5.0, help="seconds per program (MultiPL-E's eval_ruby.py: 5)")
    pk.add_argument("--allow-partial", action="store_true", help="score completions for only some problems")
    pk.add_argument("--ruby", default="ruby")
    pk.add_argument("--skip-unknown", action="store_true", help="leave out completions for names not in the dataset")
    pk.add_argument("--no-truncate", action="store_true", help="do not cut completions at the stop tokens")
    pk.add_argument("--ks", default="1,10,100", help="k values (reported where every problem has n >= k)")
    pk.add_argument("--results", help="write one JSON line per program here")
    pk.add_argument("--force", action="store_true", help="overwrite an existing --results file")
    pk.add_argument("--out", help="write the JSON summary here")
    return parser


def _load_config(args):
    from ncm_train.config import load_config

    return load_config(args.config)


def _vocab(args, config) -> dict[int, bytes]:
    if args.vocab:
        path = Path(args.vocab)
    elif config.stage == "generator":
        from ncm_train.data import tokenizer_vocab

        return tokenizer_vocab(config.tokenizer.path)
    elif config.get("export_files", {}).get("bpe_vocab"):
        path = Path(config.export_files.bpe_vocab)
    else:
        raise ValueError(f"{args.config} names no BPE vocabulary: give --vocab")
    with open(path, "rb") as stream:
        vocab = pickle.load(stream)
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError(f"{path} is not a BPE vocabulary (a dict of token id -> bytes)")
    return vocab


def _window(config) -> int:
    """Tokens per window of a run: the compressor's context_length (a generator's context less its prefix)."""
    if config.stage == "tokenizer":
        return int(config.vqvae.context_length)
    return int(config.model.context_length) - int(config.model.prefix_len)


def _references(args) -> tuple[list[dict], tuple[int, int]]:
    """The reference records and the (eos, pad) ids of their tokens."""
    if args.reference:
        return samples_mod.read_samples(args.reference), samples_mod.special_ids()
    if args.reference_n <= 0:
        return [], samples_mod.special_ids()
    config = _load_config(args)
    records = samples_mod.reference_windows(config.data, _vocab(args, config), args.reference_n, args.seed,
                                            args.split, cut_at_eos=not args.keep_after_eos, window=_window(config))
    return records, samples_mod.special_ids(config.data)


def _reference_info(args, n: int) -> dict:
    if args.reference:
        return {"file": args.reference, "n": n}
    return {"config": args.config, "split": args.split, "n": n, "seed": args.seed,
            "cut_at_eos": not args.keep_after_eos}


def _sets(args, command: str) -> tuple[dict[str, list[dict]], tuple[int, int]]:
    """The texts to score: samples and / or reference windows. Refuses an empty samples file."""
    sets = {}
    try:
        if args.samples:
            sets["samples"] = samples_mod.read_samples(args.samples)
            if not sets["samples"]:
                raise ValueError(f"no samples in {args.samples}")
        references, ids = _references(args)
    except (OSError, ValueError) as error:
        raise _fail(command, error) from error
    if references:
        sets["reference"] = references
    if not sets:
        raise _fail(command, "nothing to score (no samples, --reference-n 0)")
    return sets, ids


def _check_out(command: str, out: str | None) -> None:
    """Refuse an --out that cannot be written, before any work: a long run is not lost at its end."""
    if not out:
        return
    path = Path(out).absolute()
    if not path.parent.is_dir():
        raise _fail(command, f"--out {out}: no directory {path.parent}")
    if path.is_dir():
        raise _fail(command, f"--out {out}: is a directory")
    if not os.access(path if path.exists() else path.parent, os.W_OK):
        raise _fail(command, f"--out {out}: not writable")


def _emit(report: dict, markdown: str, out: str | None) -> None:
    """The report to stdout (JSON) and stderr (Markdown) first, then to `out`: a file that cannot be written loses
    nothing."""
    text = json.dumps(report, indent=1)
    print(text, flush=True)
    print(markdown, file=sys.stderr)
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")


def _syntax(args) -> None:
    from ncm_train.ruby_eval import syntax

    sets, (eos, pad) = _sets(args, "syntax")
    report: dict = {"metric": "prism_syntax"}
    try:
        with syntax.PrismParser(args.ruby, args.batch_size) as parser:
            for name, records in sets.items():
                report[name] = syntax.summarize(syntax.score(records, parser, eos, pad))
                _log(f"syntax: {name} {len(records):,} texts parsed")
    except syntax.PrismError as error:
        raise _fail("syntax", error) from error
    if "reference" in sets:
        report["reference_source"] = _reference_info(args, len(sets["reference"]))
    _emit(report, syntax.render(report), args.out)


def _judge(args) -> None:
    from ncm_train.ruby_eval import judge

    sets, _ = _sets(args, "judge-ppl")
    model_id = args.model or judge.DEFAULT_MODEL
    try:
        model, tokenizer, device = judge.load_judge(model_id, args.device, args.revision)
    except ImportError as error:
        raise _fail("judge-ppl", f"{error}; run it with uv run --with \"transformers>=4.56\" ...") from error
    report: dict = {
        "metric": "judge_ppl",
        "judge": {"model": model_id, "revision": args.revision, "max_length": args.max_length, "device": device},
    }
    for name, records in sets.items():
        started = time.time()
        sums, counts = judge.text_nll(
            model, tokenizer, [r["text"] for r in records], args.batch_size, args.max_length, device
        )
        seeds = [r["seed"] for r in records] if all("seed" in r for r in records) else None
        report[name] = judge.ppl_stats(sums, counts, seeds, args.bootstrap)
        if all("raw_ids" in r for r in records):  # the repetition guard: unigram entropy of the model's ids
            report[name]["mean_unigram_entropy"] = judge.mean_unigram_entropy([r["raw_ids"] for r in records])
        _log(f"judge-ppl: {name} {len(records):,} texts in {time.time() - started:.0f} s")
    if "reference" in sets:
        report["reference_source"] = _reference_info(args, len(sets["reference"]))
    _emit(report, judge.render(report), args.out)


def _texts(args) -> None:
    try:
        texts = [record["text"] for record in samples_mod.read_samples(args.samples)]
        if not texts:
            raise ValueError(f"no samples in {args.samples}")
        Path(args.out).write_text(samples_mod.judge_text(texts), encoding="utf-8")
    except (OSError, ValueError) as error:
        raise _fail("texts", error) from error
    report = {"file": args.out, "n": len(texts), "distinct_4grams": round(samples_mod.distinct_4grams(texts), 4),
              "doubled_words": samples_mod.doubled_words(texts)}
    markdown = "\n".join(["| metric | value |", "|---|---:|", f"| texts | {len(texts):,} |",
                          f"| distinct 4-grams | {report['distinct_4grams']:.3f} |",
                          f"| texts with a doubled word | {report['doubled_words']} |"])
    _emit(report, markdown, None)


def _prompts(args) -> None:
    from ncm_train.ruby_eval import passk

    try:
        count = passk.write_prompts(passk.load_problems(args.dataset, args.data_dir), args.out)
    except (OSError, ValueError, KeyError) as error:
        raise _fail("prompts", error) from error
    _log(f"prompts: {count} problems -> {args.out}")


def _parse_ks(text: str) -> tuple[int, ...]:
    """--ks: comma-separated positive integers, no empty items ("1,10,100")."""
    ks = []
    for item in text.split(","):
        item = item.strip()
        if not (item.isascii() and item.isdigit()) or int(item) < 1:
            raise _fail("passk", f"--ks takes comma-separated positive integers, like 1,10,100; got {text!r}")
        ks.append(int(item))
    return tuple(ks)


def _passk(args) -> None:
    from ncm_train.ruby_eval import passk

    ks = _parse_ks(args.ks)  # before anything is loaded or run
    if args.results and Path(args.results).exists() and not args.force:
        raise _fail("passk", f"{args.results} exists (--force to overwrite)")
    try:
        problems = passk.load_problems(args.dataset, args.data_dir)
        completions = passk.load_completions(args.completions)
    except (OSError, ValueError, KeyError) as error:
        raise _fail("passk", error) from error
    stream = None

    def write(result: dict) -> None:  # one line per program as it finishes; opened at the first one,
        nonlocal stream  # so a run refused by evaluate's checks leaves an existing file alone
        if stream is None:
            stream = open(args.results, "w", encoding="utf-8")  # noqa: SIM115 - closed below
        stream.write(json.dumps(result, ensure_ascii=False) + "\n")
        stream.flush()

    try:
        results = passk.evaluate(
            problems,
            completions,
            args.workers,
            args.timeout,
            args.ruby,
            not args.no_truncate,
            args.skip_unknown,
            args.allow_partial,
            on_result=write if args.results else None,
            log=_log,
        )
    except ValueError as error:
        raise _fail("passk", error) from error
    finally:
        if stream:
            stream.close()
    summary = {"dataset": args.dataset, "timeout": args.timeout, **passk.summarize(results, problems, ks)}
    label = " (subset)" if summary["subset"] else ""
    lines = ["| metric | value |", "|---|---:|"]
    lines += [f"| {k}{label} | {v:.4f} |" for k, v in summary["pass_at_k"].items()]
    if summary["subset"]:
        lines += [f"| {k}, missing problems as 0 | {v:.4f} |" for k, v in summary["pass_at_k_missing_as_0"].items()]
    lines += [
        f"| problems with completions | {summary['problems_with_completions']} / {summary['problems']} |",
        f"| programs | {summary['programs']:,} |",
        f"| statuses | {', '.join(f'{s} {c}' for s, c in summary['statuses'].items())} |",
    ]
    _emit(summary, "\n".join(lines), args.out)


def run(args: argparse.Namespace) -> None:
    command = args.ruby_command
    _check_out(command, args.out)
    if command == "reference":
        try:
            records, _ = _references(args)
            samples_mod.write_records(args.out, records)
        except (OSError, ValueError) as error:
            raise _fail("reference", error) from error
        _log(f"reference: {len(records):,} windows -> {args.out}")
    elif command == "syntax":
        _syntax(args)
    elif command == "judge-ppl":
        _judge(args)
    elif command == "texts":
        _texts(args)
    elif command == "prompts":
        _prompts(args)
    else:
        _passk(args)
