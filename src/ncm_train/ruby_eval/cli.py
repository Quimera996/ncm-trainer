"""Command line: `ncm-train ruby-eval reference | syntax | judge-ppl | texts | prompts | passk | search |
search-show | search-link | repair-loop`.

`syntax` and `judge-ppl` score a samples JSONL (`ncm-train generate --format jsonl`, or {"text": ...}) next to
real held-out windows: `--reference FILE` (written by `reference`) or N windows of a training config's
validation split (`--config`, default configs/ruby/generator.yaml) drawn with `--seed`. Reports: JSON to `--out`
(and stdout), a Markdown table to stderr. `texts` writes the file a llama.cpp judge reads (`llama-perplexity
-f`) and counts repeats. `prompts` and `passk`: MultiPL-E Ruby pass@k of a continuation model. `search`: its
completions by syntax-guided search (`search.py`), `search-show` one problem's search tree, `search-link` the
trace with each final completion's test result. `repair-loop`: completions of a continuation model checked by
Prism and repaired by the model (`ncm_train.ruby_eval.repair`), for `passk`. Guide: docs/ruby.md."""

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

    rl = sub.add_parser("repair-loop", help="complete MultiPL-E Ruby prompts with a continuation model, parse each "
                                            "completion with Prism and let the model repair it (nothing is run)")
    rl.add_argument("--checkpoint-dir", required=True, help="export directory of a continuation model (M2.1)")
    rl.add_argument("--dataset", required=True, help="humaneval-rb, mbpp-rb, or a problems parquet / JSONL "
                                                     "(`prompts` writes one)")
    rl.add_argument("--data-dir", default="data/multipl-e")
    rl.add_argument("--out", required=True, help="completions JSONL for `passk --completions` (refused if it exists)")
    rl.add_argument("--trace", help="trace JSONL of every step (default: <out>.trace.jsonl)")
    rl.add_argument("--samples", type=int, default=1, help="completions per problem (default 1)")
    rl.add_argument("--max-repairs", type=int, default=3,
                    help="repairs per sample after the first completion (default 3: at most 4 windows per sample)")
    rl.add_argument("--batch-size", type=int, help="windows drawn at a time (default: all of a step at once); as "
                                                   "for `continue`, the samples depend on it")
    rl.add_argument("--limit", type=int, help="the first N problems only")
    rl.add_argument("--seed", type=int, default=7)
    rl.add_argument("--temperature", type=float, help="default: the export's generation.temperature; 0 = greedy")
    rl.add_argument("--top-k", type=int)
    rl.add_argument("--top-p", type=float)
    rl.add_argument("--device", default="auto")
    rl.add_argument("--precision", default="fp32", choices=["fp32", "bf16"], help="bf16 is used on CUDA only")
    rl.add_argument("--ruby", default="ruby", help="Ruby >= 3.4 (Prism)")
    rl.add_argument("--fit-prompt", choices=["tokens", "comments"], default="comments",
                    help="a prompt over 128 tokens: comments = drop whole comment lines from the top first (default, "
                         "as the M2.1 pairs were made), tokens = keep its last 128 tokens (as `continue` by default). "
                         "Compare runs made with the same rule")
    rl.add_argument("--pairs-manifest", help="manifest.json of the M2.1 pairs: warn when the Ruby or Prism version it "
                                             "records differs from this one's")
    rl.add_argument("--file-start", choices=["file", "none"],
                    help="ncm-repo models: file = each prompt gets the one EOS a file start has in training (default: "
                         "MultiPL-E prompts are standalone files), none = no head; refused for M2 models")
    se = sub.add_parser("search", help="completions of MultiPL-E Ruby problems by syntax-guided search: windows "
                                       "checked by Prism, the unfinished ones continued (docs/ruby.md)")
    se.add_argument("--checkpoint-dir", required=True, help="export directory of a continuation model")
    se.add_argument("--dataset", required=True, help="humaneval-rb, mbpp-rb, or a problems parquet / JSONL (as "
                                                     "`prompts` writes: name, prompt, tests, stop_tokens)")
    se.add_argument("--data-dir", default="data/multipl-e")
    se.add_argument("--out", required=True, help="completions JSONL for `passk` (refused if it exists); the run's "
                                                 "summary goes to <out>.meta.json")
    se.add_argument("--trace", help="write every round and candidate here, one JSON line per problem")
    se.add_argument("--candidates", type=int, default=20, help="K: windows per round (default 20)")
    se.add_argument("--keep", type=int, default=4, help="B: alive candidates continued in the next round (default 4)")
    se.add_argument("--rounds", type=int, default=3, help="R: rounds at most (default 3); budget K x R windows")
    se.add_argument("--samples", type=int, default=20, help="S: completions written per problem (default 20)")
    se.add_argument("--keep-rule", default="fewest-unclosed", choices=["fewest-unclosed", "random"],
                    help="which alive candidates are kept: fewest unclosed constructs first, or a seeded shuffle")
    se.add_argument("--no-restart", action="store_true",
                    help="stop when a round has no alive candidate (default: the next round samples from the "
                         "prompt again, so the budget is spent)")
    se.add_argument("--limit", type=int, help="only the first N problems")
    se.add_argument("--seed", type=int, default=7)
    se.add_argument("--temperature", type=float, help="default: the export's generation.temperature; 0 = greedy")
    se.add_argument("--top-k", type=int)
    se.add_argument("--top-p", type=float)
    se.add_argument("--batch-size", type=int, help="windows per model call (default: a whole round)")
    se.add_argument("--device", default="auto")
    se.add_argument("--precision", default="fp32", choices=["fp32", "bf16"], help="bf16 is used on CUDA only")
    se.add_argument("--ruby", default="ruby", help="Ruby >= 3.4 (Prism)")
    se.add_argument("--file-start", choices=["file", "none"],
                    help="ncm-repo models: file = each prompt gets the one EOS a file start has in training (default: "
                         "MultiPL-E prompts are standalone files), none = no head; refused for M2 models")

    show = sub.add_parser("search-show", help="one problem's search from a `search --trace` file: every round's "
                                              "input, every candidate's raw window, cut, verdict and Prism errors")
    show.add_argument("trace", help="trace JSONL written by `search --trace` (or `search-link`)")
    show.add_argument("name", help="problem name, e.g. HumanEval_0_has_close_elements")
    show.add_argument("--width", type=int, default=0, help="cut text lines at this many characters (0: whole)")
    show.add_argument("--compact", action="store_true", help="one line per candidate, no texts")
    show.set_defaults(out=None)

    link = sub.add_parser("search-link", help="a `search --trace` file with each final completion's test result "
                                              "(`passk --results`) added")
    link.add_argument("--trace", required=True, help="trace JSONL written by `search --trace`")
    link.add_argument("--results", required=True, help="`passk --results` JSONL of the search's completions")
    link.add_argument("--completions", required=True,
                      help="the search's completions JSONL (`search --out`), checked against the trace's texts")
    link.add_argument("--out", required=True, help="trace JSONL to write (refused if it exists)")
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


def _repair_loop(args, model=None) -> dict:
    """`repair-loop`: completions, trace and summary (`ncm_train.ruby_eval.repair`). The completions and the trace are
    written as `<file>.<pid>-<random>.partial` and renamed when every problem is done; the summary goes to stdout and
    `<out>.meta.json`. `model`: a `repair.Model` to use instead of the export (tests)."""
    import secrets

    from ncm_train.ruby_eval import passk, repair
    from ncm_train.ruby_eval.syntax import PrismError, PrismParser

    out = Path(args.out)
    trace = Path(args.trace) if args.trace else out.with_name(out.name + ".trace.jsonl")
    meta = out.with_name(out.name + ".meta.json")
    for path in (out, trace, meta):
        if path.exists():
            raise _fail("repair-loop", f"{path} exists")
    for name in ("samples", "batch_size", "limit"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            raise _fail("repair-loop", f"--{name.replace('_', '-')} must be at least 1")
    if args.max_repairs < 0:
        raise _fail("repair-loop", "--max-repairs must be at least 0")
    try:
        problems = list(passk.load_problems(args.dataset, args.data_dir).values())[: args.limit]
        if not problems:
            raise ValueError(f"no problems in {args.dataset}")
        provenance, sampling = {}, {}
        if model is None:
            from ncm_train.continuation import _set_sampling, load_runtime, set_file_start

            runtime = load_runtime(args.checkpoint_dir, args.device, args.precision)
            set_file_start(runtime, getattr(args, "file_start", None), default="file")
            sampling = _set_sampling(runtime, args.temperature, args.top_k, args.top_p)
            provenance = runtime.provenance
            model = repair.RuntimeModel(runtime)
        parser = PrismParser(args.ruby)
    except (OSError, ValueError, KeyError, PrismError) as error:
        raise _fail("repair-loop", error) from error

    def seed_for(name: str):
        def seed() -> None:
            import torch

            from ncm_train.continuation import prompt_seed

            torch.manual_seed(prompt_seed(args.seed, name))
        return seed

    tag = f"{os.getpid()}-{secrets.token_hex(3)}"
    partial_out, partial_trace = (path.with_name(f"{path.name}.{tag}.partial") for path in (out, trace))
    started, records = time.monotonic(), []
    versions = repair.ruby_versions(args.ruby)
    for warning in repair.version_warnings(versions, args.pairs_manifest):
        _log(f"repair-loop warning: {warning}")
    loop = repair.RepairLoop(model, parser, args.max_repairs, args.batch_size, fit=args.fit_prompt)
    try:
        with partial_out.open("x", encoding="utf-8") as completions, partial_trace.open("x", encoding="utf-8") as steps:
            for number, (record, lines) in enumerate(loop.run(problems, args.samples, seed_for), 1):
                completions.write(json.dumps(record) + "\n")
                completions.flush()
                steps.writelines(json.dumps(line) + "\n" for line in lines)
                steps.flush()
                records.append(record)
                _log(f"repair-loop {number}/{len(problems)} {record['name']}: {record['windows']} windows, "
                     f"{record['clean']}/{args.samples} parse clean ({record['repaired']} after a repair)")
    except (ValueError, PrismError) as error:
        raise _fail("repair-loop", f"{error} (partial output in {partial_out})") from error
    finally:
        parser.close()
    partial_out.rename(out)
    partial_trace.rename(trace)
    summary = {**repair.summarize(records, args.samples, args.max_repairs), "dataset": str(args.dataset),
               "seed": args.seed, "batch_size": args.batch_size, "fit_prompt": args.fit_prompt, "sampling": sampling,
               **versions, **provenance,
               "out": str(out), "trace": str(trace), "seconds": round(time.monotonic() - started, 1)}
    meta.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    shown = {key: value for key, value in summary.items() if key != "windows_by_problem"}
    print(json.dumps(shown), flush=True)
    return summary
def _search(args) -> None:
    """`search`: completions JSONL and trace (each written to a partial file as each problem finishes, renamed when
    every problem is done), then the summary to stdout and <out>.meta.json. Settings, outputs and every prompt are
    checked before anything is generated."""
    import resource
    import secrets
    import statistics

    from ncm_train.ruby_eval import passk, search, syntax

    out = Path(args.out)
    meta = out.with_name(out.name + ".meta.json")
    run_id = f"{os.getpid()}-{secrets.token_hex(3)}"
    partial = out.with_name(f"{out.name}.{run_id}.partial")
    trace_path = Path(args.trace) if args.trace else None
    trace_partial = trace_path.with_name(f"{trace_path.name}.{run_id}.partial") if trace_path else None
    parser = None
    try:
        settings = search.Settings(args.candidates, args.keep, args.rounds, args.samples, args.keep_rule,
                                   not args.no_restart)
        for path in (out, meta, trace_path):
            if path is not None and path.exists():
                raise FileExistsError(f"Output already exists: {path}")
        if trace_path is not None:
            folder = trace_path.absolute().parent
            if not folder.is_dir():
                raise FileNotFoundError(f"--trace {trace_path}: no directory {folder}")
            if not os.access(folder, os.W_OK):
                raise PermissionError(f"--trace {trace_path}: {folder} is not writable")
        if args.batch_size is not None and args.batch_size < 1:
            raise ValueError("--batch-size must be at least 1")
        problems = list(passk.load_problems(args.dataset, args.data_dir).values())
        if args.limit is not None:
            problems = problems[: max(0, args.limit)]
        if not problems:
            raise ValueError("no problems")
        parser = syntax.PrismParser(args.ruby)
        model, provenance = search.load_model(args.checkpoint_dir, args.device, args.precision, args.temperature,
                                              args.top_k, args.top_p, args.batch_size,
                                              file_start=getattr(args, "file_start", None))
        # encodes and checks every prompt now: an empty one fails before anything is generated or written
        results = search.search(model, problems, settings, parser.parse, args.seed)
    except (OSError, KeyError, ValueError, syntax.PrismError) as error:
        if parser is not None:
            parser.close()
        raise _fail("search", error) from error
    started = time.monotonic()
    records = []
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with partial.open("x", encoding="utf-8") as stream, \
                (trace_partial.open("x", encoding="utf-8") if trace_partial else open(os.devnull, "w")) as traces:
            for number, result in enumerate(results, 1):
                record = result["record"]
                records.append(record)
                stream.write(json.dumps(record) + "\n")
                stream.flush()
                traces.write(json.dumps(result["trace"]) + "\n")
                traces.flush()
                sources = record["final_sources"]
                _log(f"search: {number}/{len(problems)} {record['name']}: {record['windows']} windows, "
                     f"{record['done_found']} done; final {sources['done']} done, {sources['alive']} alive, "
                     f"{sources['dead']} dead")
        for path, done in ((out, partial), (trace_path, trace_partial)):
            if path is not None and path.exists():
                raise FileExistsError(f"{path} appeared while running; the output is in {done}")
        partial.rename(out)
        if trace_path is not None:
            trace_partial.rename(trace_path)
    except (OSError, ValueError, syntax.PrismError) as error:
        raise _fail("search", f"{error} (partial output: {partial}"
                              f"{', ' + str(trace_partial) if trace_partial else ''})") from error
    finally:
        parser.close()
    windows = [r["windows"] for r in records]
    totals = {key: sum(r["final_sources"][key] for r in records) for key in ("done", "alive", "dead")}
    summary = {
        "method": "syntax-guided search", "problems": len(records), "dataset": str(args.dataset),
        "candidates": settings.candidates, "keep": settings.keep, "rounds": settings.rounds,
        "samples": settings.samples, "keep_rule": settings.keep_rule, "restart": settings.restart,
        "seed": args.seed,
        "budget_windows_per_problem": settings.budget,
        "windows_per_problem": {"mean": statistics.fmean(windows), "min": min(windows), "max": max(windows),
                                "total": sum(windows)},
        "final_sources": totals,
        "problems_with_a_done_candidate": sum(r["done_found"] > 0 for r in records),
        "whitespace_mismatch_samples": sum(r["whitespace_mismatch"] for r in records),
        **provenance, "out": str(out), "trace": str(trace_path) if trace_path else None,
        "seconds": round(time.monotonic() - started, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20 if sys.platform ==
                                                                                    "darwin" else 1 << 10), 1),
    }
    try:
        with meta.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(summary, indent=2) + "\n")
    except OSError as error:
        print(json.dumps(summary, indent=2), flush=True)
        raise _fail("search", f"the completions are in {out}, but the summary could not be written: {error}") \
            from error
    print(json.dumps(summary, indent=2), flush=True)


def _search_link(args) -> None:
    from ncm_train.ruby_eval import passk, search

    try:
        if Path(args.out).exists():
            raise FileExistsError(f"Output already exists: {args.out}")
        traces = search.read_jsonl(args.trace)
        linked = search.link_results(traces, search.read_jsonl(args.results), passk.load_completions(args.completions))
        with open(args.out, "x", encoding="utf-8") as stream:
            for trace in traces:
                stream.write(json.dumps(trace) + "\n")
    except (OSError, ValueError, KeyError) as error:
        raise _fail("search-link", error) from error
    _log(f"search-link: {linked} test results -> {args.out}")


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
    elif command == "repair-loop":
        _repair_loop(args)
    elif command == "search":
        _search(args)
    elif command == "search-show":
        from ncm_train.ruby_eval import search

        try:
            trace = search.read_trace(args.trace, args.name)
        except (OSError, ValueError) as error:
            raise _fail(command, error) from error
        print(search.render_tree(trace, args.width or None, full=not args.compact))
    elif command == "search-link":
        _search_link(args)
    else:
        _passk(args)
