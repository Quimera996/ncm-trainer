"""Syntax score: parse every text with Ruby's own parser (Prism, built into Ruby >= 3.4) in one
long-lived `ruby` process (`prism_batch.rb`, batches of texts per line of JSON), count the errors.

A 128-token window is a fragment: it usually starts inside a method and stops mid-statement, so real
windows rarely parse cleanly either. The score is therefore always reported next to the same metrics on
real held-out windows (`samples.reference_windows`).

Error classes (a heuristic on Prism's error types, see `classify_error`):
* tail: the text stops too early: an unclosed construct (`*_term*` types: a missing `end`, `)`, `]`, `}`,
  string or heredoc delimiter, reported at its opener; `*_eof`), an error whose message says
  end-of-input / end of file, or one located at the very end of the text;
* head: the text starts too late: a closer with no opener (Prism's "unexpected 'end' / '}' / ')' / ']' /
  'else' / ..., ignoring it"), or any error on the first non-blank line (the line the cut falls in);
* other: everything else: real syntax errors, but also cut artifacts the rules miss (a window starting
  inside a multi-line hash, argument list, string or comment: "unexpected ',' / label / '{'").
A text is "truncation-only" when it has errors and all of them are tail or head errors. On 1,000 of our
held-out Ruby windows: 11 % parse clean, 81 % clean or truncation-only. A comparison number, not an
absolute one."""

from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from ncm_train.ruby_eval.samples import length_info

SCRIPT = Path(__file__).with_name("prism_batch.rb")

# message of Prism's error for a token it skips: "unexpected 'end', ignoring it", "unexpected '}', ..."
HEAD_TOKEN = re.compile(r"^unexpected '(end|\}|\)|\]|else|elsif|when|in|rescue|ensure|then|do)'")
_HEAD_TOKEN = HEAD_TOKEN  # the old name
_TAIL_KIND = re.compile(r"_term(_|$)|_eof$")
_TAIL_MESSAGE = re.compile(r"end-of-input|end of file|\bEOF\b")


class PrismError(RuntimeError):
    pass


class PrismParser:
    """`ruby prism_batch.rb` kept open; `parse(texts)` sends them in batches of `batch_size`."""

    def __init__(self, ruby: str = "ruby", batch_size: int = 256) -> None:
        binary = shutil.which(ruby)
        if binary is None:
            raise PrismError(f"{ruby!r} not found (Ruby >= 3.4 with Prism is needed)")
        self.batch_size = batch_size
        self.stderr = tempfile.TemporaryFile()  # a file, not a pipe: Ruby warnings cannot fill it and block
        env = {k: v for k, v in os.environ.items() if k not in ("RUBYOPT", "RUBYLIB")}
        self.process = subprocess.Popen(
            [binary, str(SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            env=env,
            text=True,
            encoding="utf-8",
        )

    def _batch(self, texts: list[str]) -> list[dict]:
        process = self.process
        assert process.stdin is not None and process.stdout is not None
        try:
            # the script reads a whole line before it writes: no pipe deadlock
            process.stdin.write(json.dumps([clean(t) for t in texts], ensure_ascii=True) + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
        except BrokenPipeError:
            line = ""
        if not line:
            try:
                code = process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                code = process.wait()
            self.stderr.seek(0)
            stderr = self.stderr.read().decode("utf-8", errors="replace")
            raise PrismError(f"the Prism process stopped (exit {code}): {stderr.strip()[-2000:]}")
        results = json.loads(line)
        if len(results) != len(texts):
            raise PrismError(f"sent {len(texts)} texts, got {len(results)} results")
        return results

    def parse(self, texts: list[str]) -> list[dict]:
        """Per text: {"bytes": n, "errors": [[type, level, start, end, message], ...]}."""
        out: list[dict] = []
        for start in range(0, len(texts), self.batch_size):
            out.extend(self._batch(texts[start : start + self.batch_size]))
        return out

    def close(self) -> None:
        if self.process.poll() is None:
            if self.process.stdin:
                self.process.stdin.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.process.stdout:
            self.process.stdout.close()
        self.stderr.close()

    def __enter__(self) -> PrismParser:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def clean(text: str) -> str:
    """The text as valid UTF-8 (a lone surrogate, possible in JSON input, becomes '?'), so byte offsets
    here and in Ruby agree."""
    return text.encode("utf-8", errors="replace").decode("utf-8")


def classify_error(error: list, text: str) -> str:
    """'tail', 'head' or 'other' for one Prism error of `text` (offsets in bytes; see the module doc)."""
    kind, _level, start, end, message = error
    text = clean(text)
    if _TAIL_KIND.search(kind) or _TAIL_MESSAGE.search(message):
        return "tail"
    if end >= len(text.rstrip().encode("utf-8")):
        return "tail"
    if kind == "unexpected_token_ignore" and HEAD_TOKEN.match(message):
        return "head"
    if start < first_line_end(text):
        return "head"
    return "other"


def first_line_end(text: str) -> int:
    """Byte offset of the end of the first non-blank line (the line a window's cut falls in)."""
    text = clean(text)
    stripped = text.lstrip()
    offset = len(text.encode("utf-8")) - len(stripped.encode("utf-8"))
    newline = stripped.find("\n")
    return offset + len((stripped if newline < 0 else stripped[:newline]).encode("utf-8"))


def text_result(text: str, parsed: dict) -> dict:
    errors = parsed["errors"]
    classes = [classify_error(e, text) for e in errors]
    return {
        "errors": len(errors),
        "tail": classes.count("tail"),
        "head": classes.count("head"),
        "other": classes.count("other"),
        "types": sorted({e[0] for e in errors}),
    }


def summarize(results: list[dict], top: int = 10) -> dict:
    """Shares are of all texts. Empty texts parse cleanly, so `parse_clean_nonempty` leaves them out;
    lengths and the EOS cut share show texts that are short for another reason."""
    n = len(results)
    if n == 0:
        return {"n": 0}
    errors = [r["errors"] for r in results]
    with_errors = [r for r in results if r["errors"]]
    types = Counter(t for r in results for t in r["types"])
    nonempty = [r for r in results if not r["empty"]]
    sizes = [r["bytes"] for r in results]
    tokens = [r["tokens"] for r in results if "tokens" in r]
    cuts = [r["cut_by_eos"] for r in results if "cut_by_eos" in r]
    return {
        "n": n,
        "parse_clean": sum(e == 0 for e in errors) / n,
        "parse_clean_nonempty": sum(r["errors"] == 0 for r in nonempty) / len(nonempty) if nonempty else None,
        "mean_errors": sum(errors) / n,
        "median_errors": float(statistics.median(errors)),
        "mean_bytes": statistics.fmean(sizes),
        "median_bytes": float(statistics.median(sizes)),
        "mean_tokens": statistics.fmean(tokens) if len(tokens) == n else None,
        "median_tokens": float(statistics.median(tokens)) if len(tokens) == n else None,
        "cut_by_eos": sum(cuts) / n if len(cuts) == n else None,
        "tail_only": sum(r["tail"] == r["errors"] for r in with_errors) / n,
        "truncation_only": sum(r["other"] == 0 for r in with_errors) / n,
        "clean_or_truncation_only": sum(r["other"] == 0 for r in results) / n,
        "mean_other_errors": sum(r["other"] for r in results) / n,
        "empty_texts": n - len(nonempty),
        "top_error_types": {t: round(c / n, 4) for t, c in types.most_common(top)},
    }


def score(records: list[dict], parser: PrismParser, eos: int = 0, pad: int = 1) -> list[dict]:
    """Per record (`text`, optional `raw_ids`): error counts and classes, `empty`, bytes, tokens, EOS cut."""
    texts = [clean(r["text"]) for r in records]
    results = []
    for record, text, parsed in zip(records, texts, parser.parse(texts), strict=True):
        result = text_result(text, parsed)
        result["empty"] = not text.strip()
        result.update(length_info(record, eos, pad))
        results.append(result)
    return results


METRICS = (
    ("parse_clean", "parses with 0 errors", "{:.1%}"),
    ("parse_clean_nonempty", "parses with 0 errors, non-empty texts", "{:.1%}"),
    ("mean_errors", "mean errors / text", "{:.2f}"),
    ("median_errors", "median errors / text", "{:.1f}"),
    ("tail_only", "errors, all at the end (tail-only)", "{:.1%}"),
    ("truncation_only", "errors, all at start or end (truncation-only)", "{:.1%}"),
    ("clean_or_truncation_only", "clean or truncation-only", "{:.1%}"),
    ("mean_other_errors", "mean other errors / text", "{:.2f}"),
    ("empty_texts", "empty texts", "{}"),
    ("mean_bytes", "mean / median bytes", None),
    ("mean_tokens", "mean / median tokens (before EOS)", None),
    ("cut_by_eos", "cut by EOS before the last position", "{:.1%}"),
)


def _cell(stats: dict, key: str, fmt: str | None) -> str:
    if fmt is None:  # a mean / median pair
        mean, median = stats.get(key), stats.get(key.replace("mean_", "median_"))
        return "-" if mean is None else f"{mean:.1f} / {median:.0f}"
    value = stats.get(key)
    return "-" if value is None else fmt.format(value)


def render(report: dict) -> str:
    """Markdown: samples vs reference side by side."""
    columns = [name for name in ("samples", "reference") if report.get(name)]
    lines = [
        "| metric | " + " | ".join(f"{c} (n={report[c]['n']:,})" for c in columns) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for key, label, fmt in METRICS:
        lines.append(f"| {label} | " + " | ".join(_cell(report[c], key, fmt) for c in columns) + " |")
    for column in columns:
        lines.append("")
        lines.append(
            f"top error types ({column}, share of texts): "
            + ", ".join(f"{t} {share:.1%}" for t, share in report[column]["top_error_types"].items())
        )
    return "\n".join(lines)
