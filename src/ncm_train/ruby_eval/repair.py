"""Repair loop (`ncm-train ruby-eval repair-loop`): complete a MultiPL-E Ruby function, parse it, ask the model to fix
what Prism rejects, a few times, and write completions `ruby-eval passk` scores.

Per problem and sample:

1. complete    the problem's prompt (its comment and `def` line, as MultiPL-E gives it) is continued for one window
               exactly as `ncm-train continue --prompts-jsonl` continues it: its trailing whitespace held back, its
               last 128 tokens as the prompt, the samples of a problem drawn `batch_size` at a time from the seed of
               (seed, name), so the first completions are `continue`'s with the same settings.
2. cut         the completion is cut at the problem's stop tokens, as `passk` cuts it.
3. check       `prompt + cut` is parsed by Prism (Ruby >= 3.4, `syntax.PrismParser`). Nothing is run: neither the
               hidden tests nor the examples in the prompt's comment.
4. repair      on a Prism error, the repair prompt is built exactly as the M2.1 training pairs were
               (`repair_prompt_text`, `error_line`, the data builder's `m21.pairs` / `m21.corrupt`):
                   # error: <message> (line N)
                   <broken code>
                   # fixed:
               with no final newline. The broken code (`broken_method`) is the prompt's `def` line and the cut
               completion, at column 0, trailing spaces and blank lines removed; it is parsed by Prism itself and its
               first error (by position) gives the message (whitespace collapsed; " for main" dropped from a
               NameError) and N, counted from the `def` line (= 1). Training never cut a repair prompt (too long
               ones were left out); here, over one window (128 tokens), lines between the `def` line and the error
               line are dropped (then lines after it) and N counts the lines shown. The model writes "\\n" and the
               whole method; its body, after the `def` line, becomes the completion appended to the problem's own
               prompt (`method_completion`), then cut and checked as in 2 and 3.
5. repeat      until Prism finds no error or `max_repairs` repairs were made (at most 1 + max_repairs windows).

The completion kept for a sample is the step with the fewest Prism errors, the later one on a tie (so a clean step,
the first clean one, ends the loop). Outputs: the completions, one JSONL line per problem as `continue` writes them
(`{"name", "completions": [...], "windows", ...}`: `passk --completions` reads it), a trace JSONL of every step (the
exact input text and its token count, the raw output, the cut text, Prism's errors with message, line, column, type
and class, the decision) and a summary with the model windows used per problem, to compare with plain `continue` at
the same budget (`--samples S` there uses S windows per problem).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Protocol

from ncm_train.ruby_eval.passk import Problem, truncate
from ncm_train.ruby_eval.syntax import classify_error, clean

FIXED_LINE = "# fixed:"
_DEF_LINE = re.compile(r"^\s*def\s")
_FOR_MAIN = re.compile(r" for main(?::Object)?$")


class Model(Protocol):
    """What the loop needs of a model: its prompt window, its tokenizer and one window of output per prompt."""

    window: int

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...

    def generate(self, prompts: list[list[int]]) -> list[list[int]]:
        """One window per prompt (token ids, at most `window` of them; the last `window` are used), cut after the end
        token; drawn in order from the generator the caller seeded."""
        ...


# --- Prism ------------------------------------------------------------------------------------------------------------


def prism_errors(text: str, parsed: dict) -> list[dict]:
    """Prism's errors of `text` (one `PrismParser.parse` result), by position: message (`error_message`), 1-based line,
    0-based byte column (as Prism counts), Prism's type, our class (`syntax.classify_error`: tail, head, other) and
    level."""
    data = clean(text).encode("utf-8")
    errors = []
    # by position, as the data builder orders them (its first error is the first in the text)
    order = sorted(range(len(parsed["errors"])), key=lambda index: (int(parsed["errors"][index][2]), index))
    for error in (parsed["errors"][index] for index in order):
        kind, level, start, _end, message = error
        line_start = data.rfind(b"\n", 0, start) + 1
        errors.append(
            {
                "message": error_message(message),
                "line": data.count(b"\n", 0, start) + 1,
                "col": int(start) - line_start,
                "type": kind,
                "class": classify_error(error, text),
                "level": level,
            }
        )
    return errors


# --- the repair prompt ------------------------------------------------------------------------------------------------


def error_message(message: str) -> str:
    """An error message as the repair prompts hold it: on one line, whitespace collapsed, without the " for main" a
    Ruby NameError ends with."""
    return _FOR_MAIN.sub("", " ".join(str(message).split()))


def error_line(message: str, line: int | None) -> str:
    """The first line of a repair prompt: "# error: <message> (line N)", without the line part when there is none
    (the data builder's `corrupt.error_line`)."""
    return f"# error: {error_message(message)}" + ("" if line is None else f" (line {int(line)})")


def repair_prompt_text(error: str, broken: str) -> str:
    """The repair prompt: the error line (`error_line`), the broken code, "# fixed:", with no final newline (the data
    builder's `pairs.repair_prompt_text`); the model writes "\\n" and the fixed code."""
    return f"{error}\n{broken}\n{FIXED_LINE}"


def def_line_index(lines: list[str], error_index: int) -> int | None:
    """The method's `def` line: the last one at or above the error line, else the first one; None without any."""
    above = [i for i in range(min(error_index, len(lines) - 1) + 1) if _DEF_LINE.match(lines[i])]
    if above:
        return above[-1]
    return next((i for i, line in enumerate(lines) if _DEF_LINE.match(line)), None)


def broken_method(prompt: str, cut: str) -> str:
    """The broken code of a repair prompt: the prompt's `def` line (its last one) and what follows it in `prompt +
    cut`, moved left by the `def` line's indentation where the text allows, trailing spaces and blank lines removed,
    as the data builder writes a method (`m21.methods`)."""
    return "\n".join(method_lines(prompt, cut)[0])


def method_lines(prompt: str, cut: str) -> tuple[list[str], list[int]]:
    """The lines of `broken_method` and, for each, its 1-based line in `prompt + cut`."""
    prompt_lines = prompt.rstrip().split("\n")
    start = def_line_index(prompt_lines, len(prompt_lines) - 1)
    start = len(prompt_lines) - 1 if start is None else start
    lines = (prompt + cut).split("\n")[start:]
    column = len(lines[0]) - len(lines[0].lstrip())
    kept, numbers = [], []
    for offset, line in enumerate(lines):
        line = line[column:] if line[:column].strip() == "" else line
        if line.strip():
            kept.append(line.rstrip())
            numbers.append(start + offset + 1)
    return kept, numbers


@dataclass
class RepairPrompt:
    text: str
    ids: list[int]
    line: int | None  # N: the error's line counted from the shown `def` line (= 1)
    dropped_lines: list[int]  # lines of the broken code left out (1 = the `def` line)
    cut_to_window: bool  # still over the window with only the def and error lines: the model sees its last tokens


def repair_prompt(
    message: str, line: int | None, code: str, encode: Callable[[str], list[int]], window: int
) -> RepairPrompt:
    """`repair_prompt_text(error_line(message, N), code)` for the broken `code` (`broken_method`: its first line the
    `def` line) whose error is at `line` (1 = the `def` line; None: no line). Over `window` tokens, lines between the
    `def` line and the error line are dropped from the top, then lines after the error line from the end; N counts
    the lines shown."""
    lines = code.split("\n")
    error = None if line is None else min(max(int(line), 1), len(lines)) - 1
    kept = list(range(len(lines)))

    def build(rows: list[int]) -> tuple[str, list[int], int | None]:
        shown = None if error is None else rows.index(error) + 1
        text = repair_prompt_text(error_line(message, shown), "\n".join(lines[i] for i in rows))
        return text, encode(text), shown

    text, ids, shown = build(kept)
    last = len(lines) - 1 if error is None else error
    stages = (
        lambda rows: next((i for i in rows if 0 < i < last), None),  # between the def and the error line
        lambda rows: next((i for i in reversed(rows) if i > last), None),  # after the error line
    )
    for pick in stages:
        while len(ids) > window and (drop := pick(kept)) is not None:
            kept.remove(drop)
            text, ids, shown = build(kept)
    dropped = [i + 1 for i in range(len(lines)) if i not in kept]
    return RepairPrompt(text, ids, shown, dropped, len(ids) > window)


def method_completion(output: str, prompt: str) -> tuple[str, str]:
    """The completion of `prompt` that a repaired method (`output`, from its `def` line on) gives: the method's body
    after its first line, appended to the problem's own prompt (whose `def` line stays). Returns it and what was done:
    `def line kept` (the model wrote the prompt's `def` line), `def line changed` (another `def` line: the prompt's
    is used), `no def line` (the output, without the "\\n" it starts with, is taken as a continuation of the prompt).
    The training target of a repair is "\\n" + the method: that first line break is skipped."""
    output = output[1:] if output.startswith("\n") else output
    first, newline, body = output.partition("\n")
    if not _DEF_LINE.match(first):
        return output, "no def line"
    prompt_lines = prompt.rstrip().split("\n")
    own = prompt_lines[-1] if prompt_lines else ""
    decision = "def line kept" if first.strip() == own.strip() else "def line changed"
    return (body if prompt.endswith("\n") else newline + body), decision


# --- the loop ---------------------------------------------------------------------------------------------------------


def split_trailing_whitespace(text: str) -> tuple[str, str]:
    from ncm_train.continuation import split_trailing_whitespace as split

    return split(text)


def heal_completion(text: str, suffix: str) -> tuple[str, bool]:
    from ncm_train.continuation import heal_completion as heal

    return heal(text, suffix)


@dataclass
class _Sample:
    number: int
    code: str = ""  # prompt + cut of the last step
    method: str = ""  # its broken code for a repair prompt (`broken_method`)
    errors: list | None = None
    repair_error: dict | None = None
    best: tuple[int, int, str] | None = None  # (errors, -step, cut) of the best step so far
    steps: int = 0
    done: bool = False


class RepairLoop:
    """The loop of the module doc over `model` and a Prism `parser` (`syntax.PrismParser`)."""

    def __init__(
        self, model: Model, parser, max_repairs: int = 3, batch_size: int | None = None, fit: str = "comments"
    ):
        if max_repairs < 0:
            raise ValueError(f"max_repairs must be >= 0, got {max_repairs}")
        if batch_size is not None and batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        self.model, self.parser = model, parser
        self.max_repairs, self.batch_size = int(max_repairs), batch_size
        self.fit = fit  # how a prompt over the window is fitted (`continuation.fit_prompt`)

    def _generate(self, prompts: list[list[int]]) -> list[list[int]]:
        step = len(prompts) if self.batch_size is None else self.batch_size
        out = []
        for first in range(0, len(prompts), step):
            out += self.model.generate(prompts[first : first + step])
        return out

    @staticmethod
    def _repair_error(errors: list[dict], method_errors: list[dict], prompt: str, cut: str) -> dict | None:
        """The error a repair prompt names: the broken code's first error (its line counted from the `def` line);
        when only the whole program has one (the blank lines dropped from the broken code mattered, say), that one,
        its line moved to the broken code's line that holds it, or the next one (blank lines removed counted out)."""
        if method_errors:
            return method_errors[0]
        if not errors:
            return None
        _, numbers = method_lines(prompt, cut)
        line = next((index + 1 for index, number in enumerate(numbers) if number >= errors[0]["line"]), len(numbers))
        return {**errors[0], "line": max(1, line)}

    def _check(self, programs: list[str]) -> list[list[dict]]:
        return [prism_errors(text, parsed) for text, parsed in zip(programs, self.parser.parse(programs), strict=True)]

    def problem(self, problem: Problem, samples: int, seed_rng: Callable[[], None] | None = None) -> tuple[dict, list]:
        """Run the loop for `samples` samples of one problem. `seed_rng` seeds the model's generator first. Returns the
        completions record and the trace records (steps, then one final record per sample)."""
        if seed_rng is not None:
            seed_rng()
        window = int(self.model.window)
        from ncm_train.continuation import fit_prompt

        text, suffix = split_trailing_whitespace(problem.prompt)
        prompt_ids, fitted = fit_prompt(text, self.model.encode, window, self.fit)
        text = "\n".join(text.split("\n")[fitted["dropped_lines"] :])  # what the model is given
        if not prompt_ids:
            raise ValueError(f"prompt {problem.name!r} is empty")
        states = [_Sample(number) for number in range(samples)]
        trace: list[dict] = []
        windows = 0
        for step in range(self.max_repairs + 1):
            active = [state for state in states if not state.done]
            if not active:
                break
            if step == 0:
                inputs = [
                    {
                        "text": text,
                        "ids": prompt_ids,
                        "kind": "complete",
                        "cut_to_window": len(prompt_ids) > window,
                        "prompt_fit": fitted,
                    }
                ] * len(active)
            else:
                inputs = []
                for state in active:
                    error = state.repair_error
                    fitted = repair_prompt(error["message"], error["line"], state.method, self.model.encode, window)
                    inputs.append(
                        {
                            "text": fitted.text,
                            "ids": fitted.ids,
                            "kind": "repair",
                            "error": error,
                            "error_line_shown": fitted.line,
                            "dropped_lines": fitted.dropped_lines,
                            "cut_to_window": fitted.cut_to_window,
                        }
                    )
            outputs = self._generate([item["ids"][-window:] for item in inputs])
            windows += len(outputs)
            records, programs = [], []
            for state, item, ids in zip(active, inputs, outputs, strict=True):
                raw = self.model.decode(ids)
                record = {
                    "event": "step",
                    "name": problem.name,
                    "sample": state.number,
                    "step": step,
                    "kind": item["kind"],
                    "input_text": item["text"],
                    "input_tokens": len(item["ids"]),
                    "cut_to_window": item["cut_to_window"],
                    "raw_output": raw,
                    "output_tokens": len(ids),
                }
                if step == 0:
                    completion, aligned = heal_completion(raw, suffix)
                    record.update(whitespace_aligned=aligned, prompt_fit=item["prompt_fit"])
                else:
                    completion, record["method"] = method_completion(raw, problem.prompt)
                    record.update(
                        error_fixed=item["error"],
                        error_line_shown=item["error_line_shown"],
                        dropped_lines=item["dropped_lines"],
                    )
                cut = truncate(completion, problem.stop_tokens)
                record["cut_text"] = cut
                state.code = problem.prompt + cut
                state.method = broken_method(problem.prompt, cut)
                records.append(record)
                programs += [state.code, state.method]
            checked = self._check(programs)
            for state, record, errors, method_errors in zip(active, records, checked[::2], checked[1::2], strict=True):
                state.errors, state.steps = errors, step + 1
                state.repair_error = self._repair_error(errors, method_errors, problem.prompt, record["cut_text"])
                record["broken_code"], record["broken_code_errors"] = state.method, method_errors
                score = (len(errors), -step, record["cut_text"])
                if state.best is None or score[:2] <= state.best[:2]:
                    state.best = score
                record["prism_errors"] = errors
                if not errors:
                    record["decision"], state.done = "accept", True
                elif step < self.max_repairs:
                    record["decision"] = "repair"
                else:
                    record["decision"], state.done = "give up", True
                trace.append(record)
        completions = []
        for state in states:
            errors, negative_step, cut = state.best
            completions.append(cut)
            trace.append(
                {
                    "event": "sample",
                    "name": problem.name,
                    "sample": state.number,
                    "windows": state.steps,
                    "final_step": -negative_step,
                    "final_errors": errors,
                    "clean": errors == 0,
                    "clean_first": state.steps == 1 and errors == 0,
                }
            )
        finals = [r for r in trace if r["event"] == "sample"]
        record = {
            "name": problem.name,
            "completions": completions,
            "windows": windows,
            "clean": sum(r["clean"] for r in finals),
            "clean_first": sum(r["clean_first"] for r in finals),
            "repaired": sum(r["clean"] and not r["clean_first"] for r in finals),
        }
        return record, trace

    def run(
        self, problems: list[Problem], samples: int, seed_for: Callable[[str], Callable[[], None]] | None = None
    ) -> Iterator[tuple[dict, list]]:
        for problem in problems:
            yield self.problem(problem, samples, None if seed_for is None else seed_for(problem.name))


def summarize(records: list[dict], samples: int, max_repairs: int) -> dict:
    """Totals over the problems' completion records: windows used (per problem and per sample, against `samples`
    for plain `continue`), clean samples first time and in the end."""
    problems = len(records)
    windows = sum(r["windows"] for r in records)
    total = problems * samples
    return {
        "problems": problems,
        "samples_per_problem": samples,
        "max_repairs": max_repairs,
        "windows": windows,
        "windows_per_problem": windows / problems if problems else 0.0,
        "windows_per_sample": windows / total if total else 0.0,
        "plain_continue_windows_per_problem": samples,
        "parse_clean_first": sum(r["clean_first"] for r in records) / total if total else 0.0,
        "parse_clean_final": sum(r["clean"] for r in records) / total if total else 0.0,
        "repaired_samples": sum(r["repaired"] for r in records),
        "windows_by_problem": {r["name"]: r["windows"] for r in records},
    }


class RuntimeModel:
    """`Model` over an exported continuation model (`continuation.load_runtime`): prompts padded at the end and
    masked, one window each, as `ncm-train continue` samples (torch's global generator: the caller seeds it).

    An ncm-repo export: `window` is its context (every prompt is read whole up to it, never padded) and each prompt
    starts with the runtime's prompt head (`file_start`: one EOS for file, as `continue --prompts-jsonl`)."""

    def __init__(self, runtime):
        from ncm_train.continuation import prompt_capacity
        from ncm_train.repo_runtime import is_repo_runtime

        self.runtime = runtime
        self.repo = is_repo_runtime(runtime)
        self.window = prompt_capacity(runtime)

    def encode(self, text: str) -> list[int]:
        ids = list(self.runtime.tokenizer.pre_tokenizer.encode(text))
        return self.runtime.prompt_head() + ids if self.repo and ids else ids

    def decode(self, ids: list[int]) -> str:
        return self.runtime.decode(ids)

    def generate(self, prompts: list[list[int]]) -> list[list[int]]:
        import torch

        from ncm_train.continuation import prompt_window, require_prompt_pad

        runtime = self.runtime
        if self.repo:
            return runtime.generate_rows([list(ids) for ids in prompts], windows=1)
        rows = []
        for ids in prompts:
            require_prompt_pad(runtime, ids, self.window)
            rows.append(prompt_window(ids, self.window, runtime.pad)[0])
        with torch.no_grad():
            prefix = torch.tensor(rows, dtype=torch.long, device=runtime.device)
            tokens = runtime.generate_tokens(prefix, None).tolist()
        return [window[: window.index(runtime.eos) + 1] if runtime.eos in window else window for window in tokens]


def ruby_versions(ruby: str = "ruby") -> dict:
    """The Ruby and Prism versions the loop parses with ({"ruby_version", "prism_version"}; None when not found)."""
    import subprocess

    try:
        found = subprocess.run(
            [ruby, "-e", 'require "prism"; print RUBY_VERSION, " ", Prism::VERSION'],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout.split()
    except (OSError, subprocess.SubprocessError):
        found = []
    return {"ruby_version": found[0] if len(found) > 0 else None, "prism_version": found[1] if len(found) > 1 else None}


def _recorded(manifest, key: str):
    """The first value of `key` anywhere in a manifest, None without one."""
    if isinstance(manifest, dict):
        if key in manifest and isinstance(manifest[key], str):
            return manifest[key]
        children = manifest.values()
    elif isinstance(manifest, list):
        children = manifest
    else:
        return None
    return next((value for child in children if (value := _recorded(child, key)) is not None), None)


def version_warnings(versions: dict, manifest_path: str | None) -> list[str]:
    """Warnings where the pairs' manifest records another Ruby or Prism version (`ruby_version`, `prism_version`) than
    `versions`: their error messages may differ from the ones the model was trained on. None recorded: no warning."""
    import json
    from pathlib import Path

    if not manifest_path:
        return []
    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return [f"--pairs-manifest {manifest_path} could not be read ({error})"]
    warnings = []
    for key in ("ruby_version", "prism_version"):
        recorded = _recorded(manifest, key)
        if recorded is not None and recorded != versions.get(key):
            warnings.append(
                f"the pairs were made with {key} {recorded}, this run has {versions.get(key)}: Prism's "
                f"messages may differ from the ones in training"
            )
    return warnings
