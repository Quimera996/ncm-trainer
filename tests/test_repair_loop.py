"""The repair loop (`ncm-train ruby-eval repair-loop`): repair prompts, the loop with a fake model and real Prism, its
files, and the first step against `continue` on a tiny export. Synthetic problems only."""

import json
import shutil
import subprocess

import pytest
from test_pairs import make_pairs_dir, pairs_config

from ncm_train.cli import build_parser
from ncm_train.continuation import continue_jsonl, load_runtime
from ncm_train.export import export
from ncm_train.generator_trainer import GeneratorTrainer
from ncm_train.ruby_eval import passk
from ncm_train.ruby_eval.cli import _repair_loop
from ncm_train.ruby_eval.repair import (
    RepairLoop,
    RuntimeModel,
    broken_method,
    def_line_index,
    error_line,
    error_message,
    method_completion,
    prism_errors,
    repair_prompt,
    repair_prompt_text,
    summarize,
)
from ncm_train.ruby_eval.syntax import PrismParser


def _ruby_with_prism() -> bool:
    if shutil.which("ruby") is None:
        return False
    return subprocess.run(["ruby", "-e", "require 'prism'"], capture_output=True).returncode == 0


needs_ruby = pytest.mark.skipif(not _ruby_with_prism(), reason="needs ruby >= 3.4 with Prism")
STOPS = ("\nclass", "\ndef", "\n#", "\n\n")
ADD = passk.Problem(
    "toy_add", "# add two numbers\n# >>> add.call(1, 2)\n# 3\ndef add(a, b)\n", "raise 'never run'", STOPS
)


def chars(text: str) -> list[int]:
    return [ord(c) for c in text]


# --- the repair prompt ------------------------------------------------------------------------------------------------


def test_a_repair_prompt_is_the_error_line_the_broken_method_and_fixed_with_no_final_newline():
    code = "def add(a, b)\n  a +\nend"
    fitted = repair_prompt("expected an expression", 2, code, chars, 128)
    assert fitted.text == "# error: expected an expression (line 2)\ndef add(a, b)\n  a +\nend\n# fixed:"
    assert fitted.ids == chars(fitted.text) and fitted.line == 2 and fitted.dropped_lines == []
    assert not fitted.cut_to_window
    # no line: a semantic error
    assert repair_prompt("wrong result", None, code, chars, 128).text.startswith("# error: wrong result\ndef add")
    assert repair_prompt_text(error_line("x\n  y", 3), "def a\nend") == "# error: x y (line 3)\ndef a\nend\n# fixed:"


def test_messages_are_on_one_line_without_a_name_errors_for_main():
    assert error_message("undefined local variable or method 'x' for main") == "undefined local variable or method 'x'"
    assert error_message("undefined local variable or method 'x' for main:Object") == (
        "undefined local variable or method 'x'"
    )
    assert error_message("expected an `end`\n  to close") == "expected an `end` to close"


def test_the_broken_code_is_the_def_line_and_the_completion_at_column_0_without_blank_lines():
    assert broken_method(ADD.prompt, "  a +  \n\n   \nend") == "def add(a, b)\n  a +\nend"
    assert broken_method("# x\n  def f(a)\n", "    a +\n  end") == "def f(a)\n  a +\nend"


def test_a_long_repair_prompt_drops_lines_between_the_def_and_the_error_then_after_it():
    body = [f"  x{i} = {i}" for i in range(6)]
    lines = ["def f(a)", *body, "  y = (", *[f"  z{i}" for i in range(3)], "end"]
    code = "\n".join(lines)
    error = lines.index("  y = (") + 1  # 8, counted from the def line
    full = len(repair_prompt("unexpected end", error, code, chars, 10_000).ids)
    budget = full - 2 * len("  x0 = 0\n") - 1  # two lines short by one character: three go
    fitted = repair_prompt("unexpected end", error, code, chars, budget)
    assert fitted.dropped_lines == [2, 3, 4] and len(fitted.ids) <= budget
    shown = fitted.text.split("\n")[1:-1]
    assert shown[0] == "def f(a)" and shown[1] == "  x3 = 3" and fitted.line == error - 3
    assert (
        fitted.text.startswith(f"# error: unexpected end (line {error - 3})\n") and shown[fitted.line - 1] == "  y = ("
    )
    # still less room: every line between goes, then the lines after the error line, from the end
    fitted = repair_prompt("unexpected end", error, code, chars, 60)
    shown = fitted.text.split("\n")[1:-1]
    assert shown == ["def f(a)", "  y = ("] and fitted.line == 2 and not fitted.cut_to_window
    assert repair_prompt("unexpected end", error, code, chars, 20).cut_to_window


def test_the_def_line_is_the_last_one_above_the_error():
    lines = ["# x", "def a", "end", "def b", "  (", "end"]
    assert def_line_index(lines, 4) == 3 and def_line_index(lines, 0) == 1 and def_line_index(["x"], 0) is None


def test_a_repaired_method_gives_its_body_as_the_completion_of_the_prompt():
    assert method_completion("\ndef add(a, b)\n  a + b\nend", ADD.prompt) == ("  a + b\nend", "def line kept")
    assert method_completion("def add(a, b)\n  a + b\nend", ADD.prompt) == ("  a + b\nend", "def line kept")
    assert method_completion("def add(x, y)\n  x + y\nend", ADD.prompt) == ("  x + y\nend", "def line changed")
    assert method_completion("\n  a + b\nend", ADD.prompt) == ("  a + b\nend", "no def line")
    assert method_completion("def add(a, b)\n  1\nend", "def add(a, b)") == ("\n  1\nend", "def line kept")


# --- Prism and the loop -----------------------------------------------------------------------------------------------


@needs_ruby
def test_prism_errors_carry_line_column_type_and_class():
    text = "def f(x)\n  y = 'é' + * 2\nend\n"  # a two-byte character before the error: columns count bytes
    with PrismParser() as parser:
        errors = prism_errors(text, parser.parse([text])[0])
    first = errors[0]
    assert first["line"] == 2 and first["col"] > 10 and first["type"]
    assert first["class"] in ("tail", "head", "other")
    found = subprocess.run(
        [
            "ruby",
            "-e",
            "require 'prism'; e = Prism.parse(STDIN.read).errors.first; "
            "print e.location.start_line, ' ', e.location.start_column",
        ],
        input=text,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert found == f"{first['line']} {first['col']}"


class FakeModel:
    """Characters as tokens. The first completion of a prompt is `broken`; a repair prompt gets `fixed` (or `broken`
    again with `never_fixes`). Records every prompt it is given."""

    window = 4096

    def __init__(self, broken="\n  a +\n", fixed="\ndef add(a, b)\n  a + b\nend\n\ndef other", never_fixes=False):
        self.broken, self.fixed, self.never_fixes = broken, fixed, never_fixes
        self.seen: list[str] = []

    def encode(self, text):
        return chars(text)

    def decode(self, ids):
        return "".join(chr(i) for i in ids)

    def generate(self, prompts):
        out = []
        for ids in prompts:
            text = self.decode(ids)
            self.seen.append(text)
            repair = text.startswith("# error:") and not self.never_fixes
            out.append(chars(self.fixed if repair else self.broken))
        return out


@needs_ruby
def test_a_broken_completion_is_repaired_once_and_the_fix_is_cut_like_passk_cuts():
    model = FakeModel()
    with PrismParser() as parser:
        record, trace = RepairLoop(model, parser, max_repairs=3).problem(ADD, samples=2)
    assert record["completions"] == ["  a + b\nend"] * 2  # the body after the def line, cut at "\n\n"
    assert record["windows"] == 4 and record["clean"] == 2 and record["repaired"] == 2 and record["clean_first"] == 0
    steps = [line for line in trace if line["event"] == "step"]
    first, fix = steps[0], steps[2]
    assert first["input_text"] == ADD.prompt.rstrip() and first["input_tokens"] == len(ADD.prompt.rstrip())
    assert first["raw_output"] == "\n  a +\n" and first["cut_text"] == "  a +\n" and first["decision"] == "repair"
    assert first["broken_code"] == "def add(a, b)\n  a +"
    assert first["prism_errors"] and {"message", "line", "col", "type", "class"} <= set(first["prism_errors"][0])
    error = first["broken_code_errors"][0]  # Prism's first error of the broken code itself, line 1 = the def line
    assert fix["kind"] == "repair" and fix["error_fixed"] == error and fix["method"] == "def line kept"
    assert fix["input_text"] == f"# error: {error['message']} (line {error['line']})\ndef add(a, b)\n  a +\n# fixed:"
    assert error["line"] in (1, 2) and fix["input_tokens"] == len(fix["input_text"])
    assert fix["cut_text"] == "  a + b\nend" and fix["prism_errors"] == [] and fix["decision"] == "accept"
    finals = [line for line in trace if line["event"] == "sample"]
    assert [(f["windows"], f["final_step"], f["clean"]) for f in finals] == [(2, 1, True)] * 2
    # the hidden tests are never part of what is parsed or prompted
    assert all("never run" not in text for text in model.seen)


@needs_ruby
def test_a_sample_that_stays_broken_stops_after_max_repairs_and_keeps_its_best_step():
    model = FakeModel(never_fixes=True)
    with PrismParser() as parser:
        record, trace = RepairLoop(model, parser, max_repairs=2).problem(ADD, samples=1)
    steps = [line for line in trace if line["event"] == "step"]
    assert [s["decision"] for s in steps] == ["repair", "repair", "give up"] and record["windows"] == 3
    final = trace[-1]
    assert final["event"] == "sample" and not final["clean"] and final["final_step"] == 2  # later step on a tie
    assert summarize([record], 1, 2)["windows_per_problem"] == 3


@needs_ruby
def test_a_clean_first_completion_uses_one_window():
    with PrismParser() as parser:
        record, trace = RepairLoop(FakeModel(broken="\n  a + b\nend\n"), parser).problem(ADD, samples=3)
    assert record["windows"] == 3 and record["clean_first"] == 3 and record["repaired"] == 0
    assert [line["decision"] for line in trace if line["event"] == "step"] == ["accept"] * 3


@needs_ruby
def test_the_command_writes_completions_passk_reads_a_trace_and_the_windows_used(tmp_path, capsys):
    problems = tmp_path / "problems.jsonl"
    passk.write_prompts({ADD.name: ADD, "toy_two": passk.Problem("toy_two", "def two\n", "", STOPS)}, problems)
    out = tmp_path / "completions.jsonl"
    args = build_parser().parse_args(
        [
            "ruby-eval",
            "repair-loop",
            "--checkpoint-dir",
            "unused",
            "--dataset",
            str(problems),
            "--out",
            str(out),
            "--samples",
            "2",
            "--max-repairs",
            "1",
        ]
    )
    summary = _repair_loop(args, model=FakeModel())
    completions = passk.load_completions(out)
    assert set(completions) == {"toy_add", "toy_two"} and all(len(c) == 2 for c in completions.values())
    trace = [json.loads(line) for line in (tmp_path / "completions.jsonl.trace.jsonl").read_text().splitlines()]
    assert {line["event"] for line in trace} == {"step", "sample"}
    meta = json.loads((tmp_path / "completions.jsonl.meta.json").read_text())
    assert meta["windows_by_problem"]["toy_add"] == 4 and meta["plain_continue_windows_per_problem"] == 2
    assert meta["ruby_version"] and meta["prism_version"] and meta["fit_prompt"] == "comments"
    assert summary["windows"] == sum(meta["windows_by_problem"].values())
    assert not list(tmp_path.glob("*.partial"))
    with pytest.raises(SystemExit, match="exists"):
        _repair_loop(args, model=FakeModel())


# --- on an export -----------------------------------------------------------------------------------------------------


@needs_ruby
def test_the_first_step_on_an_export_is_what_continue_writes(dataset, trained_tokenizer, tmp_path):
    """The export's own tokenizer and sampling: the loop's first completions are `continue --prompts-jsonl`'s with the
    same seed and batch size (the tiny vocabulary has no lowercase letters, so no repair prompt can be encoded: no
    repairs here)."""
    pairs_dir = make_pairs_dir(tmp_path / "pairs", train=16, valid=8)
    config = pairs_config(dataset, tmp_path / "run", trained_tokenizer["path"], pairs_dir, max_steps=1)
    GeneratorTrainer(config).fit()
    export(tmp_path / "export", generator_run=tmp_path / "run", data_samples=False)
    runtime = load_runtime(tmp_path / "export", device="cpu")
    problem = passk.Problem("toy", "X = (1 + 2\n", "", STOPS)
    expected = next(
        continue_jsonl(runtime, [{"name": "toy", "prompt": problem.prompt}], samples=3, seed=5, batch_size=2)
    )
    import torch

    from ncm_train.continuation import prompt_seed

    with PrismParser() as parser:
        record, trace = RepairLoop(RuntimeModel(runtime), parser, max_repairs=0, batch_size=2).problem(
            problem, samples=3, seed_rng=lambda: torch.manual_seed(prompt_seed(5, "toy"))
        )
    assert record["completions"] == [passk.truncate(c, STOPS) for c in expected["completions"]]
    assert "prompt_fit" not in expected  # `continue`'s default writes its records of before
    fitted = next(
        continue_jsonl(
            runtime, [{"name": "toy", "prompt": problem.prompt}], samples=3, seed=5, batch_size=2, fit="comments"
        )
    )
    assert fitted["completions"] == expected["completions"] and fitted["prompt_fit"]["rule"] == "whole"
    assert record["windows"] == 3 and all(
        line["input_tokens"] == expected["prompt_tokens"] for line in trace if line["event"] == "step"
    )


# --- long prompts, the fallback error line, versions ------------------------------------------------------------------


def test_a_long_prompt_loses_whole_comment_lines_from_the_top_keeping_one_and_the_def_line():
    from ncm_train.continuation import fit_prompt

    text = "# line one\n# line two\n# line three\ndef f(a)"
    ids, record = fit_prompt(text, chars, 100, "comments")
    assert record == {"rule": "whole", "prompt_tokens": len(text), "dropped_lines": 0} and ids == chars(text)
    ids, record = fit_prompt(text, chars, len("# line three\ndef f(a)"), "comments")
    assert ids == chars("# line three\ndef f(a)") and record["rule"] == "comments" and record["dropped_lines"] == 2
    # one comment line and the def line always stay: still too long, the token cut (by `prompt_window`)
    ids, record = fit_prompt(text, chars, 10, "comments")
    assert ids == chars(text) and record["rule"] == "last tokens"
    # the old rule: the token cut at once
    assert fit_prompt(text, chars, 20, "tokens")[1]["rule"] == "last tokens"
    with pytest.raises(ValueError, match="fit rule"):
        fit_prompt(text, chars, 20, "lines")


@needs_ruby
def test_repair_loop_step_0_uses_the_comment_rule_and_records_it():
    long = passk.Problem("long", "# " + "x" * 50 + "\n# add\ndef add(a, b)\n", "", STOPS)
    model = FakeModel(broken="\n  a + b\nend\n")
    model.window = 30
    with PrismParser() as parser:
        _, trace = RepairLoop(model, parser).problem(long, samples=1)
    step = trace[0]
    assert step["input_text"] == "# add\ndef add(a, b)" and step["prompt_fit"]["rule"] == "comments"
    assert step["prompt_fit"]["dropped_lines"] == 1 and step["input_tokens"] == len("# add\ndef add(a, b)")


def test_the_fallback_error_line_counts_the_broken_codes_lines_without_blank_ones():
    errors = [{"message": "m", "line": 6, "col": 0, "type": "t", "class": "other"}]
    prompt = "# c\ndef f(a)\n"
    cut = "  x = 1\n\n  \n  y = (\nend"  # program lines: 2 def, 3 x, 4 and 5 blank, 6 y
    assert broken_method(prompt, cut) == "def f(a)\n  x = 1\n  y = (\nend"
    assert RepairLoop._repair_error(errors, [], prompt, cut)["line"] == 3
    assert RepairLoop._repair_error([{**errors[0], "line": 4}], [], prompt, cut)["line"] == 3  # a blank line: the next


def test_versions_are_compared_with_the_pairs_manifest_when_it_records_them(tmp_path):
    from ncm_train.ruby_eval.repair import version_warnings

    versions = {"ruby_version": "3.4.1", "prism_version": "1.2.0"}
    assert version_warnings(versions, None) == []
    (tmp_path / "plain.json").write_text(json.dumps({"files": {}}))
    assert version_warnings(versions, tmp_path / "plain.json") == []  # nothing recorded: nothing to compare
    (tmp_path / "m.json").write_text(json.dumps({"tools": {"ruby_version": "3.4.1", "prism_version": "1.4.0"}}))
    (warning,) = version_warnings(versions, tmp_path / "m.json")
    assert "prism_version 1.4.0" in warning and "1.2.0" in warning
