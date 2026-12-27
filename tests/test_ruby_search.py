"""Syntax-guided search (`ncm_train.ruby_eval.search`, `ncm-train ruby-eval search | search-show | search-link`)
with a fake model (characters as tokens, scripted windows): no weights, no GPU. The flow and budget tests use a
fake parser (`{` opens, `}` closes, `!` is a syntax error); the verdict and end-to-end tests use Ruby's Prism
(skipped without Ruby >= 3.4)."""

import json
import shutil
import subprocess

import pytest

from ncm_train.cli import main
from ncm_train.ruby_eval import passk, search
from ncm_train.ruby_eval.search import Candidate, Settings

EOS, PAD = 0, 1


def _ruby_with_prism() -> bool:
    if shutil.which("ruby") is None:
        return False
    return subprocess.run(["ruby", "-e", "require 'prism'"], capture_output=True).returncode == 0


needs_ruby = pytest.mark.skipif(not _ruby_with_prism(), reason="needs ruby >= 3.4 with Prism")


class FakeModel:
    """Characters as tokens (id = code point + 2). `script(prompt_text, row)` gives each window's text (`row`
    counts every window written so far); a text shorter than the window ends with the end token."""

    def __init__(self, script, window=8):
        self.script, self.window, self.eos, self.pad = script, window, EOS, PAD
        self.prefixes, self.seeds, self.calls = [], [], 0

    def encode(self, text):
        return [ord(c) + 2 for c in text]

    def decode(self, ids):
        ids = list(ids)
        if EOS in ids:
            ids = ids[: ids.index(EOS)]
        return "".join(chr(i - 2) for i in ids if i not in (EOS, PAD))

    def seed(self, value):
        self.seeds.append(value)

    def sample(self, prefixes):
        out = []
        for prefix in prefixes:
            self.prefixes.append(prefix)
            ids = self.encode(self.script(self.decode(prefix), self.calls))[: self.window]
            self.calls += 1
            if len(ids) < self.window:
                ids += [EOS] + [PAD] * (self.window - len(ids) - 1)
            out.append(ids)
        return out


def fake_parse(texts):
    """Prism-shaped results of a toy language: each unclosed `{` is a tail error (`*_term`), each `!` an error of
    the 'other' class (when not at the very end of the text, where classify_error calls it tail)."""
    out = []
    for text in texts:
        data = text.encode()
        errors = []
        depth = 0
        for offset, byte in enumerate(data):
            if byte == ord("{"):
                depth += 1
            elif byte == ord("}"):
                depth -= 1
            elif byte == ord("!"):
                errors.append(["unexpected_bang", "syntax", offset, offset + 1, "unexpected '!'"])
        errors += [["brace_term", "syntax", 0, 1, "expected a `}`"]] * max(depth, 0)
        out.append({"bytes": len(data), "errors": errors})
    return out


PROBLEM = passk.Problem("toy", "# p\nf\n", "", ("\n\n",))


def run(script, settings, problem=PROBLEM, window=8, parse=fake_parse, seed=3):
    model = FakeModel(script, window)
    return model, search.search_problem(model, problem, settings, parse, seed=seed)


# --------------------------------------------------------------------------------------------
# pieces
# --------------------------------------------------------------------------------------------


def test_settings_check_their_numbers():
    assert Settings().budget == 60 and Settings(candidates=5, rounds=2).budget == 10
    with pytest.raises(ValueError, match="--keep must be at least 1"):
        Settings(keep=0)
    with pytest.raises(ValueError, match="--keep-rule"):
        Settings(keep_rule="best")


def test_split_budget_and_cut_at_stop():
    assert search.split_budget(20, 4) == [5, 5, 5, 5]
    assert search.split_budget(20, 3) == [7, 7, 6]
    assert search.split_budget(2, 3) == [1, 1, 0]
    assert search.cut_at_stop("a\n#b\n\nc", ("\n\n", "\n#")) == ("a", "\n#")  # the first one in the text
    assert search.cut_at_stop("abc", ("\n\n",)) == ("abc", None)
    assert search.cut_at_stop("x\n\ny", ("\n\n",))[0] == passk.truncate("x\n\ny", ("\n\n",))


def test_locate_counts_lines_and_characters():
    text = "ab\ncé d\n"
    assert search.locate(text, 0) == (1, 1)
    assert search.locate(text, 3) == (2, 1)
    assert search.locate(text, len("ab\ncé ".encode())) == (2, 4)  # é is 2 bytes, 1 character


def _parsed(*errors):
    return {"bytes": 0, "errors": [list(e) for e in errors]}


def test_verdict_classes_and_prompt_errors_without_ruby():
    prompt = "# p\ndef f\n"
    term = ("def_term", "syntax", 4, 7, "expected an `end` to close the `def` statement")
    other = ("unexpected_token", "syntax", 14, 15, "unexpected ','")
    keys = search.prompt_classes(prompt, _parsed(term))
    assert keys == {("def_term", 4): "tail"}
    text = "  x , y\n  z\n"
    alive = search.verdict(prompt, text, False, False, _parsed(term), keys)
    assert alive["verdict"] == "alive" and alive["unclosed"] == 1 == alive["tail"]
    assert alive["errors"][0]["in_prompt"] and not alive["errors"][0]["excused"]
    assert alive["reason"] == "1 unclosed construct(s), 1 tail error(s)"
    dead = search.verdict(prompt, text, False, False, _parsed(term, other), keys)
    assert dead["verdict"] == "dead" and dead["reason"].startswith("other error at 3:5: unexpected ','")
    assert dead["errors"][1] == {
        "type": "unexpected_token",
        "message": "unexpected ','",
        "class": "other",
        "line": 3,
        "column": 5,
        "start": 14,
        "end": 15,
        "in_prompt": False,
        "excused": False,
    }
    # the same 'other' error already in the prompt does not count
    excused = keys | {("unexpected_token", 14): "other"}
    assert search.verdict(prompt, text, False, False, _parsed(term, other), excused)["verdict"] == "alive"
    # one that was tail in the prompt alone (it stopped there) counts once the completion makes it 'other'
    tail_before = keys | {("unexpected_token", 14): "tail"}
    assert search.verdict(prompt, text, False, False, _parsed(term, other), tail_before)["verdict"] == "dead"
    # a tail error that is not a `*_term` one: still alive, but nothing unclosed
    at_end = ("unexpected_token_close_context", "syntax", 20, 21, "unexpected end-of-input, assuming ...")
    result = search.verdict(prompt, text, False, False, _parsed(at_end), keys)
    assert result["verdict"] == "alive" and result["unclosed"] == 0 and result["tail"] == 1
    assert search.verdict(prompt, text, False, False, _parsed(), keys)["verdict"] == "done"
    assert (
        search.verdict(prompt, text, True, False, _parsed(), keys)["reason"] == "cut at a stop token, function closed"
    )
    # unfinished but cannot go on
    assert search.verdict(prompt, text, True, False, _parsed(term), keys)["verdict"] == "dead"
    assert (
        search.verdict(prompt, text, False, True, _parsed(term), keys)["reason"]
        == "end token with 1 unclosed construct(s), 1 tail error(s)"
    )


def _candidate(cid, verdict, unclosed=0, depth=1, completion=None, bad=0):
    errors = [{"class": "other", "in_prompt": False, "excused": False}] * bad
    parent = _candidate(cid + "^", "alive", depth=depth - 1) if depth > 1 else None
    return Candidate(
        cid, parent, depth, [], [], completion=completion or cid, verdict=verdict, unclosed=unclosed, errors=errors
    )


def test_select_dedupes_and_ranks():
    alive = [
        _candidate("a", "alive", 3),
        _candidate("b", "alive", 1),
        _candidate("c", "alive", 1, completion="b"),
        _candidate("d", "alive", 2),
    ]
    kept, decisions = search.select(alive, 2, "fewest-unclosed")
    assert [c.id for c in kept] == ["b", "d"]
    assert decisions["c"] == "dropped: same completion as b"
    assert decisions["a"].startswith("dropped: rank 3 of 3") and decisions["b"].startswith("kept: rank 1 of 3")
    kept, _ = search.select(alive, 2, "random")  # the order given
    assert [c.id for c in kept] == ["a", "b"]


def test_fill_order_and_repeat():
    pool = [
        _candidate("d1", "dead", bad=2),
        _candidate("a1", "alive", 2),
        _candidate("x", "done"),
        _candidate("a2", "alive", 1, depth=2),
        _candidate("a3", "alive", 3, depth=2),
        _candidate("d2", "dead", bad=0),
    ]
    assert [c.id for c in search.fill(pool, 6)] == ["x", "a2", "a3", "a1", "d2", "d1"]
    # deepest by path, not by round: a restart's round-3 candidate has a path of one window
    restarted = _candidate("r3", "alive", 0)
    restarted.round = 3
    assert [c.id for c in search.fill([restarted, _candidate("p2", "alive", 5, depth=2)], 2)] == ["p2", "r3"]
    assert [c.id for c in search.fill(pool, 2)] == ["x", "a2"]
    assert [c.id for c in search.fill(pool[:1], 3)] == ["d1", "d1", "d1"]  # repeated up to S
    with pytest.raises(ValueError):
        search.fill([], 1)


# --------------------------------------------------------------------------------------------
# the search with a fake parser
# --------------------------------------------------------------------------------------------


def test_budget_rounds_and_prompts_of_a_search_that_stays_alive():
    """Every window opens a brace: everything stays alive, the budget K x R is spent, B kept per round."""
    model, result = run(lambda prompt, row: f"{{{row:07d}", Settings(candidates=4, keep=2, rounds=3, samples=4))
    record, trace = result["record"], result["trace"]
    assert record["windows"] == 12 == record["budget"] and record["rounds"] == 3
    assert [r["windows"] for r in trace["rounds"]] == [4, 4, 4]
    assert [len(r["kept"]) for r in trace["rounds"]] == [2, 2, 0]
    assert trace["rounds"][2]["stopped"] == "last round (3)"
    # round 2: 2 windows from each kept candidate, prompted by the last 8 tokens of prompt + its window
    assert [i["windows"] for i in trace["rounds"][1]["inputs"]] == [2, 2]
    first_kept = trace["rounds"][0]["kept"][0]
    window = next(c["raw"] for c in trace["rounds"][0]["candidates"] if c["id"] == first_kept)
    assert trace["rounds"][1]["inputs"][0] == {
        "parent": first_kept,
        "prompt_text": ("# p\nf" + window)[-8:],
        "prompt_tokens": 8,
        "padded": False,
        "windows": 2,
        "prefix_ids": model.prefixes[4],
    }
    assert model.decode(model.prefixes[4]) == ("# p\nf" + window)[-8:]
    # round 1's input: the prompt without its final line break, padded to the window
    assert trace["rounds"][0]["inputs"][0] == {
        "parent": None,
        "prompt_text": "# p\nf",
        "prompt_tokens": 5,
        "padded": True,
        "windows": 4,
        "prefix_ids": model.encode("# p\nf") + [PAD] * 3,
    }
    assert model.prefixes[0] == model.encode("# p\nf") + [PAD] * 3
    # fill: the deepest alive candidates; completions are the whole path, prompt whitespace healed
    assert record["final_sources"] == {"alive": 4, "done": 0, "dead": 0}
    assert all(item["id"].startswith("3.") and len(item["path"]) == 3 for item in trace["final"])
    assert len(record["completions"]) == 4 and all(len(c) == 24 for c in record["completions"])
    assert record["whitespace_mismatch"] == 4  # the windows did not start with the prompt's "\n"
    # the window ids replay each step: decoded, they are the raw window; prompt ids + path windows = the history
    candidate = trace["rounds"][1]["candidates"][0]
    assert model.decode(candidate["window_ids"]) == candidate["raw"] and len(candidate["window_ids"]) == 8


def test_search_stops_once_enough_are_done():
    _, result = run(lambda prompt, row: "\n{a}", Settings(candidates=4, keep=2, rounds=3, samples=3))
    record, trace = result["record"], result["trace"]
    assert record["windows"] == 4 and record["rounds"] == 1 and record["final_sources"]["done"] == 3
    assert record["completions"] == ["{a}"] * 3 and record["whitespace_mismatch"] == 0
    assert trace["rounds"][0]["stopped"] == "4 done candidates, S = 3"
    assert trace["rounds"][0]["candidates"][0]["reason"] == "end token, function closed"


def test_a_round_without_alive_candidates_restarts_from_the_prompt_or_stops():
    script = lambda prompt, row: "\n{a!b{cd"  # noqa: E731 - dead: an 'other' error
    model, result = run(script, Settings(candidates=2, keep=2, rounds=3, samples=5))
    record, trace = result["record"], result["trace"]
    assert record["windows"] == 6 == record["budget"] and record["rounds"] == 3
    assert [r["next"] for r in trace["rounds"]] == ["restart from the prompt: no alive candidate"] * 2 + [None]
    assert all(r["inputs"][0]["parent"] is None for r in trace["rounds"])
    assert model.prefixes[2] == model.prefixes[0]  # round 2 is prompted by the problem's prompt again
    assert record["final_sources"] == {"done": 0, "alive": 0, "dead": 5} and len(record["completions"]) == 5
    candidate = trace["rounds"][0]["candidates"][0]
    assert candidate["verdict"] == "dead" and candidate["decision"] == "not continued: dead"
    assert [e["class"] for e in candidate["errors"]] == ["other", "tail", "tail"]
    # without restarts the search stops, and the few candidates are repeated up to S
    _, result = run(script, Settings(candidates=2, keep=2, rounds=3, samples=5, restart=False))
    assert result["record"]["windows"] == 2 and result["trace"]["rounds"][0]["stopped"] == "no alive candidate"
    assert len(result["record"]["completions"]) == 5


def test_a_stop_token_ends_a_candidate():
    windows = ["\n{a}\n\nzz", "\n{ab\n\nz", "\n{abcdef"]
    _, result = run(lambda prompt, row: windows[row % 3], Settings(candidates=3, keep=1, rounds=2, samples=3))
    first = result["trace"]["rounds"][0]["candidates"]
    assert [c["verdict"] for c in first] == ["done", "dead", "alive"]
    assert first[0]["stop_token"] == "\n\n" and first[0]["completion"] == "{a}"
    assert first[0]["raw_completion"] == "{a}\n\nzz" and first[0]["checked"] == "# p\nf\n{a}"
    assert first[1]["reason"] == "cut at a stop token with 1 unclosed construct(s), 1 tail error(s)"
    assert first[2]["kept"] and first[2]["decision"].startswith("kept: rank 1 of 1")
    # round 2 continues 1.2: the completion is checked whole, all its windows
    second = result["trace"]["rounds"][1]["candidates"]
    assert second[0]["completion"] == "{abcdef\n{a}" and second[0]["stop_token"] == "\n\n"
    assert second[0]["verdict"] == "dead" and second[0]["path"] == ["1.2", "2.0"]
    assert result["record"]["final_sources"] == {"done": 1, "alive": 2, "dead": 0}  # 1.0, then 2.2 and 1.2


def test_prompt_errors_do_not_count_against_candidates():
    problem = passk.Problem("bang", "# p!\nf\n", "", ("\n\n",))
    _, result = run(lambda prompt, row: "\n{a}", Settings(candidates=2, keep=1, rounds=1, samples=2), problem)
    trace = result["trace"]
    assert trace["prompt_errors"][0]["class"] == "head"  # on the first line
    candidate = trace["rounds"][0]["candidates"][0]
    assert candidate["verdict"] == "done" and candidate["errors"][0]["in_prompt"] and candidate["errors"][0]["excused"]


def test_random_keep_rule_is_seeded():
    """Six distinct alive candidates, all with one unclosed brace: fewest-unclosed keeps the first two in sampling
    order; random keeps a seeded shuffle's first two, the same for one seed, others for other seeds."""
    script = lambda prompt, row: f"{{{row:07d}"  # noqa: E731
    fewest = run(script, Settings(candidates=6, keep=2, rounds=2, samples=2))[1]
    assert fewest["trace"]["rounds"][0]["kept"] == ["1.0", "1.1"]
    settings = Settings(candidates=6, keep=2, rounds=2, samples=2, keep_rule="random")
    kept = {seed: run(script, settings, seed=seed)[1]["trace"]["rounds"][0]["kept"] for seed in range(6)}
    assert kept[0] == run(script, settings, seed=0)[1]["trace"]["rounds"][0]["kept"]
    assert len({tuple(k) for k in kept.values()}) > 1
    assert any(k != ["1.0", "1.1"] for k in kept.values())
    decisions = [c["decision"] for c in run(script, settings, seed=0)[1]["trace"]["rounds"][0]["candidates"]]
    assert all("seeded shuffle" in d for d in decisions)


def test_trace_is_json_and_renders(tmp_path):
    windows = ["\n{a}\n\nzz", "\n{a!b c", "\n{abcdef", "}"]
    _, result = run(lambda prompt, row: windows[min(row, 3)], Settings(candidates=3, keep=1, rounds=2, samples=4))
    trace = json.loads(json.dumps(result["trace"]))
    assert set(trace) == {
        "name",
        "prompt",
        "stop_tokens",
        "settings",
        "windows",
        "budget",
        "prompt_errors",
        "rounds",
        "final",
    }
    assert set(trace["rounds"][0]) == {"round", "windows", "inputs", "candidates", "kept", "next", "stopped"}
    assert set(trace["rounds"][0]["inputs"][0]) == {
        "parent",
        "prompt_text",
        "prompt_tokens",
        "padded",
        "windows",
        "prefix_ids",
    }
    assert set(trace["rounds"][0]["candidates"][0]) >= {
        "id",
        "parent",
        "path",
        "raw",
        "window_ids",
        "unclosed",
        "tail",
        "raw_completion",
        "completion",
        "stop_token",
        "checked",
        "verdict",
        "reason",
        "errors",
        "kept",
        "decision",
    }
    assert set(trace["final"][0]) == {"index", "id", "path", "verdict", "completion", "sha256"}
    assert trace["final"][0]["completion"] == result["record"]["completions"][0]
    text = search.render_tree(trace)
    for piece in (
        "== toy",
        "round 1: 3 windows; kept 1.2; next: continue 1.2",
        "*1.2 (path 1.2) ALIVE",
        'cut at stop token "\\n\\n"',
        "- other 3:3 unexpected_bang: unexpected '!'",
        "input for 1.2 (3 windows",
        "final completions:",
        "2.0 (path 1.2 > 2.0) DONE",
    ):
        assert piece in text, piece
    compact = search.render_tree(trace, full=False)
    assert "raw window" not in compact and "1.1 (path 1.1) DEAD" in compact
    # test results linked to the tree paths
    results = [
        {
            "name": "toy",
            "index": i,
            "status": "OK" if i == 0 else "SyntaxError",
            "passed": i == 0,
            "exit_code": 0 if i == 0 else 1,
            "stderr": "" if i == 0 else "x.rb: syntax error",
        }
        for i in range(4)
    ]
    completions = {"toy": result["record"]["completions"]}
    # results for other completions than the trace's, or completions that are not the trace's: refused, unchanged
    for bad_results, bad_completions, message in (
        (results[:3], completions, "1 missing"),
        (results + [{**results[0], "index": 4}], completions, "1 not in the trace"),
        (results + [results[0]], completions, "two results for toy #0"),
        (results, {"toy": completions["toy"][:3]}, "no completion toy #3"),
        (results, {"toy": ["x"] + completions["toy"][1:]}, "toy #0 in the completions file is not the one"),
    ):
        with pytest.raises(ValueError, match=message):
            search.link_results([trace], bad_results, bad_completions)
        assert "status" not in trace["final"][0]
    assert search.link_results([trace], results, completions) == 4
    assert trace["final"][0]["status"] == "OK" and trace["final"][1]["passed"] is False
    assert "-> SyntaxError" in search.render_tree(trace)


def test_runtime_model_batches_and_seeds():
    import torch
    from omegaconf import OmegaConf

    class Runtime:
        config = OmegaConf.create({"model": {"prefix_len": 4}})
        eos, pad, device = EOS, PAD, torch.device("cpu")
        prompt_pad_problem = None
        calls = []

        def generate_tokens(self, prefix, first):
            self.calls.append(len(prefix))
            return prefix + torch.randint(0, 3, prefix.shape)

    runtime = Runtime()
    model = search.RuntimeModel(runtime, batch_size=2)
    model.seed(5)
    first = model.sample([[5, 5, 5, 5]] * 5)
    model.seed(5)
    assert model.sample([[5, 5, 5, 5]] * 5) == first and len(first) == 5
    assert runtime.calls == [2, 2, 1, 2, 2, 1]


# --------------------------------------------------------------------------------------------
# with Prism, and the command line
# --------------------------------------------------------------------------------------------

ADD = passk.Problem(
    name="toy_add",
    prompt="# add two numbers\ndef add(a, b)\n",
    tests="require 'test/unit'\nclass TestHumanEval < Test::Unit::TestCase\n  def test_add\n"
    "    candidate = method(:add)\n    assert_equal(3, candidate.call(1, 2))\n  end\nend\n",
    stop_tokens=("\nclass", "\ndef", "\n#", "\n\n"),
)


@needs_ruby
def test_verdicts_on_real_ruby():
    from ncm_train.ruby_eval.syntax import PrismParser

    cases = {
        "  a + b\nend": "done",
        "  a + b\nend\n\nputs 1": "done",  # cut
        "  if a > 0\n    a + b": "alive",
        "  [a,\n   b": "alive",
        "  a + b\nend\nend": "dead",  # unexpected end: head
        "  a = = b\n  b\n": "dead",
        "  a ) b": "dead",  # "unexpected ')', expecting end-of-input": not tail
        "  a + b\nend)": "dead",  # a stray closer at the very end: head
        "  x = 1 2": "dead",  # "unexpected integer, expecting end-of-input" at the very end: other
        "  if a\n    b\n\n  end\nend": "dead",  # a blank line in the body: cut there, unfinished
    }
    with PrismParser() as parser:
        (prompt,) = parser.parse([ADD.prompt])
        keys = search.prompt_classes(ADD.prompt, prompt)
        assert prompt["errors"] and set(keys.values()) == {"tail"}
        for text, expected in cases.items():
            cut, stop = search.cut_at_stop(text, ADD.stop_tokens)
            (parsed,) = parser.parse([ADD.prompt + cut])
            result = search.verdict(ADD.prompt, cut, stop is not None, False, parsed, keys)
            assert result["verdict"] == expected, (text, result)
        # an error that is tail in the prompt alone (it stops there) counts once the completion makes it other
        bad_prompt = "def f(a, b)\n  return a ?\n"
        (alone,) = parser.parse([bad_prompt])
        keys = search.prompt_classes(bad_prompt, alone)
        assert "tail" in keys.values()
        (parsed,) = parser.parse([bad_prompt + "\nend"])
        result = search.verdict(bad_prompt, "\nend", False, False, parsed, keys)
        assert result["verdict"] == "dead", result


def _add_script(prompt, row):
    """Round 1: a finished body, an open `if` (exactly one window long, so no end token), a broken one."""
    if "if a > 5" in prompt:
        return "\n  else\n    0\n  end\nend\n\n"  # wrong for add(1, 2)
    return ["\n  a + b\nend\n\n", "\n  if a > 5\n    a + b".ljust(24), "\n  a ) b\n"][row % 3]


@needs_ruby
def test_cli_search_show_link_and_passk(tmp_path, monkeypatch, capsys):
    problems = tmp_path / "problems.jsonl"
    passk.write_prompts({ADD.name: ADD}, problems)
    monkeypatch.setattr(search, "load_model", lambda *a, **k: (FakeModel(_add_script, 24), {"checkpoint_dir": "x"}))
    out, trace = tmp_path / "search.jsonl", tmp_path / "trace.jsonl"
    argv = [
        "ruby-eval",
        "search",
        "--checkpoint-dir",
        "x",
        "--dataset",
        str(problems),
        "--out",
        str(out),
        "--trace",
        str(trace),
        "--candidates",
        "6",
        "--keep",
        "2",
        "--rounds",
        "2",
        "--samples",
        "6",
        "--seed",
        "0",
    ]
    main(argv)
    summary = json.loads(capsys.readouterr().out)
    assert summary["budget_windows_per_problem"] == 12 and summary["windows_per_problem"]["total"] == 12
    assert summary["final_sources"] == {"done": 6, "alive": 0, "dead": 0}
    assert json.loads((tmp_path / "search.jsonl.meta.json").read_text())["problems"] == 1
    [record] = search.read_jsonl(out)
    # round 1: 2 done, 2 alive (one distinct), 2 dead; round 2: 6 windows from 1.1, all done
    assert len(record["completions"]) == 6 and record["windows"] == 12 and record["done_found"] == 8
    assert record["completions"][:2] == ["  a + b\nend"] * 2
    [row] = search.read_jsonl(trace)
    assert row["rounds"][0]["kept"] == ["1.1"]  # identical alive completions count once
    assert row["final"][2]["path"] == ["1.1", "2.0"]
    with pytest.raises(SystemExit, match="Output already exists"):
        main(argv)

    results = tmp_path / "results.jsonl"
    main(
        [
            "ruby-eval",
            "passk",
            "--dataset",
            str(problems),
            "--completions",
            str(out),
            "--ks",
            "1",
            "--results",
            str(results),
        ]
    )
    assert json.loads(capsys.readouterr().out)["pass_at_k"]["pass@1"] == pytest.approx(2 / 6)

    linked = tmp_path / "linked.jsonl"
    link = ["ruby-eval", "search-link", "--trace", str(trace), "--results", str(results), "--completions", str(out)]
    # results of other completions (here: one result fewer) are refused
    short = tmp_path / "short.jsonl"
    short.write_text("".join(results.read_text().splitlines(keepends=True)[:5]))
    with pytest.raises(SystemExit, match="ncm-train ruby-eval search-link: the results are not for the trace"):
        main([*link[:5], str(short), *link[6:], "--out", str(tmp_path / "bad.jsonl")])
    assert not (tmp_path / "bad.jsonl").exists()
    main([*link, "--out", str(linked)])
    [row] = search.read_jsonl(linked)
    assert [item["status"] for item in row["final"]] == ["OK", "OK"] + ["Failure"] * 4
    main(["ruby-eval", "search-show", str(linked), "toy_add"])
    shown = capsys.readouterr().out
    assert "== toy_add" in shown and "-> OK" in shown and "-> Failure" in shown and "DEAD: other error" in shown
    with pytest.raises(SystemExit, match="no problem named 'nope'"):
        main(["ruby-eval", "search-show", str(linked), "nope"])


def test_cli_search_refuses_bad_settings_and_missing_ruby(tmp_path, monkeypatch):
    problems = tmp_path / "problems.jsonl"
    passk.write_prompts({ADD.name: ADD}, problems)
    monkeypatch.setattr(search, "load_model", lambda *a, **k: pytest.fail("the model must not load"))
    base = [
        "ruby-eval",
        "search",
        "--checkpoint-dir",
        "x",
        "--dataset",
        str(problems),
        "--out",
        str(tmp_path / "o.jsonl"),
    ]
    with pytest.raises(SystemExit, match="ncm-train ruby-eval search: --candidates must be at least 1"):
        main([*base, "--candidates", "0"])
    with pytest.raises(SystemExit, match="'no-such-ruby' not found"):
        main([*base, "--ruby", "no-such-ruby"])
    assert not (tmp_path / "o.jsonl").exists()
    with pytest.raises(SystemExit, match=r"ncm-train ruby-eval search: --trace .*: no directory"):
        main([*base, "--trace", str(tmp_path / "missing" / "t.jsonl")])


@needs_ruby
def test_cli_search_checks_prompts_first_and_leaves_partial_files_on_failure(tmp_path, monkeypatch):
    empty = passk.Problem("empty", "\n", ADD.tests, ADD.stop_tokens)
    problems = tmp_path / "problems.jsonl"
    passk.write_prompts({ADD.name: ADD, "empty": empty}, problems)
    model = FakeModel(_add_script, 24)
    monkeypatch.setattr(search, "load_model", lambda *a, **k: (model, {}))
    out, trace = tmp_path / "o.jsonl", tmp_path / "t.jsonl"
    base = ["ruby-eval", "search", "--checkpoint-dir", "x", "--out", str(out), "--trace", str(trace)]
    # an empty prompt (the second one) fails before any window is generated or any file written
    with pytest.raises(SystemExit, match="ncm-train ruby-eval search: prompt 'empty' is empty"):
        main([*base, "--dataset", str(problems)])
    assert model.calls == 0 and sorted(p.name for p in tmp_path.iterdir()) == ["problems.jsonl"]

    # a failure mid-run: no finished-looking output or trace, the partial files say where the rest is
    passk.write_prompts(
        {ADD.name: ADD, "add2": passk.Problem("add2", ADD.prompt, ADD.tests, ADD.stop_tokens)}, tmp_path / "two.jsonl"
    )

    def broken(prefixes):
        if model.calls >= 6:
            raise ValueError("the model broke")
        return FakeModel.sample(model, prefixes)

    monkeypatch.setattr(model, "sample", broken)
    with pytest.raises(SystemExit, match=r"the model broke \(partial output: .*o\.jsonl\..*\.partial, .*t\.jsonl"):
        main([*base, "--dataset", str(tmp_path / "two.jsonl"), "--candidates", "6", "--rounds", "1"])
    assert not out.exists() and not trace.exists()
    [partial_trace] = tmp_path.glob("t.jsonl.*.partial")
    assert [row["name"] for row in search.read_jsonl(partial_trace)] == ["toy_add"]

    # an output directory that cannot be written: a clean message, not a traceback
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        with pytest.raises(SystemExit, match="ncm-train ruby-eval search: .*(Permission denied|not writable)"):
            main(
                [
                    "ruby-eval",
                    "search",
                    "--checkpoint-dir",
                    "x",
                    "--dataset",
                    str(tmp_path / "two.jsonl"),
                    "--out",
                    str(locked / "o.jsonl"),
                    "--trace",
                    str(locked / "t.jsonl"),
                ]
            )
        with pytest.raises(SystemExit, match="ncm-train ruby-eval search: .*not writable"):  # --out, up front
            main(
                [
                    "ruby-eval",
                    "search",
                    "--checkpoint-dir",
                    "x",
                    "--dataset",
                    str(tmp_path / "two.jsonl"),
                    "--out",
                    str(locked / "o.jsonl"),
                ]
            )
    finally:
        locked.chmod(0o700)
