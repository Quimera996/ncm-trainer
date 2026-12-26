"""Ruby evaluation (`ncm_train.ruby_eval`, `ncm-train ruby-eval`) on fixtures, no network: samples and reference
windows, texts for a llama.cpp judge and repeat counts, Prism batching and error classes (skipped without Ruby
>= 3.4), judge perplexity arithmetic with fake models, the pass@k estimator and the MultiPL-E-style runner on tiny
problems (the runner tests need Ruby too)."""

import json
import math
import os
import pickle
import shutil
import subprocess
import time

import numpy as np
import pytest
from omegaconf import OmegaConf

from conftest import WINDOW, generator_config
from ncm_train.cli import main
from ncm_train.ruby_eval import cli as cli_module
from ncm_train.ruby_eval import judge, passk, samples, syntax
from ncm_train.upstream import REPO_ROOT


def _ruby_with_prism() -> bool:
    if shutil.which("ruby") is None:
        return False
    return subprocess.run(["ruby", "-e", "require 'prism'"], capture_output=True).returncode == 0


needs_ruby = pytest.mark.skipif(not _ruby_with_prism(), reason="needs ruby >= 3.4 with Prism")


def cli(argv):
    main(["ruby-eval", *argv])


# --------------------------------------------------------------------------------------------
# samples and reference windows
# --------------------------------------------------------------------------------------------
FILES = [
    "def add(a, b)\n  a + b\nend\n",  # 27 bytes + EOS: a full window and an end-aligned tail (WINDOW 16)
    "x = 1\n",  # shorter than a window: runs on into the next file
    "puts 'hello world'\n",
]


def _ids(text: str) -> list[int]:
    return [b + 2 for b in text.encode("utf-8")]  # byte-level vocab: 0 eos, 1 pad, 2.. bytes


def _layouts(lengths: list[int], window: int) -> tuple[np.ndarray, np.ndarray]:
    """The offsets files of docs/ruby.md: pad layout (consecutive chunks of every file) and full layout
    (consecutive full chunks, an end-aligned tail, a short file as one window), each ending with the length."""
    pad, full, position = [], [], 0
    for length in lengths:
        pad += range(position, position + length, window)
        if length <= window:
            full.append(position)
        else:
            full += range(position, position + length - window + 1, window)
            if length % window:
                full.append(position + length - window)
        position += length
    return np.array([*pad, position], dtype=np.int64), np.array([*full, position], dtype=np.int64)


@pytest.fixture
def ruby_data(tmp_path):
    """A validation split of three files in the layout of configs/ruby, a byte-level vocabulary, and a tiny
    generator config (window WINDOW) on it."""
    tokens = [np.asarray(_ids(text) + [0], dtype=np.uint16) for text in FILES]
    stream = np.concatenate(tokens)
    stream.tofile(tmp_path / "valid.bin")
    pad, full = _layouts([len(t) for t in tokens], WINDOW)
    np.save(tmp_path / "valid_pad.npy", pad)
    np.save(tmp_path / "valid_full.npy", full)
    vocab = {0: b"<|endoftext|>", 1: b"<|pad|>", **{i + 2: bytes([i]) for i in range(256)}}
    with open(tmp_path / "bpe_vocab.pickle", "wb") as fh:
        pickle.dump(vocab, fh)
    data = {"train_bin": str(tmp_path / "valid.bin"), "valid_bin": str(tmp_path / "valid.bin"), "dtype": "uint16",
            "train_offsets": str(tmp_path / "valid_full.npy"), "valid_offsets": str(tmp_path / "valid_full.npy"),
            "eos_token_id": 0, "pad_token_id": 1, "window": {"mode": "story_start", "short_stories": "continue"}}
    config = generator_config({"data": data}, tmp_path / "run", tmp_path / "tokenizer.pt")
    OmegaConf.save(config, tmp_path / "generator.yaml")
    return {"data": OmegaConf.create(data), "vocab": vocab, "stream": stream, "pad": pad, "full": full,
            "config": str(tmp_path / "generator.yaml"), "vocab_file": str(tmp_path / "bpe_vocab.pickle")}


def _flat() -> str:
    return "".join(text + "\x00" for text in FILES)  # EOS as one marker byte: stream positions are characters


def test_reference_windows_decode_the_training_windows(ruby_data):
    starts = ruby_data["full"][:-1]
    windows = samples.reference_windows(ruby_data["data"], ruby_data["vocab"], len(starts), seed=3, window=WINDOW)
    assert sorted(w["window_index"] for w in windows) == list(range(len(starts)))
    flat = _flat()
    for window in windows:
        start = int(starts[window["window_index"]])
        assert len(window["raw_ids"]) == WINDOW  # full layout: always WINDOW real tokens
        expected = flat[start : start + WINDOW].split("\x00")[0]  # cut at the first EOS, like upstream
        assert window["text"] == expected
        assert samples.decode(window["raw_ids"], ruby_data["vocab"]) == expected


def test_reference_windows_short_file_and_options(ruby_data):
    data, vocab = ruby_data["data"], ruby_data["vocab"]
    short_start = len(_ids(FILES[0])) + 1
    ids = ruby_data["stream"][short_start : short_start + WINDOW].astype(int).tolist()
    assert samples.decode(ids, vocab) == "x = 1\n"  # cut at EOS
    assert samples.decode(ids, vocab, cut_at_eos=False) == "x = 1\nputs 'hel"  # EOS dropped, runs on
    first = samples.reference_windows(data, vocab, 3, seed=1, window=WINDOW)
    assert first == samples.reference_windows(data, vocab, 3, seed=1, window=WINDOW)
    other = samples.reference_windows(data, vocab, 3, seed=2, window=WINDOW)
    assert [w["window_index"] for w in first] != [w["window_index"] for w in other]
    kept = samples.reference_windows(data, vocab, 5, seed=0, cut_at_eos=False, window=WINDOW)
    assert any("\n" in w["text"] and "puts" in w["text"] and "x = 1" in w["text"] for w in kept)
    with pytest.raises(ValueError, match="asked for 6 reference windows, the valid split has 5"):
        samples.reference_windows(data, vocab, 6, window=WINDOW)


def test_reference_windows_pad_layout(ruby_data):
    data = OmegaConf.merge(ruby_data["data"], {"valid_offsets": str(ruby_data["data"].valid_bin).replace(
        "valid.bin", "valid_pad.npy"), "window": {"short_stories": "pad"}})
    offsets, flat = ruby_data["pad"], _flat()
    windows = samples.reference_windows(data, ruby_data["vocab"], len(offsets) - 1, seed=0, window=WINDOW)
    for window in windows:
        index, ids = window["window_index"], window["raw_ids"]
        start, end = int(offsets[index]), int(offsets[index + 1])
        real = min(end - start, WINDOW)
        assert len(ids) == WINDOW and ids[real:] == [1] * (WINDOW - real)  # padded like TokenWindows.get
        assert window["text"] == flat[start : start + real].split("\x00")[0]
    # the short file's chunk ends at its EOS: no tokens of the next file, unlike the full layout
    short = next(w for w in windows if int(offsets[w["window_index"]]) == len(_ids(FILES[0])) + 1)
    assert samples.decode(short["raw_ids"], ruby_data["vocab"], cut_at_eos=False) == "x = 1\n"


def test_special_ids_come_from_the_config():
    assert samples.special_ids() == (0, 1)
    assert samples.special_ids(OmegaConf.create({"eos_token_id": 3, "pad_token_id": 4})) == (3, 4)


def test_judge_text_and_repeat_counts():
    texts = ["def a\n  1\nend", "x = 1"]
    assert samples.judge_text(texts) == "def a\n  1\nend\n\nx = 1\n"
    assert samples.distinct_4grams(["a b c d a b c d"]) == pytest.approx(4 / 5)  # abcd twice of 5
    assert samples.distinct_4grams(["a b c", ""]) == 0.0  # no 4-gram at all
    assert samples.doubled_words(["adminadmin = 1", "foo foo", "spec.add__dependency", "nana"]) == 1
    assert samples.doubled_words(["x.typetype", "ab ab"]) == 1  # 3 letters and more, no space between


def test_cli_reference_and_texts(ruby_data, tmp_path, capsys):
    ref = tmp_path / "ref.jsonl"
    cli(["reference", "--config", ruby_data["config"], "--vocab", ruby_data["vocab_file"], "--reference-n", "4",
         "--out", str(ref)])
    records = samples.read_samples(ref)
    assert len(records) == 4 and all(len(r["raw_ids"]) == WINDOW for r in records)
    text_file = tmp_path / "reference.txt"
    capsys.readouterr()
    cli(["texts", str(ref), "--out", str(text_file)])
    report = json.loads(capsys.readouterr().out)
    assert report["n"] == 4 and report["doubled_words"] == 0
    assert text_file.read_text() == samples.judge_text([r["text"] for r in records])
    with pytest.raises(SystemExit, match="ncm-train ruby-eval reference: asked for 9"):
        cli(["reference", "--config", ruby_data["config"], "--vocab", ruby_data["vocab_file"], "--reference-n", "9",
             "--out", str(tmp_path / "x.jsonl")])




# --------------------------------------------------------------------------------------------
# Prism syntax score
# --------------------------------------------------------------------------------------------
GOOD = [
    "def add(a, b)\n  a + b\nend\n",
    "class Cart\n  attr_reader :items\n\n  def total = items.sum(&:price)\nend\n",
    'puts "日本語 #{1 + 2} 🚀"\n',
    "# only a comment",
    "",
]
TAIL = ["def foo\n  x = [1, 2,", "class A\n  def b\n    if c\n", 'x = "abc', "x = <<~EOS\nabc\n", "foo(1, "]
HEAD = ["    x + 1\n  end\nend\n", "  }\nend\nputs 1\n"]
OTHER = ["def (\n  1 +* 2\nend\n", "x = 1\ny = = 3\nputs y\n"]


@needs_ruby
def test_prism_batches_known_good_and_bad():
    texts = GOOD + TAIL + HEAD + OTHER
    with syntax.PrismParser(batch_size=3) as parser:  # several batches, last one partial
        parsed = parser.parse(texts)
        again = parser.parse(texts[:2])  # the process stays usable
    assert len(parsed) == len(texts)
    assert again == parsed[:2]
    results = [syntax.text_result(t, p) for t, p in zip(texts, parsed, strict=True)]
    assert [r["errors"] for r in results[: len(GOOD)]] == [0] * len(GOOD)
    assert all(r["errors"] > 0 for r in results[len(GOOD) :])
    tail = results[len(GOOD) : len(GOOD) + len(TAIL)]
    assert all(r["tail"] == r["errors"] for r in tail), tail
    head = results[len(GOOD) + len(TAIL) : len(GOOD) + len(TAIL) + len(HEAD)]
    assert all(r["other"] == 0 and r["head"] > 0 for r in head), head
    other = results[-len(OTHER) :]
    assert all(r["other"] > 0 for r in other), other
    assert parsed[2]["bytes"] == len(GOOD[2].encode("utf-8"))


@needs_ruby
def test_syntax_summary():
    texts = GOOD[:2] + TAIL[:2]
    with syntax.PrismParser() as parser:
        report = syntax.summarize(syntax.score([{"text": t} for t in texts], parser))
    assert report["n"] == 4
    assert report["parse_clean"] == 0.5 and report["parse_clean_nonempty"] == 0.5
    assert report["mean_tokens"] is None and report["cut_by_eos"] is None  # no raw_ids
    assert report["tail_only"] == 0.5
    assert report["clean_or_truncation_only"] == 1.0
    assert report["mean_other_errors"] == 0
    assert "def_term" in report["top_error_types"]
    assert "parses with 0 errors | 50.0%" in syntax.render({"samples": report})


@needs_ruby
def test_syntax_empty_and_eos_cut_texts_are_reported():
    # upstream-style samples: ids 0 = EOS, 1 = pad; text = the decode before the first EOS
    records = [
        {"text": "", "raw_ids": [0, 5, 6, 7]},  # EOS first: empty, parses "clean", cut
        {"text": "x = 1\n", "raw_ids": [5, 6, 0, 7]},  # cut by EOS
        {"text": "def a\n", "raw_ids": [5, 6, 7, 0]},  # EOS at the last position: not a cut
        {"text": "puts 1\n", "raw_ids": [5, 6, 7, 8]},
    ]
    with syntax.PrismParser() as parser:
        report = syntax.summarize(syntax.score(records, parser))
    assert report["empty_texts"] == 1
    assert report["parse_clean"] == 0.75  # the empty text counts as clean ...
    assert report["parse_clean_nonempty"] == pytest.approx(2 / 3)  # ... and not here
    assert report["cut_by_eos"] == 0.5  # the empty one and "x = 1"
    assert report["mean_tokens"] == pytest.approx((0 + 2 + 3 + 4) / 4) and report["median_tokens"] == 2.5
    assert report["mean_bytes"] == pytest.approx((0 + 6 + 6 + 7) / 4)
    table = syntax.render({"samples": report})
    assert "non-empty texts | 66.7%" in table and "cut by EOS before the last position | 50.0%" in table


@needs_ruby
def test_lone_surrogates_are_sanitized():
    text = "x = '\ud800'\ndef a\n"  # a lone surrogate, as json.loads can produce
    assert syntax.clean(text) == "x = '?'\ndef a\n"
    with syntax.PrismParser() as parser:
        [result] = syntax.score([{"text": text}], parser)
        [parsed] = parser.parse([text])
    assert parsed["bytes"] == len(syntax.clean(text).encode("utf-8"))
    assert result["errors"] > 0 and result["tail"] == result["errors"]  # the unclosed def
    for error in parsed["errors"]:
        syntax.classify_error(error, text)  # no UnicodeEncodeError


@needs_ruby
def test_prism_stderr_goes_to_a_file_and_the_exit_code_is_waited_for(monkeypatch):
    monkeypatch.setenv("RUBYOPT", "-rno_such_lib_xyz")  # stripped: would make ruby fail at start
    with syntax.PrismParser() as parser:
        assert parser.parse(["x = 1"])[0]["errors"] == []
        parser.process.kill()
        with pytest.raises(syntax.PrismError, match=r"exit -9"):
            parser.parse(["x = 1"])


def test_prism_parser_missing_ruby():
    with pytest.raises(syntax.PrismError, match="not found"):
        syntax.PrismParser(ruby="no-such-ruby-binary")


@needs_ruby
def test_cli_syntax_samples_vs_reference(ruby_data, tmp_path, capsys):
    sample_file = tmp_path / "samples.jsonl"
    samples.write_records(sample_file, [{"output": t} for t in GOOD[:2] + TAIL[:2]])
    out = tmp_path / "report.json"
    given = ["--config", ruby_data["config"], "--vocab", ruby_data["vocab_file"], "--reference-n", "4"]
    cli(["syntax", str(sample_file), *given, "--out", str(out)])
    report = json.loads(out.read_text())
    assert report["samples"]["n"] == 4 and report["reference"]["n"] == 4
    assert report["reference_source"] == {"config": ruby_data["config"], "split": "valid", "n": 4, "seed": 0,
                                          "cut_at_eos": True}
    assert "samples (n=4) | reference (n=4)" in capsys.readouterr().err
    ref_file = tmp_path / "ref.jsonl"
    cli(["reference", *given, "--out", str(ref_file)])
    cli(["syntax", "--reference", str(ref_file), "--out", str(out)])
    assert json.loads(out.read_text())["reference"] == report["reference"]


def test_cli_syntax_without_ruby_says_so(tmp_path):
    sample_file = tmp_path / "samples.jsonl"
    samples.write_records(sample_file, [{"text": "x = 1"}])
    with pytest.raises(SystemExit, match="ncm-train ruby-eval syntax: 'no-such-ruby-binary' not found"):
        cli(["syntax", str(sample_file), "--reference-n", "0", "--ruby", "no-such-ruby-binary"])


# --------------------------------------------------------------------------------------------
# judge perplexity
# --------------------------------------------------------------------------------------------
def test_ppl_stats_known_values():
    vocab = 50
    counts = np.array([10, 20, 0, 5])
    sums = counts * math.log(vocab)  # a uniform judge: every token costs log(vocab)
    stats = judge.ppl_stats(sums, counts, bootstrap=200)
    assert stats["n"] == 4 and stats["n_scored"] == 3 and stats["tokens"] == 35
    assert stats["corpus_ppl"] == pytest.approx(vocab)
    assert stats["mean_text_ppl"] == pytest.approx(vocab)
    assert stats["corpus_ppl_ci95"] == pytest.approx([vocab, vocab])
    # corpus perplexity weights texts by tokens; the per-text mean does not
    stats = judge.ppl_stats([1.0 * 10, 3.0 * 30], [10, 30], bootstrap=0)
    assert stats["corpus_ppl"] == pytest.approx(math.exp(100 / 40))
    assert stats["mean_text_ppl"] == pytest.approx((math.e + math.e**3) / 2)
    assert "corpus_ppl_ci95" not in stats


def test_ppl_stats_per_seed_and_bootstrap_interval():
    rng = np.random.default_rng(0)
    counts = rng.integers(50, 150, size=200)
    sums = counts * rng.uniform(1.0, 2.0, size=200)
    seeds = [7] * 100 + [8] * 100
    stats = judge.ppl_stats(sums, counts, seeds, bootstrap=500)
    low, high = stats["corpus_ppl_ci95"]
    assert low < stats["corpus_ppl"] < high
    per_seed = [math.exp(sums[:100].sum() / counts[:100].sum()), math.exp(sums[100:].sum() / counts[100:].sum())]
    assert list(stats["per_seed_corpus_ppl"].values()) == pytest.approx(per_seed)
    assert stats["seed_std"] == pytest.approx(np.std(per_seed, ddof=1))
    assert stats == judge.ppl_stats(sums, counts, seeds, bootstrap=500)  # seeded


def test_text_nll_with_a_fake_uniform_model():
    torch = pytest.importorskip("torch")

    vocab = 11

    class Tokenizer:
        def __call__(
            self, texts, return_tensors=None, padding=False, truncation=False, max_length=None, pad_to_multiple_of=None
        ):
            ids = [[(ord(ch) % (vocab - 1)) + 1 for ch in t][:max_length] for t in texts]
            if return_tensors is None:
                return {"input_ids": ids}
            width = max(len(i) for i in ids)
            if pad_to_multiple_of:
                width = -(-width // pad_to_multiple_of) * pad_to_multiple_of
            return {
                "input_ids": torch.tensor([i + [0] * (width - len(i)) for i in ids]),
                "attention_mask": torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i in ids]),
            }

    class Uniform(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            return type("Out", (), {"logits": torch.zeros(*input_ids.shape, vocab)})()

    texts = ["abcdef", "a", "abc", "abcdefghij" * 3]
    sums, counts = judge.text_nll(Uniform(), Tokenizer(), texts, batch_size=2, max_length=20)
    assert counts.tolist() == [5, 0, 2, 19]  # every token after the first, up to max_length, no padding
    assert sums == pytest.approx(counts * math.log(vocab))
    assert judge.ppl_stats(sums, counts, bootstrap=0)["corpus_ppl"] == pytest.approx(vocab)


def test_unigram_entropy():
    assert judge.unigram_entropy([5] * 128) == 0.0  # pure repetition
    assert judge.unigram_entropy([1, 2, 3, 4]) == pytest.approx(math.log(4))
    assert judge.unigram_entropy([1, 1, 2, 2]) == pytest.approx(math.log(2))
    assert judge.mean_unigram_entropy([[5] * 8, [1, 2, 3, 4], []]) == pytest.approx(math.log(4) / 2)


# --------------------------------------------------------------------------------------------
# pass@k
# --------------------------------------------------------------------------------------------
def test_pass_at_k_estimator():
    assert passk.pass_at_k(10, 0, 1) == 0.0
    assert passk.pass_at_k(10, 10, 10) == 1.0
    assert passk.pass_at_k(10, 1, 1) == pytest.approx(0.1)
    assert passk.pass_at_k(10, 5, 2) == pytest.approx(1 - 10 / 45)
    assert passk.pass_at_k(5, 3, 3) == 1.0  # n - c < k
    for n, c, k in [(200, 10, 1), (200, 10, 10), (200, 10, 100), (20, 7, 5), (100, 1, 100)]:
        assert passk.pass_at_k(n, c, k) == pytest.approx(1 - math.comb(n - c, k) / math.comb(n, k))
    with pytest.raises(ValueError):
        passk.pass_at_k(5, 1, 10)


ADD = passk.Problem(
    name="toy_add",
    prompt="# add two numbers\ndef add(a, b)\n",
    tests="require 'test/unit'\nclass TestHumanEval < Test::Unit::TestCase\n  def test_add\n"
    "    candidate = method(:add)\n    assert_equal(3, candidate.call(1, 2))\n  end\nend\n",
    stop_tokens=("\nclass", "\ndef", "\n#", "\n\n"),
)


def test_truncate_and_build_program():
    completion = "\n  a + b\nend\n\nputs 'junk'"
    assert passk.truncate(completion, ADD.stop_tokens) == "\n  a + b\nend"
    assert passk.truncate("\n  1\nend", ADD.stop_tokens) == "\n  1\nend"
    assert passk.build_program(ADD, completion) == ADD.prompt + "\n  a + b\nend" + "\n" + ADD.tests
    assert passk.build_program(ADD, completion, cut=False) == ADD.prompt + completion + "\n" + ADD.tests


@needs_ruby
def test_runner_pass_fail_timeout_and_pass_at_k():
    problems = {
        "toy_add": ADD,
        "toy_sub": passk.Problem(
            "toy_sub", "def sub(a, b)\n", ADD.tests.replace("add", "sub").replace("3,", "-1,"), ADD.stop_tokens
        ),
    }
    completions = {
        "toy_add": ["\n  a + b\nend\n", "\n  a - b\nend\n", "\n  loop {}\nend\n", "\n  a +\n"],
        "toy_sub": ["\n  a - b\nend\n"] * 4,
    }
    started = time.monotonic()
    finished = []
    results = passk.evaluate(problems, completions, workers=4, timeout=2, on_result=finished.append)
    assert sorted(finished, key=lambda r: (r["name"], r["index"])) == sorted(
        results, key=lambda r: (r["name"], r["index"])
    )  # every result reported as it finished
    assert time.monotonic() - started < 20
    statuses = [r["status"] for r in results]
    assert statuses == ["OK", "Failure", "Timeout", "SyntaxError"] + ["OK"] * 4
    assert [(r["name"], r["index"]) for r in results][:2] == [("toy_add", 0), ("toy_add", 1)]
    assert results[0]["ran_tests"] and results[0]["exit_code"] == 0
    summary = passk.summarize(results, problems, ks=(1, 2, 10))
    assert summary["pass_at_k"] == {"pass@1": pytest.approx((0.25 + 1) / 2), "pass@2": pytest.approx((0.5 + 1) / 2)}
    assert summary["statuses"] == {"OK": 5, "Failure": 1, "Timeout": 1, "SyntaxError": 1}
    assert summary["problems_with_a_pass"] == 2 and summary["passes_without_test_summary"] == 0
    with pytest.raises(ValueError, match="not problems"):
        passk.evaluate(problems, {"nope": ["x"]})
    assert passk.evaluate(problems, {"nope": ["x"]}, skip_unknown=True, allow_partial=True) == []


@needs_ruby
def test_partial_coverage_fails_unless_allowed_and_reports_both_conventions():
    problems = {"toy_add": ADD, "toy_other": passk.Problem("toy_other", "def other\n", ADD.tests, ADD.stop_tokens)}
    completions = {"toy_add": ["\n  a + b\nend\n", "\n  a - b\nend\n"]}
    with pytest.raises(ValueError, match="cover 1 of 2"):
        passk.evaluate(problems, completions)
    results = passk.evaluate(problems, completions, allow_partial=True, timeout=5)
    summary = passk.summarize(results, problems, ks=(1, 2))
    assert summary["subset"] is True
    assert summary["pass_at_k"] == {"pass@1": 0.5, "pass@2": 1.0}  # MultiPL-E: over problems with completions
    assert summary["pass_at_k_missing_as_0"] == {"pass@1": 0.25, "pass@2": 0.5}  # over all problems


def test_a_broken_job_is_a_harness_error_not_an_abort(monkeypatch, tmp_path):
    def fake_run(program, timeout, ruby):
        if "boom" in program:
            raise OSError("no such ruby")
        return {
            "status": "OK",
            "passed": True,
            "exit_code": 0,
            "ran_tests": True,
            "seconds": 0.0,
            "stdout": "",
            "stderr": "",
        }

    monkeypatch.setattr(passk, "run_program", fake_run)
    results = passk.evaluate({"toy_add": ADD}, {"toy_add": ["\n  1\nend", "boom", "\n  2\nend"]})
    assert [r["status"] for r in results] == ["OK", "HarnessError", "OK"]
    assert "OSError: no such ruby" in results[1]["stderr"] and not results[1]["passed"]
    assert passk.summarize(results, {"toy_add": ADD}, ks=(1,))["statuses"] == {"OK": 2, "HarnessError": 1}
    # the command line writes the results file as programs finish
    problems_file = tmp_path / "p.jsonl"
    problems_file.write_text(json.dumps({"name": "toy_add", "prompt": ADD.prompt, "tests": ADD.tests}) + "\n")
    completions_file = tmp_path / "c.jsonl"
    completions_file.write_text(json.dumps({"name": "toy_add", "completions": ["x", "boom"]}) + "\n")
    out, lines = tmp_path / "r.jsonl", []
    original = passk.evaluate

    def spy(*args, on_result=None, **kwargs):
        def record(result):
            on_result(result)
            lines.append(len(out.read_text().splitlines()))  # already on disk when reported

        return original(*args, on_result=record, **kwargs)

    monkeypatch.setattr(passk, "evaluate", spy)
    cli(["passk", "--dataset", str(problems_file), "--completions", str(completions_file), "--results", str(out)])
    assert lines == [1, 2]
    assert sorted(json.loads(line)["status"] for line in out.read_text().splitlines()) == ["HarnessError", "OK"]


@pytest.mark.parametrize("ks", ["", "1,,10", "1,", "0,1", "-1", "a", "1.5", "²"])
def test_passk_refuses_bad_ks_before_loading_or_running(ks, monkeypatch, tmp_path):
    def must_not_run(*args, **kwargs):
        raise AssertionError("loaded or ran before --ks was checked")

    for name in ("load_problems", "load_completions", "evaluate"):
        monkeypatch.setattr(passk, name, must_not_run)
    with pytest.raises(SystemExit, match=r"ncm-train ruby-eval passk: --ks takes comma-separated positive integers"):
        cli(["passk", "--dataset", str(tmp_path / "missing.jsonl"), "--completions", str(tmp_path / "missing.jsonl"),
             "--ks", ks])


def test_passk_reads_good_ks(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(passk, "load_problems", lambda *args: {"toy_add": ADD})
    monkeypatch.setattr(passk, "load_completions", lambda *args: {"toy_add": ["a", "b"]})
    ok = {"status": "OK", "passed": True, "ran_tests": True}
    monkeypatch.setattr(passk, "evaluate", lambda *args, **kwargs: [{"name": "toy_add", **ok}] * 2)
    cli(["passk", "--dataset", "p.jsonl", "--completions", "c.jsonl", "--ks", " 1, 2"])
    assert json.loads(capsys.readouterr().out)["pass_at_k"] == {"pass@1": 1.0, "pass@2": 1.0}


def test_wait_unreaped_leaves_the_exited_child_to_be_reaped():
    done = subprocess.Popen(["/bin/sh", "-c", "exit 3"])
    assert passk.wait_unreaped(done.pid, 5)
    os.kill(done.pid, 0)  # still ours, a zombie: its pid (and so its group id) cannot be reused yet
    assert done.wait() == 3
    early = subprocess.Popen(["/bin/sh", "-c", "exit 0"])
    time.sleep(0.2)  # exited before the wait starts
    assert passk.wait_unreaped(early.pid, 5) and early.wait() == 0
    slow = subprocess.Popen(["sleep", "5"])
    started = time.monotonic()
    assert not passk.wait_unreaped(slow.pid, 0.2) and time.monotonic() - started < 2
    slow.kill()
    slow.wait()


def test_runner_kills_the_group_before_reaping_also_after_a_normal_exit(monkeypatch):
    """The group is killed while the program's pid is still unreaped: a reaped pid may already name another group."""
    killed, real_killpg = [], os.killpg

    def spy(pgid, sig):
        os.kill(pgid, 0)  # not reaped yet: raises ProcessLookupError once the pid is free
        killed.append(pgid)
        real_killpg(pgid, sig)

    monkeypatch.setattr(passk.os, "killpg", spy)
    result = passk.run_program("sleep 60 &\necho $!\n", timeout=10, ruby="/bin/sh")  # exits 0, leaves a child
    assert result["status"] == "OK" and result["exit_code"] == 0 and len(killed) == 1
    child = int(result["stdout"].split()[0])
    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail("the program's child survived")
    timeout = passk.run_program("sleep 60\n", timeout=0.5, ruby="/bin/sh")
    assert timeout["status"] == "Timeout" and timeout["exit_code"] is None and len(killed) == 2


@needs_ruby
def test_runner_kills_the_process_group_and_caps_output():
    program = 'pid = spawn("sleep", "60")\nputs pid\n$stdout.flush\nsleep\n'
    result = passk.run_program(program, timeout=1.5)
    assert result["status"] == "Timeout" and not result["passed"]
    child = int(result["stdout"].split()[0])
    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail("the program's child survived the timeout")
    flood = passk.run_program('loop { $stdout.write("x" * 65536) }\n', timeout=20)
    assert flood["status"] != "OK" and flood["seconds"] < 20  # stopped by the output file limit
    assert len(flood["stdout"]) <= passk.TAIL


def test_load_problems_and_completions(tmp_path):
    problems = tmp_path / "p.jsonl"
    problems.write_text(
        json.dumps({"name": "toy_add", "prompt": ADD.prompt, "tests": ADD.tests, "stop_tokens": list(ADD.stop_tokens)})
        + "\n"
    )
    assert passk.load_problems(problems) == {"toy_add": ADD}
    completions = tmp_path / "c.jsonl"
    completions.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {"name": "toy_add", "completions": ["a", "b"]},
                {"problem": "toy_add", "completion": "c"},
            ]
        )
        + "\n"
    )
    assert passk.load_completions(completions) == {"toy_add": ["a", "b", "c"]}


def test_jsonl_lines_end_at_newline_only(tmp_path):
    """A writer with ensure_ascii=False leaves U+2028, U+2029 and U+0085 raw inside strings: they are not line
    breaks, in completions (any of ~111k samples may hold one) or problems."""
    odd = "x\u2028y\u2029z\x85w"
    completions = tmp_path / "c.jsonl"
    rows = [{"name": "toy_add", "completions": [odd, "b"]}, {"name": "toy_add", "completion": "c"}]
    completions.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert passk.load_completions(completions) == {"toy_add": [odd, "b", "c"]}
    problems = tmp_path / "p.jsonl"
    row = {"name": "toy_add", "prompt": "# " + odd + "\n" + ADD.prompt, "tests": ADD.tests, "stop_tokens": []}
    problems.write_text(json.dumps(row, ensure_ascii=False) + "\r\n", encoding="utf-8")
    assert passk.load_problems(problems)["toy_add"].prompt == row["prompt"]


def test_load_real_multipl_e_when_present():
    data = REPO_ROOT / "data" / "multipl-e"
    if not (data / "humaneval-rb").is_dir():
        pytest.skip("no MultiPL-E data")
    assert len(passk.load_problems("humaneval-rb", data)) == 161
    assert len(passk.load_problems("mbpp-rb", data)) == 397


# --------------------------------------------------------------------------------------------
# command-line guards
# --------------------------------------------------------------------------------------------
def _toy_files(tmp_path, completions):
    problems_file = tmp_path / "p.jsonl"
    problems_file.write_text(json.dumps({"name": "toy_add", "prompt": ADD.prompt, "tests": ADD.tests}) + "\n")
    completions_file = tmp_path / "c.jsonl"
    completions_file.write_text(json.dumps({"name": "toy_add", "completions": completions}) + "\n")
    return problems_file, completions_file


def test_cli_passk_keeps_an_existing_results_file(tmp_path, monkeypatch):
    problems_file, completions_file = _toy_files(tmp_path, ["\n  a + b\nend\n"])
    results = tmp_path / "r.jsonl"
    results.write_text("earlier run\n")
    base = ["passk", "--dataset", str(problems_file), "--completions", str(completions_file), "--results", str(results)]
    with pytest.raises(SystemExit, match="exists"):
        cli(base)  # exists, no --force
    assert results.read_text() == "earlier run\n"
    # with --force, a run that evaluate refuses (partial coverage) still leaves the file alone
    other = passk.Problem("toy_other", "def other\n", ADD.tests, ())
    monkeypatch.setattr(passk, "load_problems", lambda *a: {"toy_add": ADD, "toy_other": other})
    with pytest.raises(SystemExit, match="cover 1 of 2"):
        cli([*base, "--force"])
    assert results.read_text() == "earlier run\n"


def test_evaluate_stops_on_interrupt_and_keeps_finished_results(monkeypatch):
    calls = []

    def fake_run(program, timeout, ruby):
        calls.append(program)
        time.sleep(0.01)
        return {
            "status": "OK",
            "passed": True,
            "exit_code": 0,
            "ran_tests": True,
            "seconds": 0.0,
            "stdout": "",
            "stderr": "",
        }

    monkeypatch.setattr(passk, "run_program", fake_run)
    written = []

    def on_result(result):
        written.append(result)
        if len(written) == 3:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        passk.evaluate({"toy_add": ADD}, {"toy_add": ["\n  1\nend"] * 200}, workers=2, on_result=on_result)
    assert len(written) == 3  # what finished before the interrupt was reported
    assert len(calls) < 200  # the queued jobs were cancelled


def test_load_completions_requires_a_list_of_strings(tmp_path):
    path = tmp_path / "c.jsonl"
    for bad in (
        {"name": "a", "completions": "def x"},
        {"name": "a", "completions": [1, 2]},
        {"name": "a", "completion": None},
    ):
        path.write_text(json.dumps(bad) + "\n")
        with pytest.raises(ValueError, match="list of strings"):
            passk.load_completions(path)


def test_cli_refuses_an_empty_samples_file(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n")
    for command in ("syntax", "judge-ppl", "texts"):
        extra = ["--out", str(tmp_path / "t.txt")] if command == "texts" else ["--reference-n", "0"]
        with pytest.raises(SystemExit, match=f"ncm-train ruby-eval {command}: no samples in"):
            cli([command, str(empty), *extra])
    assert not (tmp_path / "t.txt").exists()


def test_prompts_for_continue(tmp_path):
    problems_file, _ = _toy_files(tmp_path, [])
    out = tmp_path / "prompts.jsonl"
    cli(["prompts", "--dataset", str(problems_file), "--out", str(out)])
    [row] = [json.loads(line) for line in out.read_text().splitlines()]
    assert row == {"name": "toy_add", "prompt": ADD.prompt, "tests": ADD.tests, "stop_tokens": []}
    assert passk.load_problems(out) == {"toy_add": passk.Problem("toy_add", ADD.prompt, ADD.tests, ())}
    with pytest.raises(SystemExit, match="ncm-train ruby-eval prompts: .*exists"):
        cli(["prompts", "--dataset", str(problems_file), "--out", str(out)])
    with pytest.raises(SystemExit, match="ncm-train ruby-eval prompts: no parquet file"):
        cli(["prompts", "--dataset", str(tmp_path), "--out", str(tmp_path / "other.jsonl")])


def test_an_out_in_a_missing_directory_is_refused_before_any_work(monkeypatch, tmp_path):
    def must_not_run(*args, **kwargs):
        raise AssertionError("loaded or ran before --out was checked")

    for name in ("load_problems", "load_completions", "evaluate"):
        monkeypatch.setattr(passk, name, must_not_run)
    monkeypatch.setattr(samples, "read_samples", must_not_run)
    out = str(tmp_path / "missing" / "out.json")
    for command, argv in (("passk", ["--dataset", "p.jsonl", "--completions", "c.jsonl"]),
                          ("syntax", ["s.jsonl", "--reference-n", "0"]), ("texts", ["s.jsonl"]),
                          ("reference", []), ("prompts", ["--dataset", "p.jsonl"])):
        with pytest.raises(SystemExit, match=f"^ncm-train ruby-eval {command}: --out .*: no directory"):
            cli([command, *argv, "--out", out])


def test_an_out_that_is_a_directory_or_not_writable_is_refused_before_any_work(monkeypatch, tmp_path):
    def must_not_run(*args, **kwargs):
        raise AssertionError("loaded or ran before --out was checked")

    monkeypatch.setattr(passk, "load_problems", must_not_run)
    argv = ["passk", "--dataset", "p.jsonl", "--completions", "c.jsonl", "--out"]
    with pytest.raises(SystemExit, match=r"^ncm-train ruby-eval passk: --out .*: is a directory"):
        cli([*argv, str(tmp_path)])
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        if os.access(locked, os.W_OK):
            pytest.skip("running as a user that can write anywhere")
        with pytest.raises(SystemExit, match=r"^ncm-train ruby-eval passk: --out .*: not writable"):
            cli([*argv, str(locked / "out.json")])
    finally:
        locked.chmod(0o700)


def test_the_report_reaches_stdout_before_out_is_written(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(passk, "load_problems", lambda *args: {"toy_add": ADD})
    monkeypatch.setattr(passk, "load_completions", lambda *args: {"toy_add": ["a"]})
    ok = {"status": "OK", "passed": True, "ran_tests": True}
    monkeypatch.setattr(passk, "evaluate", lambda *args, **kwargs: [{"name": "toy_add", **ok}])
    monkeypatch.setattr(cli_module, "_check_out", lambda *args: None)  # a write that fails only at the end
    out = tmp_path / "summary.json"
    out.mkdir()
    with pytest.raises(OSError):
        cli(["passk", "--dataset", "p.jsonl", "--completions", "c.jsonl", "--ks", "1", "--out", str(out)])
    assert json.loads(capsys.readouterr().out)["pass_at_k"] == {"pass@1": 1.0}
