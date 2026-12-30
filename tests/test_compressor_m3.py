"""Chunk 6: the compressor at 32k. Windows from the packed output, training on them, and the gate (whole-file
reconstruction scored on text, comparable across tokenizers). All data here is synthetic."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
from omegaconf import OmegaConf

from conftest import EOS, PAD, VOCAB, WINDOW, tokenizer_config
from ncm_train.compressor_gate import (
    CHAR_ERROR_RATIO,
    GateFile,
    build_layout,
    files_sha256,
    gate_verdict,
    levenshtein,
    mcnemar_exact,
    read_files,
    run_gate,
    score_file,
    summarize,
)
from ncm_train.config import finalize_config, load_config
from ncm_train.m3data.packed import PackedError, PackedPass, PackedWriter
from ncm_train.m3data.packer import PackedSequence
from ncm_train.packed_windows import PackedWindows, check_packed_lists, open_packed_windows

SEQ = 64  # packed sequence length in these tests (4 windows of 16)


# --- packed passes ----------------------------------------------------------------------------------
def write_pass(directory, sequences: int, part_sequences: int, seed: int, split="train", stream="code", index=0,
               passes=1, fingerprint="test", format_version=3) -> list[np.ndarray]:
    """A packed pass folder of random docs (tokens 2..VOCAB-1, EOS between docs) with its manifest."""
    rng = np.random.default_rng(seed)
    writer = PackedWriter(directory, SEQ, part_sequences, fingerprint)
    out = []
    for _ in range(sequences):
        tokens = rng.integers(2, VOCAB, size=SEQ).astype(np.uint16)
        cuts = sorted(rng.choice(np.arange(1, SEQ), size=2, replace=False).tolist())
        tokens[cuts] = EOS
        starts = [0, cuts[0] + 1, cuts[1] + 1]
        docs = [len(out) * 3 + k for k in range(3)]
        writer.add(PackedSequence(tokens, EOS, starts, docs, [EOS, EOS, EOS]))
        out.append(tokens)
    parts = writer.close()
    manifest = {"split": split, "stream": stream, "pass": index, "passes": passes, "fingerprint": fingerprint,
                "format_version": format_version, "seq_len": SEQ, "dtype": "uint16", "sequences": sequences,
                "parts": parts}
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return out


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    root = tmp_path_factory.mktemp("packed")
    train = [root / "train/code/pass-0", root / "train/code/pass-1"]
    sequences = write_pass(train[0], 40, 8, seed=1, passes=2) + write_pass(train[1], 24, 8, seed=2, index=1,
                                                                           passes=2)
    valid = root / "validation/code/pass-0"
    write_pass(valid, 6, 4, seed=3, split="validation")
    return {"root": root, "train": train, "valid": [valid], "sequences": sequences}


def test_windows_lie_inside_one_sequence_at_any_offset(packed):
    windows = PackedWindows(packed["train"], WINDOW, buffer_parts=2, updates_per_part=3)
    assert len(windows) == 64 * (SEQ - WINDOW + 1)
    indices = windows.sample_indices(7, 5, 0, 400)
    got = windows.get(indices)
    sequence, offset = np.divmod(indices, SEQ - WINDOW + 1)
    for row, s, o in zip(got, sequence, offset, strict=True):
        assert np.array_equal(row, packed["sequences"][s][o : o + WINDOW].astype(np.int64))
    assert set(offset.tolist()) - set(range(0, SEQ, WINDOW))  # not only the aligned offsets


def test_sampling_is_stateless_and_draws_from_the_sliding_buffer(packed):
    windows = PackedWindows(packed["train"], WINDOW, buffer_parts=2, updates_per_part=3)
    again = PackedWindows(packed["train"], WINDOW, buffer_parts=2, updates_per_part=3)
    assert np.array_equal(windows.sample(7, 4, 1, 32), again.sample(7, 4, 1, 32))
    assert not np.array_equal(windows.sample(7, 4, 0, 32), windows.sample(7, 4, 1, 32))
    for step in range(0, 40):
        parts = set(windows.buffer(7, step).tolist())
        assert len(parts) == 2
        sequences = windows.sample_indices(7, step, 0, 64) // (SEQ - WINDOW + 1)
        slots = set((np.searchsorted(windows.part_firsts, sequences, side="right") - 1).tolist())
        assert slots <= parts
    assert np.array_equal(windows.buffer(7, 0), windows.buffer(7, 2))  # 3 updates per part
    assert windows.buffer(7, 3)[0] == windows.buffer(7, 0)[1]  # the buffer slides one part
    walk = [int(windows.buffer(7, 3 * k)[0]) for k in range(len(windows.parts))]
    assert sorted(walk) == list(range(len(windows.parts)))  # one epoch visits every part once
    assert len(windows._cache) <= 3


def test_evaluation_takes_aligned_windows_of_spread_sequences(packed):
    windows = PackedWindows(packed["valid"], WINDOW)
    everything = windows.evaluation_indices(0)
    assert len(everything) == 6 * (SEQ // WINDOW)
    assert set((everything % (SEQ - WINDOW + 1)).tolist()) == set(range(0, SEQ, WINDOW))
    some = windows.evaluation_indices(8)
    assert len(some) == 8
    assert sorted(set((some // (SEQ - WINDOW + 1)).tolist())) == [0, 5]  # first and last sequence
    batches = list(windows.in_order(5, 8))
    assert [len(b) for b in batches] == [5, 3]


def test_a_partial_set_of_passes_is_refused(packed):
    with pytest.raises(Exception, match="complete set"):
        PackedWindows(packed["train"][1:], WINDOW, buffer_parts=1).buffer(7, 0)


def test_only_packed_format_3_is_read(packed, tmp_path):
    write_pass(tmp_path / "old", 2, 2, seed=5, format_version=2)
    with pytest.raises(PackedError, match="packed format 2"):
        PackedWindows([tmp_path / "old"], WINDOW)
    # a format-3 manifest from before format_version was recorded: told by its layout text
    write_pass(tmp_path / "v3", 2, 2, seed=5)
    manifest = json.loads((tmp_path / "v3/manifest.json").read_text())
    del manifest["format_version"]
    manifest["format"] = {"layout": "... every doc sees exactly one EOS first"}
    (tmp_path / "v3/manifest.json").write_text(json.dumps(manifest))
    assert len(PackedWindows([tmp_path / "v3"], WINDOW)) > 0
    del manifest["format"]
    (tmp_path / "v3/manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(PackedError, match="packed format None"):
        PackedWindows([tmp_path / "v3"], WINDOW)


def test_train_and_valid_lists_are_checked(packed, tmp_path):
    train, valid = packed["train"], packed["valid"]
    check_packed_lists(train, valid)
    with pytest.raises(PackedError, match="not a train pass"):
        check_packed_lists([*train, *valid], [])
    with pytest.raises(PackedError, match="is a train pass"):
        check_packed_lists(train, [train[0]])
    with pytest.raises(PackedError, match="lists a pass twice"):
        check_packed_lists([train[0], train[0], train[1]], valid)
    test_pass = tmp_path / "test/code/pass-0"
    write_pass(test_pass, 2, 2, seed=9, split="test")
    check_packed_lists(train, [*valid, test_pass])
    with pytest.raises(PackedError, match="lists a pass twice"):
        check_packed_lists(train, [valid[0], valid[0].parent / "pass-0"])  # the same pass by two spellings
    config = OmegaConf.create({"train": [str(d) for d in train], "valid": [str(train[0])], "buffer_parts": 2,
                               "updates_per_part": 2, "verify": True})
    with pytest.raises(PackedError):
        open_packed_windows(config, "train", WINDOW)


# --- config -------------------------------------------------------------------------------------------
def packed_config(dataset, run_dir, packed, **train):
    config = OmegaConf.to_container(tokenizer_config(dataset, run_dir, **train))
    config["data"].update(train_bin=None, valid_bin=None,
                          packed={"train": [str(d) for d in packed["train"]],
                                  "valid": [str(d) for d in packed["valid"]], "buffer_parts": 2,
                                  "updates_per_part": 2})
    config["data"].pop("train_offsets", None)
    return finalize_config(config)


def test_packed_config_fills_defaults_and_refuses_mixups(dataset, packed, tmp_path):
    config = packed_config(dataset, tmp_path, packed)
    assert config.data.packed.verify is True
    raw = OmegaConf.to_container(config)
    for change, message in [
        ({"train_bin": "x.bin"}, "must be null with data.packed"),
        ({"packed": {**raw["data"]["packed"], "train": []}}, "non-empty list"),
        ({"packed": {**raw["data"]["packed"], "shuffle": 1}}, "Unknown keys in data.packed"),
        ({"packed": {**raw["data"]["packed"], "buffer_parts": 0}}, "buffer_parts"),
        ({"packed": None, "train_bin": None}, "data.train_bin must be a file path"),
    ]:
        bad = json.loads(json.dumps(raw))
        bad["data"].update(change)
        with pytest.raises(ValueError, match=message):
            finalize_config(bad)


def test_m3_configs_load_and_differ_from_m2_only_in_vocab_and_windows():
    m2, m3 = load_config("configs/ruby/compressor.yaml"), load_config("configs/m3/compressor_m3.yaml")
    assert m3.vqvae.in_vocab_size == 32768 and m2.vqvae.in_vocab_size == 8192
    assert OmegaConf.to_container(m3.vqvae) == {**OmegaConf.to_container(m2.vqvae), "in_vocab_size": 32768}
    assert OmegaConf.to_container(m3.train) == OmegaConf.to_container(m2.train)
    assert m3.data.packed.train and m3.data.train_bin is None
    tiny = load_config("configs/m3/compressor_m3_tiny.yaml")
    assert OmegaConf.to_container(tiny.vqvae) == OmegaConf.to_container(m3.vqvae)


# --- the gate's pieces --------------------------------------------------------------------------------
def brute_levenshtein(a, b) -> int:
    rows = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(rows[j] + 1, new[j - 1] + 1, rows[j - 1] + (x != y)))
        rows = new
    return rows[-1]


def test_levenshtein_matches_the_textbook_recurrence():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = rng.integers(0, 4, size=int(rng.integers(0, 12)))
        b = rng.integers(0, 4, size=int(rng.integers(0, 12)))
        assert levenshtein(a, b) == brute_levenshtein(a.tolist(), b.tolist())


def test_layouts_cut_windows_as_training_did():
    files = [np.arange(2, 7), np.arange(10, 30)]
    pad = build_layout(files, "file-pad", 8, EOS, PAD)
    assert pad.spans == [(0, 5), (8, 28)]
    assert pad.stream[:8].tolist() == [2, 3, 4, 5, 6, EOS, PAD, PAD]  # each file starts a window, padded
    assert len(pad.stream) == 32 and pad.content.sum() == 25
    packed_layout = build_layout(files, "packed", 8, EOS, PAD, headers=[np.asarray([40, 41]), None])
    assert packed_layout.stream[:9].tolist() == [EOS, 40, 41, 2, 3, 4, 5, 6, EOS]
    assert packed_layout.spans == [(3, 8), (10, 30)]  # second file: its own repo, EOS, no header
    assert len(packed_layout.stream) == 32 and packed_layout.stream[-1] == EOS  # the tail filled with EOS


def test_the_packed_layout_is_the_packers_per_repo():
    from ncm_train.m3data.packer import RepoFile, layout_repo, rerank

    tokens = [np.asarray([10, 11]), np.asarray([20]), np.asarray([30, 31, 32]), np.asarray([40])]
    paths = ["spec/a_spec.rb", "Gemfile", "lib/x.rb", "README.md"]
    groups = ["r/a", "r/a", "r/b", "r/a"]
    headers = [np.asarray([90 + i]) for i in range(4)]
    built = build_layout(tokens, "packed", 4, EOS, PAD, headers=headers, groups=groups, paths=paths)
    expected = []
    for members in ([0, 1, 3], [2]):  # repos in order of first appearance
        files = rerank([RepoFile("ruby", 0, i, paths[i], "", tokens[i].astype(np.uint16)) for i in members])
        expected += layout_repo(files, EOS, lambda f: headers[f.stream_index].astype(np.uint16)).tokens.tolist()
    assert built.stream[: len(expected)].tolist() == expected
    # Gemfile first, the spec last; EOS EOS between the repos
    assert expected[:3] == [EOS, 91, 20] and expected[-7:-5] == [EOS, EOS]
    for i, (start, end) in enumerate(built.spans):
        assert built.stream[start:end].tolist() == tokens[i].tolist()
        assert built.stream[start - 1] == headers[i][0] and built.stream[end] == EOS


def text_decoder(vocab):
    return lambda ids: b"".join(vocab[int(i)] for i in ids)


def test_scores_are_window_by_window_on_bytes_and_characters():
    vocab = {0: b"", 1: b"", 2: b"a", 3: b"bc", 4: "\u00e9".encode(), 5: b"\xc3", 6: b"\xa9", 7: b"xyz", 8: b"ab",
             9: b"c"}
    decode = text_decoder(vocab)
    original = np.asarray([2, 3, 4, 2, 3, 2])
    same = score_file(original, original.copy(), 0, 4, decode)
    assert same["byte_edits"] == same["char_edits"] == same["token_errors"] == 0 and same["exact"]
    assert same["bytes"] == 9 and same["chars"] == 8
    wrong = original.copy()
    wrong[1] = 7  # "bc" -> "xyz" in the first window: 2 substitutions + 1 insertion
    scored = score_file(original, wrong, 0, 4, decode)
    assert (scored["byte_edits"], scored["char_edits"], scored["token_errors"], scored["exact"]) == (3, 3, 1, False)
    # é as two byte tokens split by a window boundary: the windows are merged for the characters
    split = np.asarray([2, 5, 6, 2])
    s = score_file(split, split.copy(), 1, 2, decode)
    assert s["chars"] == 3 and s["char_edits"] == 0 and s["bytes"] == 4
    broken = score_file(split, np.asarray([2, 5, 2, 2]), 1, 2, decode)  # the second byte of é lost
    assert broken["byte_edits"] == 1 and broken["char_edits"] == 2  # é -> U+FFFD a: 1 substitution, 1 insertion
    # another tokenization of the same bytes is a token error, not a text error
    respelled = score_file(np.asarray([2, 4]), np.asarray([2, 5]), 0, 4, decode)
    assert respelled["token_errors"] == 1 and respelled["byte_edits"] == 1
    same_bytes = score_file(np.asarray([2, 3]), np.asarray([8, 9]), 0, 4, decode)  # a|bc vs ab|c
    assert same_bytes["token_errors"] == 2 and same_bytes["byte_edits"] == 0 and same_bytes["exact"]


def side(layout: str, recon: list[int], char_edits: list[int], headers=True, original=None, **pins) -> dict:
    """A gate summary of 4 files of 1,000 characters each, from per-file results."""
    original = original or [1, 1, 1, 0]
    records = [{"tokens": 300, "token_errors": e, "bytes": 1000, "byte_edits": e, "chars": 1000, "char_edits": e,
                "exact": e == 0, "original_parses": bool(o), "reconstructed_parses": bool(r)}
               for e, o, r in zip(char_edits, original, recon, strict=True)]
    from ncm_train.compressor_gate import per_file_vectors

    out = summarize(records)
    out.update(layout=layout, headers=headers if layout == "packed" else False, files_sha256="x",
               ruby_version="4.0.0", prism_version="2.3.0", per_file=per_file_vectors(records))
    out.update(pins)
    return out


def test_the_verdict_marks_parse_as_binding_and_the_char_error_as_relative():
    m2 = side("file-pad", [1, 1, 0, 0], [0, 2, 4, 4])  # parse 50 %, char error 10 / 4000
    ok = gate_verdict(side("packed", [1, 1, 0, 0], [0, 2, 4, 5]), m2)  # 11 / 4000 = 1.1 x
    assert ok["pass"] and ok["binding"] == "reconstructed_parse_rate"
    assert ok["char_error_rate"]["need"] == pytest.approx(10 / 4000 * CHAR_ERROR_RATIO)
    assert ok["mcnemar_parse"] == {"only_m3_parses": 0, "only_m2_parses": 0, "p_two_sided": 1.0}
    assert len(ok["bootstrap"]["reconstructed_parse_diff_95"]) == 2
    chars = gate_verdict(side("packed", [1, 1, 0, 0], [0, 2, 4, 6]), m2)  # 12 / 4000 = 1.2 x
    assert not chars["pass"] and not chars["char_error_rate"]["pass"] and chars["reconstructed_parse_rate"]["pass"]
    parse = gate_verdict(side("packed", [1, 0, 0, 0], [0, 2, 4, 4]), m2)  # parse 25 %
    assert not parse["pass"] and not parse["reconstructed_parse_rate"]["pass"]
    assert parse["mcnemar_parse"]["only_m2_parses"] == 1


def test_the_verdict_refuses_comparisons_that_are_not_pinned():
    m2 = side("file-pad", [1, 1, 0, 0], [0, 2, 4, 4])
    good = side("packed", [1, 1, 0, 0], [0, 2, 4, 4])
    for candidate, baseline, message in [
        ({**good, "files_sha256": "y"}, m2, "different file sets"),
        ({**good, "prism_version": "2.4.0"}, m2, "prism_version differs"),
        ({**good, "ruby_version": "3.4.1"}, m2, "ruby_version differs"),
        (side("packed", [1, 1, 0, 0], [0, 2, 4, 4], original=[1, 1, 0, 0]), m2, "original_parse_sha256 differs"),
        (side("packed", [1, 1, 0, 0], [0, 2, 4, 4], headers=False), m2, "packed with path headers"),
        (side("file-pad", [1, 1, 0, 0], [0, 2, 4, 4]), m2, "packed with path headers"),
        (good, side("packed", [1, 1, 0, 0], [0, 2, 4, 4]), "baseline must use layout file-pad"),
        ({k: v for k, v in good.items() if k != "reconstructed_parse_rate"}, m2, "without the Prism parse"),
        ({k: v for k, v in good.items() if k != "per_file"}, m2, "older gate"),
    ]:
        with pytest.raises(ValueError, match=message):
            gate_verdict(candidate, baseline)


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 5) == pytest.approx(2 / 32)
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(2, 8) == pytest.approx(2 * (1 + 10 + 45) / 1024)


def test_files_sha256_covers_ids_repos_paths_and_texts():
    base = [GateFile("a", "x.rb", "1", "r/a")]
    assert files_sha256(base) != files_sha256([GateFile("a", "y.rb", "1", "r/a")])
    assert files_sha256(base) != files_sha256([GateFile("a", "x.rb", "1", "r/b")])
    assert files_sha256(base) != files_sha256([GateFile("a", "x.rb", "2", "r/a")])
    assert files_sha256(base) == files_sha256([GateFile("a", "x.rb", "1", "r/a")])


def test_summary_sums_over_files():
    records = [{"tokens": 10, "token_errors": 1, "bytes": 30, "byte_edits": 3, "chars": 30, "char_edits": 3,
                "exact": False, "original_parses": True, "reconstructed_parses": False},
               {"tokens": 10, "token_errors": 0, "bytes": 70, "byte_edits": 0, "chars": 70, "char_edits": 0,
                "exact": True, "original_parses": False, "reconstructed_parses": False}]
    s = summarize(records)
    assert s["byte_accuracy"] == pytest.approx(0.97) and s["mean_file_byte_accuracy"] == pytest.approx(0.95)
    assert s["exact_file_rate"] == 0.5 and s["original_parse_rate"] == 0.5 and s["parse_kept_rate"] == 0.0
    assert s["original_parse_rate_by_bytes"] == pytest.approx(0.3)  # 30 of 100 bytes parse
    assert s["char_error_rate"] == pytest.approx(0.03)


def test_size_buckets_report_by_kib():
    def rec(size, parses):
        return {"tokens": 1, "token_errors": 0, "bytes": size, "byte_edits": 0, "chars": size, "char_edits": 0,
                "exact": True, "original_parses": True, "reconstructed_parses": parses}

    rows = summarize([rec(1023, True), rec(1024, False), rec(16 * 1024, True)])["size_buckets"]
    assert [(r["size"], r["files"]) for r in rows] == [("< 1 KiB", 1), ("1-4 KiB", 1), ("4-16 KiB", 0),
                                                        (">= 16 KiB", 1)]
    assert rows[1]["reconstructed_parse_rate"] == 0.0 and rows[3]["reconstructed_parse_rate"] == 1.0


# --- end to end: train on packed windows, export, gate --------------------------------------------------
def gate_texts(rng, count: int) -> list[GateFile]:
    alphabet = [chr(i + 30) for i in range(2, VOCAB)]  # conftest's tiny BPE: id i is the byte i + 30
    return [GateFile(f"f{k}", f"lib/f{k}.rb", "".join(rng.choice(alphabet, size=int(rng.integers(5, 60)))))
            for k in range(count)]


def test_tokenizer_trains_on_packed_windows_and_the_gate_scores_its_export(dataset, packed, tmp_path):
    from ncm_train.cli import main
    from ncm_train.export import export_tokenizer
    from ncm_train.tokenizer_trainer import TokenizerTrainer

    config = packed_config(dataset, tmp_path / "run", packed, max_steps=4)
    config.eval.every_steps = 2
    trainer = TokenizerTrainer(config)
    assert isinstance(trainer.train_windows, PackedWindows)
    summary = trainer.fit()
    assert summary["step"] == 4
    evals = [json.loads(line) for line in (tmp_path / "run/metrics.jsonl").read_text().splitlines()
             if '"valid_accuracy"' in line]
    assert evals and evals[-1]["valid_windows"] == 6 * (SEQ // WINDOW)
    export = export_tokenizer(tmp_path / "run", tmp_path / "export").parent

    files = gate_texts(np.random.default_rng(0), 12)
    path = tmp_path / "files.jsonl"
    path.write_text("".join(json.dumps({"id": f.id, "path": f.path, "text": f.text, "repo_id": f"r/{i % 3}"}) + "\n"
                            for i, f in enumerate(files)))
    assert [f.text for f in read_files(path)] == [f.text for f in files]
    for layout in ("file-pad", "packed"):
        # the tiny BPE has no newline: no path headers
        result, records = run_gate(export, files, layout, headers=False, device="cpu", parse=False,
                                   log=lambda *_: None)
        assert result["files"] == 12 and result["files_sha256"] == files_sha256(files)
        assert result["tokens"] == sum(len(f.text) for f in files)  # one token per character in the tiny BPE
        assert 0.0 <= result["char_accuracy"] <= 1.0 and len(result["token_accuracy_by_level"]) == 4
        assert len(records) == 12 and "text" not in records[0]
    out, per_file = tmp_path / "gate.json", tmp_path / "per_file.jsonl"
    main(["compressor-gate", "--export", str(export), "--files", str(path), "--layout", "packed", "--no-parse",
          "--no-headers", "--device", "cpu", "--out", str(out), "--per-file", str(per_file)])
    first = json.loads(out.read_text())
    assert first["export"] == "export" and str(tmp_path) not in out.read_text()  # no absolute paths
    assert len(first["per_file"]["chars"]) == 12
    main(["compressor-gate", "--export", str(export), "--files", str(path), "--layout", "packed", "--no-parse",
          "--no-headers", "--device", "cpu", "--out", str(tmp_path / "again.json")])
    again = json.loads((tmp_path / "again.json").read_text())
    assert again["char_accuracy"] == first["char_accuracy"]  # deterministic
    with pytest.raises(SystemExit, match="without the Prism parse"):
        main(["compressor-gate", "--export", str(export), "--files", str(path), "--layout", "packed", "--no-parse",
              "--no-headers", "--device", "cpu", "--baseline", str(out)])
    assert len(per_file.read_text().splitlines()) == 12


@pytest.mark.skipif(shutil.which("ruby") is None, reason="needs Ruby >= 3.4 (Prism)")
def test_the_gate_parses_originals_and_reconstructions(trained_tokenizer):
    # the tiny BPE holds the bytes 32..93 only: no lower case, no newline
    files = [GateFile("ok", "A.RB", "A = [1, 2]"), GateFile("bad", "B.RB", "B = (")]
    result, records = run_gate(trained_tokenizer["export_dir"], files, "file-pad", device="cpu",
                               log=lambda *_: None)
    assert [r["original_parses"] for r in records] == [True, False]
    assert result["original_parse_rate"] == 0.5
    assert 0.0 <= result["reconstructed_parse_rate"] <= 1.0


def test_texts_the_bpe_cannot_encode_are_refused(trained_tokenizer):
    with pytest.raises(ValueError, match="special-token text"):
        run_gate(trained_tokenizer["export_dir"], [GateFile("x", "X", "A<|pad|>B")], "file-pad", device="cpu",
                 parse=False, log=lambda *_: None)
    with pytest.raises(ValueError, match="no token for the bytes"):
        run_gate(trained_tokenizer["export_dir"], [GateFile("x", "X", "lower case")], "file-pad", device="cpu",
                 parse=False, log=lambda *_: None)


def test_packed_pass_reader_still_agrees(packed):
    p = PackedPass(packed["train"][0])
    assert np.array_equal(p.sequence(3).tokens, packed["sequences"][3])
