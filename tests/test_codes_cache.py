"""Pre-encoded codes (`ncm-train encode-codes`, `data.codes_dir`): a generator run with the cache must
be the run without it, bit for bit, and a cache that does not belong to the run must be refused."""

import json
import os
import shutil

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from test_resume import Interrupted, interrupt_after

from conftest import CODEBOOK, LEVELS, generator_config, tokenizer_config
from ncm_train.cli import main
from ncm_train.codes_cache import codes_dtype, encode_for_config, open_codes, paths
from ncm_train.config import finalize_config
from ncm_train.generator_trainer import GeneratorTrainer, level0_unigram
from ncm_train.upstream import encode_codes


def records(run_dir, event):
    lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    return [r for r in map(json.loads, lines) if r["event"] == event]


def config_for(dataset, trained_tokenizer, run_dir, codes_dir=None, **train):
    config = generator_config(dataset, run_dir, trained_tokenizer["path"], **train)
    config.eval.every_steps = 3
    config.data.codes_dir = None if codes_dir is None else str(codes_dir)
    return config


@pytest.fixture(scope="module")
def codes(dataset, trained_tokenizer, tmp_path_factory):
    """Train and valid codes of the test generator's windows, made once."""
    out = tmp_path_factory.mktemp("codes")
    config = config_for(dataset, trained_tokenizer, out / "unused-run")
    encode_for_config(config, ("train", "valid"), out=out, device="cpu")
    return out


def test_the_cache_holds_the_codes_the_tokenizer_gives_in_training_sized_batches(
        dataset, trained_tokenizer, codes, tmp_path):
    trainer = GeneratorTrainer(config_for(dataset, trained_tokenizer, tmp_path, codes))
    for split, windows, cache in (("train", trainer.train_windows, trainer.train_codes),
                                  ("valid", trainer.valid_windows, trainer.valid_codes)):
        assert cache.array.dtype == np.uint8  # 32 codes per codebook
        assert cache.array.shape == (len(windows), sum(LEVELS))
        for start in range(0, len(windows), 8):
            indices = np.arange(start, min(start + 8, len(windows)))
            fresh = encode_codes(trainer.vqvae, torch.from_numpy(windows.get(indices)))
            assert torch.equal(torch.from_numpy(cache.get(indices)), fresh), (split, start)
        header = json.loads(paths(codes, split)["header"].read_text())
        assert header["complete"] and header["split"] == split
        assert header["tokenizer_fingerprint"] == trainer.tokenizer_fingerprint
        assert header["level_lengths"] == LEVELS and header["codebook_sizes"] == [CODEBOOK] * len(LEVELS)
        assert header["window"]["count"] == len(windows) and header["window"]["mode"] == "story_start"
        assert header["data"]["size"] == os.path.getsize(dataset["data"][f"{split}_bin"])
        assert len(header["data"]["sha256"]) == 64
        assert not paths(codes, split)["partial"].exists()


def test_training_with_the_cache_is_the_training_without_it(dataset, trained_tokenizer, codes, tmp_path):
    plain = GeneratorTrainer(config_for(dataset, trained_tokenizer, tmp_path / "plain"))
    cached = GeneratorTrainer(config_for(dataset, trained_tokenizer, tmp_path / "cached", codes))
    assert plain.train_codes is None and cached.train_codes is not None and cached.valid_codes is not None
    assert torch.equal(plain.unigram, cached.unigram)
    encoded = []
    cached.vqvae.encode = lambda *a, **k: encoded.append(1) or pytest.fail("the cached run encoded windows")
    plain.fit()
    cached.fit()
    assert not encoded
    for event in ("train", "eval"):
        a, b = records(tmp_path / "plain", event), records(tmp_path / "cached", event)
        assert len(a) == len(b) > 0
        for x, y in zip(a, b, strict=True):
            for key in ("loss", "cross_entropy", "cross_entropy_by_level", "grad_norm",
                        "valid_cross_entropy", "valid_cross_entropy_by_level", "valid_windows"):
                assert x.get(key) == y.get(key), (event, x["step"], key)
    for name, tensor in plain.model.state_dict().items():
        assert torch.equal(tensor, cached.model.state_dict()[name]), name


def test_the_unigram_from_the_cache_is_the_encoded_one(dataset, trained_tokenizer, codes, tmp_path):
    trainer = GeneratorTrainer(config_for(dataset, trained_tokenizer, tmp_path, codes))
    for count in (1, 100, 300):
        assert torch.equal(
            level0_unigram(trainer.vqvae, trainer.train_windows, count, seed=3, batch_size=64),
            level0_unigram(trainer.vqvae, trainer.train_windows, count, seed=3, batch_size=64,
                           codes=trainer.train_codes))


def test_a_cached_run_resumes_into_the_uninterrupted_run_without_cache(dataset, trained_tokenizer, codes, tmp_path):
    straight = GeneratorTrainer(config_for(dataset, trained_tokenizer, tmp_path / "straight"))
    straight.fit()
    first = GeneratorTrainer(config_for(dataset, trained_tokenizer, tmp_path / "resumed", codes))
    interrupt_after(first, 3)
    with pytest.raises(Interrupted):
        first.fit()
    resumed = GeneratorTrainer(config_for(dataset, trained_tokenizer, tmp_path / "resumed", codes), resume=True)
    assert resumed.step == 3 and resumed.fit()["step"] == 6
    for name, tensor in straight.model.state_dict().items():
        assert torch.equal(tensor, resumed.model.state_dict()[name]), name
    a = {r["step"]: r["loss"] for r in records(tmp_path / "straight", "train")}
    b = {r["step"]: r["loss"] for r in records(tmp_path / "resumed", "train")}
    assert all(a[step] == b[step] for step in (4, 5, 6))
    assert torch.equal(straight.unigram, resumed.unigram)


def test_without_validation_codes_evaluation_encodes_as_before(dataset, trained_tokenizer, codes, tmp_path, capsys):
    only_train = tmp_path / "codes"
    only_train.mkdir()
    for name in ("array", "header"):
        shutil.copy(paths(codes, "train")[name], paths(only_train, "train")[name])
    trainer = GeneratorTrainer(config_for(dataset, trained_tokenizer, tmp_path / "run", only_train))
    assert trainer.train_codes is not None and trainer.valid_codes is None
    assert "no validation codes there, evaluation encodes its windows" in capsys.readouterr().out
    plain = GeneratorTrainer(config_for(dataset, trained_tokenizer, tmp_path / "plain"))
    assert trainer.evaluate() == plain.evaluate()


def test_a_cache_for_another_tokenizer_window_set_or_token_file_is_refused(
        dataset, trained_tokenizer, codes, tmp_path):
    changed = tmp_path / "other-tokenizer"
    shutil.copytree(codes, changed)
    header = json.loads(paths(changed, "train")["header"].read_text())
    header["tokenizer_fingerprint"] = "0" * 64
    paths(changed, "train")["header"].write_text(json.dumps(header))
    with pytest.raises(ValueError, match="differ in: tokenizer fingerprint"):
        GeneratorTrainer(config_for(dataset, trained_tokenizer, tmp_path / "a", changed))

    other_windows = config_for(dataset, trained_tokenizer, tmp_path / "b", codes)
    other_windows.data.window.short_stories = "continue"
    with pytest.raises(ValueError, match="window short_stories .*'skip'.*'continue'.*window count"):
        GeneratorTrainer(other_windows)

    with pytest.raises(FileNotFoundError, match="No train codes in .*encode-codes"):
        GeneratorTrainer(config_for(dataset, trained_tokenizer, tmp_path / "c", tmp_path / "empty"))


def test_a_changed_token_file_of_the_same_size_is_refused(dataset, trained_tokenizer, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(dataset["root"], data)
    config = config_for(dataset, trained_tokenizer, tmp_path / "run", tmp_path / "codes")
    config.data.train_bin = str(data / "train.bin")
    encode_for_config(config, ("train",), device="cpu")
    tokens = np.fromfile(data / "train.bin", dtype=np.uint16)
    tokens[5] = 2 if tokens[5] != 2 else 3  # same size, same story ends, other text
    tokens.tofile(data / "train.bin")
    os.utime(data / "train.bin", ns=(1, 1))
    with pytest.raises(ValueError, match="token file content"):
        GeneratorTrainer(config)


def test_an_interrupted_encode_continues_and_a_finished_one_is_not_redone(
        dataset, trained_tokenizer, codes, tmp_path, capsys):
    config = config_for(dataset, trained_tokenizer, tmp_path / "run", tmp_path / "codes")
    stopped = encode_for_config(config, ("train",), device="cpu", limit=50)
    assert stopped[0]["status"] == "stopped at limit" and stopped[0]["windows"] == 50
    assert json.loads(paths(tmp_path / "codes", "train")["partial"].read_text())["done"] == 50
    assert not paths(tmp_path / "codes", "train")["header"].exists()
    with pytest.raises(ValueError, match="not finished \\(50 of"):
        GeneratorTrainer(config)

    finished = encode_for_config(config, ("train",), device="cpu")
    assert finished[0]["status"] == "done" and "continuing at window 50" in capsys.readouterr().out
    assert np.array_equal(np.load(paths(tmp_path / "codes", "train")["array"]), np.load(paths(codes, "train")["array"]))
    assert encode_for_config(config, ("train",), device="cpu")[0]["status"] == "already done"


def test_encode_codes_from_the_command_line_and_its_refusals(dataset, trained_tokenizer, codes, tmp_path, capsys):
    config = config_for(dataset, trained_tokenizer, tmp_path / "run")
    path = tmp_path / "generator.yaml"
    OmegaConf.save(config, path)
    out = tmp_path / "codes"
    main(["encode-codes", "--config", str(path), "--split", "valid", "--out", str(out), "--device", "cpu"])
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["splits"][0]["status"] == "done"
    assert paths(out, "valid")["header"].is_file() and not paths(out, "train")["header"].exists()

    # the same directory for other windows: refused, unless --overwrite
    other = ["window.short_stories=continue"]
    with pytest.raises(SystemExit, match="made for something else .*window short_stories.*--overwrite"):
        main(["encode-codes", "--config", str(path), "--split", "valid", "--out", str(out),
              *[f"data.{o}" for o in other]])
    main(["encode-codes", "--config", str(path), "--split", "valid", "--out", str(out), "--overwrite",
          *[f"data.{o}" for o in other]])
    assert json.loads(paths(out, "valid")["header"].read_text())["window"]["short_stories"] == "continue"

    with pytest.raises(SystemExit, match="--out DIR, or data.codes_dir"):
        main(["encode-codes", "--config", str(path)])
    tokenizer_yaml = tmp_path / "tokenizer.yaml"
    OmegaConf.save(tokenizer_config(dataset, tmp_path / "tok"), tokenizer_yaml)
    with pytest.raises(SystemExit, match="needs a generator config"):
        main(["encode-codes", "--config", str(tokenizer_yaml), "--out", str(out)])


def test_codes_dir_is_a_generator_setting(dataset, trained_tokenizer, tmp_path):
    config = tokenizer_config(dataset, tmp_path)
    config = OmegaConf.to_container(config)
    config["data"]["codes_dir"] = "somewhere"
    with pytest.raises(ValueError, match="Unknown config keys for the tokenizer stage: data.codes_dir"):
        finalize_config(config)
    generator = OmegaConf.to_container(generator_config(dataset, tmp_path, trained_tokenizer["path"]))
    assert generator["data"]["codes_dir"] is None
    generator["data"]["codes_dir"] = 5
    with pytest.raises(ValueError, match="data.codes_dir must be a directory path or null"):
        finalize_config(generator)


@pytest.mark.parametrize(("sizes", "dtype"), [([256], np.uint8), ([32, 257], np.uint16), ([4096] * 12, np.uint16),
                                              ([65536], np.uint16), ([65537], np.uint32)])
def test_codes_are_stored_in_the_smallest_type_that_holds_them(sizes, dtype):
    assert codes_dtype(sizes) == np.dtype(dtype)


def test_open_codes_returns_none_for_a_missing_optional_split(dataset, trained_tokenizer, tmp_path):
    trainer = GeneratorTrainer(config_for(dataset, trained_tokenizer, tmp_path / "run"))
    assert open_codes(tmp_path / "nothing", "valid", trainer.vqvae, trainer.tokenizer_fingerprint,
                      trainer.valid_windows, dataset["data"]["valid_bin"], required=False) is None


def test_an_unfinished_encode_for_something_else_is_refused_unless_overwritten(
        dataset, trained_tokenizer, codes, tmp_path):
    config = config_for(dataset, trained_tokenizer, tmp_path / "run", tmp_path / "codes")
    encode_for_config(config, ("train",), device="cpu", limit=50)
    other = config_for(dataset, trained_tokenizer, tmp_path / "run", tmp_path / "codes")
    other.data.window.short_stories = "continue"
    with pytest.raises(ValueError, match="unfinished encode .*made for something else .*window short_stories"
                                         ".*--overwrite"):
        encode_for_config(other, ("train",), device="cpu")
    assert json.loads(paths(tmp_path / "codes", "train")["partial"].read_text())["done"] == 50  # left alone
    assert encode_for_config(other, ("train",), device="cpu", overwrite=True)[0]["status"] == "done"
    assert json.loads(paths(tmp_path / "codes", "train")["header"].read_text())["window"]["short_stories"] \
        == "continue"


def test_an_overwrite_interrupted_after_the_array_is_recreated_does_not_continue_over_empty_rows(
        dataset, trained_tokenizer, codes, tmp_path, monkeypatch):
    import ncm_train.codes_cache as codes_cache

    config = config_for(dataset, trained_tokenizer, tmp_path / "run", tmp_path / "codes")
    other = config_for(dataset, trained_tokenizer, tmp_path / "run", tmp_path / "codes")
    other.data.window.short_stories = "continue"
    encode_for_config(other, ("train",), device="cpu", limit=50)  # a record for other windows: done 50
    original = np.lib.format.open_memmap

    def recreate_then_die(*args, **kwargs):
        original(*args, **kwargs)  # the array is truncated to zeros ...
        raise Interrupted  # ... and the process dies before the progress record is written

    monkeypatch.setattr(codes_cache.np.lib.format, "open_memmap", recreate_then_die)
    with pytest.raises(Interrupted):
        encode_for_config(config, ("train",), device="cpu", overwrite=True)
    monkeypatch.undo()
    assert not paths(tmp_path / "codes", "train")["partial"].exists()
    # neither run continues over the empty rows: the old windows' record is gone, nothing claims rows
    assert encode_for_config(other, ("train",), device="cpu", limit=50)[0]["windows"] == 50
    assert np.load(paths(tmp_path / "codes", "train")["array"])[:50].any()
    result = encode_for_config(config, ("train",), device="cpu", overwrite=True)
    assert result[0]["status"] == "done" and result[0]["windows"] == len(np.load(paths(codes, "train")["array"]))
    assert np.array_equal(np.load(paths(tmp_path / "codes", "train")["array"]), np.load(paths(codes, "train")["array"]))


@pytest.mark.parametrize("damage", ["missing", "other shape"])
def test_a_finished_header_without_its_array_is_encoded_again(dataset, trained_tokenizer, codes, tmp_path, damage):
    out = tmp_path / "codes"
    shutil.copytree(codes, out)
    if damage == "missing":
        paths(out, "train")["array"].unlink()
    else:
        np.save(paths(out, "train")["array"], np.zeros((3, sum(LEVELS)), dtype=np.uint8))
    config = config_for(dataset, trained_tokenizer, tmp_path / "run", out)
    assert encode_for_config(config, ("train",), device="cpu")[0]["status"] == "done"
    assert np.array_equal(np.load(paths(out, "train")["array"]), np.load(paths(codes, "train")["array"]))


def test_evaluate_needs_no_training_codes(dataset, trained_tokenizer, codes, tmp_path):
    run = tmp_path / "run"
    config = config_for(dataset, trained_tokenizer, run)
    config.eval.every_steps = 0
    GeneratorTrainer(config).fit()
    only_valid = tmp_path / "only-valid"
    only_valid.mkdir()
    for name in ("array", "header"):
        shutil.copy(paths(codes, "valid")[name], paths(only_valid, "valid")[name])
    cached = config_for(dataset, trained_tokenizer, run, only_valid)
    cached.eval.every_steps = 0
    evaluator = GeneratorTrainer(cached, evaluate_only=True)
    assert evaluator.train_codes is None and evaluator.valid_codes is not None
    with_codes = evaluator.evaluate_checkpoint(6, "with_codes.jsonl")
    plain = GeneratorTrainer(config, evaluate_only=True).evaluate_checkpoint(6, "plain.jsonl")
    assert with_codes == plain
    # no codes at all in the directory: evaluate encodes, as without data.codes_dir
    empty = config_for(dataset, trained_tokenizer, run, tmp_path / "nothing")
    empty.eval.every_steps = 0
    assert GeneratorTrainer(empty, evaluate_only=True).evaluate_checkpoint(6, "empty.jsonl") == plain
    with pytest.raises(FileNotFoundError, match="No train codes"):
        GeneratorTrainer(empty, resume=True)  # training still needs them


def test_overwrite_keeps_codes_that_fit_the_run(dataset, trained_tokenizer, codes, tmp_path, capsys):
    out = tmp_path / "codes"
    shutil.copytree(codes, out)
    config = config_for(dataset, trained_tokenizer, tmp_path / "run", out)
    assert encode_for_config(config, ("train",), device="cpu", overwrite=True)[0]["status"] == "already done"
    paths(out, "train")["header"].unlink()
    paths(out, "train")["array"].unlink()
    encode_for_config(config, ("train",), device="cpu", limit=50)
    capsys.readouterr()
    result = encode_for_config(config, ("train",), device="cpu", overwrite=True)[0]
    assert result["status"] == "done" and "continuing at window 50" in capsys.readouterr().out
    assert result["count"] == result["windows"] + 50 and result["window_length"] == 16
    assert np.array_equal(np.load(paths(out, "train")["array"]), np.load(paths(codes, "train")["array"]))


def test_valid_codes_that_do_not_fit_are_left_out_and_do_not_block_training(
        dataset, trained_tokenizer, codes, tmp_path, capsys):
    out = tmp_path / "codes"
    shutil.copytree(codes, out)
    header = json.loads(paths(out, "valid")["header"].read_text())
    header["tokenizer_fingerprint"] = "0" * 64
    paths(out, "valid")["header"].write_text(json.dumps(header))
    trainer = GeneratorTrainer(config_for(dataset, trained_tokenizer, tmp_path / "a", out))
    assert trainer.train_codes is not None and trainer.valid_codes is None
    assert "the valid codes in" in capsys.readouterr().out
    # unfinished valid codes: the same
    paths(out, "valid")["header"].unlink()
    paths(out, "valid")["partial"].write_text(json.dumps({"done": 3, "window": {"count": 30}}))
    assert GeneratorTrainer(config_for(dataset, trained_tokenizer, tmp_path / "b", out)).valid_codes is None
    assert "not finished (3 of 30 windows)" in capsys.readouterr().out
    trainer.fit()


def test_cache_refusals_on_the_command_line_are_clean_errors(dataset, trained_tokenizer, tmp_path):
    path = tmp_path / "generator.yaml"
    OmegaConf.save(config_for(dataset, trained_tokenizer, tmp_path / "run"), path)
    with pytest.raises(SystemExit, match="ncm-train generator: No train codes in"):
        main(["generator", "--config", str(path), f"data.codes_dir={tmp_path / 'nothing'}"])


def test_the_pad_id_counts_only_when_windows_are_padded(dataset, trained_tokenizer, codes, tmp_path):
    out = tmp_path / "codes"
    shutil.copytree(codes, out)
    header = json.loads(paths(out, "train")["header"].read_text())
    assert header["window"]["pad_token_id"] is None  # padding is off in this config
    header["window"]["pad_token_id"] = 1  # what a cache written before this rule holds
    paths(out, "train")["header"].write_text(json.dumps(header))
    assert GeneratorTrainer(config_for(dataset, trained_tokenizer, tmp_path / "run", out)).train_codes is not None

    padded = config_for(dataset, trained_tokenizer, tmp_path / "padded", tmp_path / "padded-codes")
    padded.data.window.short_stories = "pad"
    encode_for_config(padded, ("train",), device="cpu")
    header = json.loads(paths(tmp_path / "padded-codes", "train")["header"].read_text())
    assert header["window"]["pad_token_id"] == 1
    header["window"]["pad_token_id"] = 7
    paths(tmp_path / "padded-codes", "train")["header"].write_text(json.dumps(header))
    with pytest.raises(ValueError, match="window pad_token_id \\(cache 7, run 1\\)"):
        GeneratorTrainer(padded)


def test_codes_of_another_upstream_commit_are_refused(dataset, trained_tokenizer, codes, tmp_path):
    from ncm_train.upstream import upstream_record

    if upstream_record()["commit"] is None:
        pytest.skip("the upstream checkout has no git commit to compare")
    out = tmp_path / "codes"
    shutil.copytree(codes, out)
    header = json.loads(paths(out, "train")["header"].read_text())
    assert header["upstream_commit"] == upstream_record()["commit"]
    for commit, refused in (("f" * 40, True), (None, False)):  # an unknown commit is not compared
        header["upstream_commit"] = commit
        paths(out, "train")["header"].write_text(json.dumps(header))
        config = config_for(dataset, trained_tokenizer, tmp_path / f"run-{refused}", out)
        if refused:
            with pytest.raises(ValueError, match="upstream commit \\(cache ffffffffffff"):
                GeneratorTrainer(config)
        else:
            assert GeneratorTrainer(config).train_codes is not None
