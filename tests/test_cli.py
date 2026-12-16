import json

import pytest
from omegaconf import OmegaConf

from conftest import CODEBOOK, LEVELS, generator_config, tokenizer_config
from ncm_train.check import run_check
from ncm_train.cli import main


def write(config, path):
    OmegaConf.save(config, path)
    return str(path)


def test_the_whole_path_from_the_command_line(dataset, tmp_path, capsys):
    """tokenizer -> export -> generator -> export -> check, each through `ncm-train`."""
    out = tmp_path / "export"
    tokenizer_yaml = write(tokenizer_config(dataset, tmp_path / "tok"), tmp_path / "tokenizer.yaml")
    main(["tokenizer", "--config", tokenizer_yaml, "train.max_steps=4"])
    main(["export", "--out", str(out), "--tokenizer-run", str(tmp_path / "tok")])
    generator_yaml = write(
        generator_config(dataset, tmp_path / "gen", out / "tokenizer.pt"), tmp_path / "generator.yaml")
    main(["generator", "--config", generator_yaml, "train.max_steps=4"])
    main(["generator", "--config", generator_yaml, "--resume"])  # the config's 6 updates: 2 more
    main(["export", "--out", str(out), "--generator-run", str(tmp_path / "gen")])
    capsys.readouterr()

    main(["check", "--checkpoint-dir", str(out), "--config", tokenizer_yaml, "--device", "cpu",
          "--max-windows", "40", "--generator-windows", "24", "--batch-size", "16",
          "--out", str(tmp_path / "check.json")])
    report = capsys.readouterr().out
    assert "TOKENIZER (40 windows, story_start/skip; 640 text positions counted, 0 pad positions left out)" in report
    assert "GENERATOR (24 windows, story_start/skip" in report
    result = json.loads((tmp_path / "check.json").read_text())
    tokenizer, generator = result["tokenizer"], result["generator"]
    assert result["level_lengths"] == LEVELS
    assert 0.0 <= tokenizer["accuracy"] <= 1.0 and tokenizer["accuracy_by_level"][-1] == tokenizer["accuracy"]
    assert len(tokenizer["accuracy_by_level"]) == len(tokenizer["utilization_by_level"]) == len(LEVELS)
    assert all(0.0 < u <= 1.0 for u in tokenizer["utilization_by_level"])
    assert len(generator["cross_entropy_by_level"]) == len(LEVELS) - 1
    by_level, lengths = generator["cross_entropy_by_level"], LEVELS[1:]
    weighted = sum(c * n for c, n in zip(by_level, lengths, strict=True)) / sum(lengths)
    assert generator["cross_entropy"] == pytest.approx(weighted, rel=1e-6)
    assert 0 < generator["level0_unigram_support"] <= CODEBOOK


def test_check_works_on_a_tokenizer_without_a_generator(dataset, trained_tokenizer):
    result = run_check(trained_tokenizer["export_dir"], OmegaConf.create(dataset["data"]), device="cpu",
                       max_windows=16)
    assert result["tokenizer"]["windows"] == 16 and "generator" not in result


def test_a_config_of_the_other_stage_is_refused(dataset, tmp_path):
    tokenizer_yaml = write(tokenizer_config(dataset, tmp_path / "tok"), tmp_path / "tokenizer.yaml")
    with pytest.raises(SystemExit, match="tokenizer config"):
        main(["generator", "--config", tokenizer_yaml])


def test_check_uses_the_finalized_config_so_stage_defaults_apply(dataset, tmp_path, capsys):
    """A tokenizer config that does not spell out its window set trains on the tokenizer default
    (short stories padded); `check` must measure on the same windows, not on a fallback."""
    out = tmp_path / "export"
    config = OmegaConf.to_container(tokenizer_config(dataset, tmp_path / "tok"))
    del config["data"]["window"]
    del config["train"]["ignore_pad_in_loss"]
    tokenizer_yaml = write(OmegaConf.create(config), tmp_path / "tokenizer.yaml")
    main(["tokenizer", "--config", tokenizer_yaml])
    main(["export", "--out", str(out), "--tokenizer-run", str(tmp_path / "tok")])
    capsys.readouterr()
    main(["check", "--checkpoint-dir", str(out), "--config", tokenizer_yaml, "--device", "cpu",
          "--out", str(tmp_path / "check.json")])
    assert "story_start/pad" in capsys.readouterr().out
    result = json.loads((tmp_path / "check.json").read_text())
    assert result["window_mode"] == "story_start/pad"
    assert result["tokenizer"]["ignored_positions"] > 0, "pad positions are left out, as in training"
    padded_windows = result["tokenizer"]["windows"]

    # a run trained with pad positions as targets is checked the same way: they count
    config["train"]["ignore_pad_in_loss"] = False
    counted_yaml = write(OmegaConf.create(config), tmp_path / "counted.yaml")
    main(["check", "--checkpoint-dir", str(out), "--config", counted_yaml, "--device", "cpu",
          "--out", str(tmp_path / "counted.json")])
    counted = json.loads((tmp_path / "counted.json").read_text())["tokenizer"]
    assert counted["ignored_positions"] == 0 and counted["windows"] == padded_windows
    assert counted["positions"] == padded_windows * 16

    # validation applies too: a broken config is refused with a message, not a traceback
    config["eval"]["batch_size"] = 0
    bad_yaml = write(OmegaConf.create(config), tmp_path / "bad.yaml")
    with pytest.raises(SystemExit, match="ncm-train check: eval.batch_size must be at least 1"):
        main(["check", "--checkpoint-dir", str(out), "--config", bad_yaml])
