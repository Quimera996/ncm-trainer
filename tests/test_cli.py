import json
import math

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
    assert "[export] generator weights: raw (the checkpoint holds no EMA)" in capsys.readouterr().out

    main(["check", "--checkpoint-dir", str(out), "--config", tokenizer_yaml, "--device", "cpu",
          "--max-windows", "40", "--generator-windows", "24", "--batch-size", "16",
          "--out", str(tmp_path / "check.json")])
    report = capsys.readouterr().out
    assert "TOKENIZER (40 windows, story_start/skip; 640 text positions counted, 0 pad positions left out)" in report
    assert "GENERATOR (24 windows, story_start/skip" in report
    assert "  accuracy, levels 1..k decoded (%)         " in report
    assert "  code entropy (nats)                       " in report
    assert "  code entropy given left neighbour (nats)       - " in report  # the first level has one code
    assert "  weights in generator.pt                   raw\n" in report
    result = json.loads((tmp_path / "check.json").read_text())
    tokenizer, generator = result["tokenizer"], result["generator"]
    assert generator["weights"] == "raw" and "weights_ema" not in generator
    assert len(tokenizer["code_entropy_by_level"]) == len(LEVELS)
    assert tokenizer["code_entropy_given_left_by_level"][0] is None
    assert all(0.0 <= value <= math.log(CODEBOOK) for value in tokenizer["code_entropy_given_left_by_level"][1:])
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


def test_a_generator_with_a_weight_ema_from_the_command_line(dataset, trained_tokenizer, tmp_path, capsys):
    """generator with train.ema.enabled=true -> resume -> evaluate -> export (EMA by default, raw on request)
    -> check, each through `ncm-train`."""
    import torch

    run = tmp_path / "gen"
    yaml = write(generator_config(dataset, run, trained_tokenizer["path"]), tmp_path / "generator.yaml")
    main(["generator", "--config", yaml, "train.ema.enabled=true", "train.max_steps=3"])
    assert "[generator] weight EMA: decay 0.999 with warm-up, 0 MB on cpu" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="ncm-train generator: the checkpoint holds a weight EMA"):
        main(["generator", "--config", yaml, "--resume"])  # the override forgotten: refused, not dropped
    main(["generator", "--config", yaml, "--resume", "train.ema.enabled=true"])
    capsys.readouterr()
    main(["evaluate", "--config", yaml])  # the config has the EMA off: evaluate follows the checkpoint
    out = capsys.readouterr().out
    assert "the checkpoint holds a weight EMA: scoring the raw and the averaged weights" in out
    evaluated = json.loads(out.splitlines()[-1])
    assert evaluated["step"] == 6 and evaluated["valid_cross_entropy_ema"] != evaluated["valid_cross_entropy"]
    main(["evaluate", "--config", yaml, "--step", "3", "train.ema.enabled=true"])  # the same with it on
    assert "valid_cross_entropy_ema" in json.loads(capsys.readouterr().out.splitlines()[-1])

    for name, options in (("ema", []), ("raw", ["--weights", "raw"])):
        main(["export", "--out", str(tmp_path / name), "--generator-run", str(run),
              "--tokenizer", str(trained_tokenizer["path"]), *options])
    out = capsys.readouterr().out
    assert "[export] generator weights: ema (decay 0.999 with warm-up, 6 updates)" in out
    assert "[export] generator weights: raw (--weights raw; the checkpoint also holds an EMA" in out
    files = {name: torch.load(tmp_path / name / "generator.pt", weights_only=True) for name in ("ema", "raw")}
    assert [files[name]["inference"]["weights"] for name in ("ema", "raw")] == ["ema", "raw"]
    assert list(files["ema"]["model"]) == list(files["raw"]["model"])
    main(["check", "--checkpoint-dir", str(tmp_path / "ema"), "--config", yaml, "--device", "cpu",
          "--generator-windows", "32", "--out", str(tmp_path / "check.json")])
    assert "  weights in generator.pt                   ema (decay 0.999 with warm-up, 6 updates)" in \
        capsys.readouterr().out
    checked = json.loads((tmp_path / "check.json").read_text())["generator"]
    assert checked["weights"] == "ema" and checked["weights_ema"]["updates"] == 6
    assert checked["cross_entropy"] == pytest.approx(evaluated["valid_cross_entropy_ema"], rel=1e-6)
    with pytest.raises(SystemExit):  # argparse: not one of raw, ema
        main(["export", "--out", str(tmp_path / "x"), "--generator-run", str(run), "--weights", "best"])
