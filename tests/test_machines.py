"""Machine settings (configs/machines): merged between a stage config and the command-line overrides."""

import pytest
from omegaconf import OmegaConf

from conftest import tokenizer_config
from ncm_train.cli import main
from ncm_train.config import (
    MACHINE_KEYS,
    accumulation_steps,
    load_config,
    machine_names,
    machine_settings,
)
from ncm_train.upstream import REPO_ROOT

PAPER = {"tokenizer": "configs/tinystories/tokenizer.yaml", "generator": "configs/tinystories/generator.yaml",
         "ablation": "configs/tinystories/generator_ablation.yaml"}


def test_the_measured_values_are_applied():
    tokenizer = load_config(REPO_ROOT / PAPER["tokenizer"], machine="h100")
    assert tokenizer.train.batch_size == 512 and tokenizer.train.global_batch_size == 4096
    assert accumulation_steps(tokenizer) == 8 and tokenizer.train.compile is False
    generator = load_config(REPO_ROOT / PAPER["generator"], machine="h100")
    assert (generator.train.batch_size, generator.train.compile) == (64, True)
    assert accumulation_steps(generator) == 2048 // 64
    t4 = load_config(REPO_ROOT / PAPER["ablation"], machine="t4")
    assert (t4.train.batch_size, t4.train.precision, t4.train.global_batch_size) == (16, "fp16", 1024)
    rtx4070 = load_config(REPO_ROOT / PAPER["generator"], machine="rtx4070-12gb")
    assert (rtx4070.train.batch_size, rtx4070.train.compile) == (16, False)
    assert load_config(REPO_ROOT / PAPER["tokenizer"], machine="rtx4070-12gb").train.batch_size == 128
    wsl = load_config(REPO_ROOT / PAPER["generator"], machine="rtx4070-wsl")
    assert (wsl.train.batch_size, wsl.train.compile, wsl.train.compile_mode) == (32, True, "default")
    assert wsl.train.compile_cache_limit == 64 and accumulation_steps(wsl) == 2048 // 32
    assert accumulation_steps(load_config(REPO_ROOT / PAPER["ablation"], machine="rtx4070-wsl")) == 1024 // 32
    wsl = load_config(REPO_ROOT / PAPER["tokenizer"], machine="rtx4070-wsl")
    assert (wsl.train.batch_size, wsl.train.compile, wsl.train.compile_mode) == (256, True, "default")
    assert wsl.train.lean_quantizer is False, "the lean quantizer is the command line's to switch on"
    assert wsl.train.compile_cache_limit == 64 and accumulation_steps(wsl) == 4096 // 256
    text = (REPO_ROOT / "configs" / "machines" / "rtx4070-wsl.yaml").read_text()
    assert "train.lean_quantizer=true on the command line" in text


@pytest.mark.parametrize("machine", ["h100", "a100-80gb", "l40s", "rtx4070-12gb", "rtx4070-wsl", "t4"])
@pytest.mark.parametrize("config", list(PAPER.values()))
def test_every_machine_fits_every_paper_config_and_changes_only_speed_settings(machine, config):
    plain = OmegaConf.to_container(load_config(REPO_ROOT / config))
    tuned = OmegaConf.to_container(load_config(REPO_ROOT / config, machine=machine))
    for key in MACHINE_KEYS:  # blank out what a machine may change; everything else must be equal
        for tree in (plain, tuned):
            section, name = key.split(".")
            tree[section].pop(name)
    assert plain == tuned


def test_shipped_machine_files():
    assert machine_names() == ["a100-80gb", "h100", "l40s", "rtx4070-12gb", "rtx4070-wsl", "t4"]
    for name in machine_names():  # they say that another physical batch is not bit-identical
        text = (REPO_ROOT / "configs" / "machines" / f"{name}.yaml").read_text()
        assert "not bit-identical" in text and "never what it trains" not in text
    for name in ("a100-80gb", "l40s"):
        text = (REPO_ROOT / "configs" / "machines" / f"{name}.yaml").read_text()
        assert "unmeasured" in text.lower() or "not measured" in text.lower()


def test_overrides_win_over_machine_settings():
    config = load_config(REPO_ROOT / PAPER["generator"], ["train.batch_size=32", "train.compile=false"], machine="h100")
    assert (config.train.batch_size, config.train.compile) == (32, False)


def test_a_machine_can_be_a_path_and_may_leave_a_stage_out(tmp_path):
    path = tmp_path / "box.yaml"
    path.write_text("description: a box\ngenerator:\n  train:\n    batch_size: 8\n")
    assert machine_settings(path, "generator") == {"train.batch_size": 8}
    assert machine_settings(path, "tokenizer") == {}
    assert load_config(REPO_ROOT / PAPER["tokenizer"], machine=path).train.batch_size == 256  # the config's own


@pytest.mark.parametrize("content, message", [
    ("generator:\n  train:\n    global_batch_size: 64\n", "generator.train.global_batch_size cannot be set"),
    ("generator:\n  train:\n    max_steps: 10\n", "cannot be set by machine settings"),
    ("generator:\n  seed: 1\n", "generator.seed cannot be set"),
    ("gpu: h100\n", "unknown top-level keys gpu"),
    ("generator: 5\n", "generator must be a mapping"),
])
def test_machine_files_may_only_set_speed_and_memory_keys(tmp_path, content, message):
    path = tmp_path / "bad.yaml"
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        load_config(REPO_ROOT / PAPER["generator"], machine=path)


def test_unknown_machines_and_batches_that_do_not_divide_the_global_batch_are_refused():
    with pytest.raises(ValueError, match=r"No machine settings 'dgx' \(looked in .*\); known machines: a100-80gb"):
        load_config(REPO_ROOT / PAPER["generator"], machine="dgx")
    # the smoke tokenizer's global batch of 64 is no multiple of the H100's 512: the error says where 512 is from
    with pytest.raises(ValueError, match=r"multiple of train.batch_size \(512\).*machine settings h100"):
        load_config(REPO_ROOT / "configs/smoke/tokenizer.yaml", machine="h100")


def test_the_cli_applies_and_reports_machine_settings(dataset, tmp_path, capsys):
    config_path = tmp_path / "tokenizer.yaml"
    OmegaConf.save(tokenizer_config(dataset, tmp_path / "tok"), config_path)
    machine = tmp_path / "small.yaml"
    machine.write_text("tokenizer:\n  train:\n    batch_size: 4\n")
    main(["tokenizer", "--config", str(config_path), "--machine", str(machine), "train.max_steps=1"])
    out = capsys.readouterr().out
    assert "[config] machine settings small: train.batch_size=4" in out
    assert "batch 4 x 4 = 16" in out  # the global batch of 16 stays, accumulation adapts
    with pytest.raises(SystemExit, match="ncm-train tokenizer: No machine settings 'nope'"):
        main(["tokenizer", "--config", str(config_path), "--machine", "nope"])


def test_machine_names_are_found_beside_the_package_and_then_in_the_working_directory(tmp_path, monkeypatch):
    import ncm_train.config as config_module

    monkeypatch.setattr(config_module, "MACHINES_DIR", tmp_path / "installed" / "configs" / "machines")
    work = tmp_path / "work"
    (work / "configs" / "machines").mkdir(parents=True)
    (work / "configs" / "machines" / "box.yaml").write_text("generator:\n  train:\n    batch_size: 8\n")
    monkeypatch.chdir(work)
    assert machine_settings("box", "generator") == {"train.batch_size": 8}
    assert machine_names() == ["box"]
    with pytest.raises(ValueError) as error:
        machine_settings("h100", "generator")
    message = str(error.value)
    assert str(tmp_path / "installed" / "configs" / "machines") in message
    assert str(work / "configs" / "machines") in message and "known machines: box" in message


def test_compile_must_be_a_boolean_in_a_machine_file_too(tmp_path):
    path = tmp_path / "odd.yaml"
    path.write_text("generator:\n  train:\n    compile: maybe\n")
    with pytest.raises(ValueError, match="train.compile must be true or false, got 'maybe'"):
        load_config(REPO_ROOT / PAPER["generator"], machine=path)


def test_a_machine_file_may_set_the_compile_mode_and_cache_limit_but_not_the_lean_quantizer(tmp_path):
    path = tmp_path / "box.yaml"
    path.write_text("generator:\n  train:\n    compile: true\n    compile_mode: max-autotune-no-cudagraphs\n"
                    "    compile_cache_limit: 128\n")
    config = load_config(REPO_ROOT / PAPER["generator"], machine=path)
    assert (config.train.compile_mode, config.train.compile_cache_limit) == ("max-autotune-no-cudagraphs", 128)
    path.write_text("generator:\n  train:\n    compile_mode: turbo\n")
    with pytest.raises(ValueError, match="train.compile_mode must be one of .*machine settings box"):
        load_config(REPO_ROOT / PAPER["generator"], machine=path)
    # the lean quantizer and the fast code search change arithmetic, cuDNN autotuning bitwise repeatability
    for key in ("lean_quantizer", "fast_code_search", "cudnn_benchmark"):
        path.write_text(f"tokenizer:\n  train:\n    {key}: true\n")
        with pytest.raises(ValueError, match=f"tokenizer.train.{key} cannot be set by machine settings"):
            load_config(REPO_ROOT / PAPER["tokenizer"], machine=path)


def test_a_file_name_without_a_folder_falls_back_to_the_machine_of_that_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no h100.yaml here
    assert machine_settings("h100.yaml", "generator") == {"train.batch_size": 64, "train.compile": True}
    (tmp_path / "h100.yaml").write_text("generator:\n  train:\n    batch_size: 8\n")
    assert machine_settings("h100.yaml", "generator") == {"train.batch_size": 8}  # a file that exists wins
    with pytest.raises(ValueError, match="No machine settings file 'sub/h100.yaml'"):
        machine_settings("sub/h100.yaml", "generator")
    with pytest.raises(ValueError, match="No machine settings 'nope'"):
        machine_settings("nope.yaml", "generator")
