import argparse
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from conftest import CODEBOOK, EOS, LEVELS, VOCAB, WINDOW, generator_config, tokenizer_config
from ncm_train.check import format_report, run_check
from ncm_train.checkpoint import atomic_save, load_checkpoint, state_fingerprint
from ncm_train.cli import main
from ncm_train.conditioning import inputs_from_codes
from ncm_train.export import export, export_generator, export_tokenizer, recorded_fingerprint
from ncm_train.generator_trainer import GeneratorTrainer
from ncm_train.tokenizer_trainer import TokenizerTrainer

OPTIONS = argparse.Namespace(precision="fp32", kv_cache=False, resize_matmul=False, compile=False,
                             cuda_graphs=False)


@pytest.fixture(scope="module")
def exported(dataset, trained_tokenizer, tmp_path_factory):
    """A tiny generator trained on the tiny tokenizer, exported next to it."""
    root = tmp_path_factory.mktemp("generator")
    GeneratorTrainer(generator_config(dataset, root / "run", trained_tokenizer["path"])).fit()
    out = root / "export"
    export(out, tokenizer_run=trained_tokenizer["run_dir"], generator_run=root / "run")
    return {"dir": out, "run_dir": root / "run"}


@pytest.fixture()
def upstream_runtime(exported, monkeypatch):
    """The export loaded by upstream's own inference class (both state dicts with strict=True)."""
    monkeypatch.setenv("NCM_DEVICE", "cpu")
    from utils.generation import Generator

    return Generator(OmegaConf.load(exported["dir"] / "config.yaml"), exported["dir"], OPTIONS)


def test_export_has_the_layout_of_the_official_checkpoint(exported):
    out = exported["dir"]
    assert sorted(p.name for p in out.iterdir()) == [
        "bpe_merges.pickle", "bpe_vocab.pickle", "config.yaml", "generation.yaml", "generator.pt", "tokenizer.pt"]
    tokenizer = torch.load(out / "tokenizer.pt", weights_only=True)
    assert set(tokenizer) == {"model", "inference"} and set(tokenizer["inference"]) == {"config"}
    assert set(tokenizer["inference"]["config"]) == {"pre_tokenizer", "vqvae"}
    assert tokenizer["inference"]["config"]["vqvae"]["checkpoint_path"] == "tokenizer.pt"
    generator = torch.load(out / "generator.pt", weights_only=True)
    assert set(generator) == {"model", "inference"}
    # the official layout plus two keys of ours, which upstream ignores
    assert set(generator["inference"]) == {"level0_unigram", "config", "tokenizer_fingerprint", "weights"}
    assert generator["inference"]["tokenizer_fingerprint"] == state_fingerprint(tokenizer["model"])
    assert generator["inference"]["weights"] == "raw"  # a run without a weight EMA (tests/test_weight_ema.py)
    assert set(generator["inference"]["config"]) == {"model", "generation", "checkpoints"}
    unigram = generator["inference"]["level0_unigram"]
    assert unigram.shape == (CODEBOOK,) and unigram.dtype == torch.float32
    assert unigram.sum().item() == pytest.approx(1.0) and (unigram >= 0).all()
    config = OmegaConf.load(out / "config.yaml")
    assert set(config) == {"task", "checkpoints", "data", "model", "tokenizer", "generation"}
    assert config.checkpoints == {"generator": "generator.pt", "tokenizer": "tokenizer.pt",
                                  "bpe_vocab": "bpe_vocab.pickle", "bpe_merges": "bpe_merges.pickle"}
    assert config.generation.level0_unigram == "generator.pt:inference.level0_unigram"
    assert all(t.dtype in (torch.float32, torch.int64) and t.device.type == "cpu"
               for part in (tokenizer, generator) for t in part["model"].values())


def test_export_loads_through_the_upstream_loaders_and_samples(exported, upstream_runtime):
    runtime = upstream_runtime
    assert not runtime.model.training and runtime.initial_probabilities.shape == (CODEBOOK,)
    prefix = torch.full((3, 1), runtime.eos, dtype=torch.long)
    first = torch.multinomial(runtime.initial_probabilities, 3, replacement=True).view(3, 1)
    tokens = runtime.generate_tokens(prefix, first)
    assert tokens.shape == (3, WINDOW) and int(tokens.min()) >= 0 and int(tokens.max()) < VOCAB
    assert isinstance(runtime.decode(tokens[0].tolist()), str)


def test_training_inputs_match_what_upstream_generation_feeds_the_model(upstream_runtime):
    """Greedy generation picks, level by level, the most likely codes given the codes before them.
    Fed those same codes, our one-pass training input must make the model pick the same codes again."""
    model, vqvae = upstream_runtime.model, upstream_runtime.tokenizer.vqvae
    torch.manual_seed(0)
    first = torch.randint(0, CODEBOOK, (16, LEVELS[0]))
    prefix = torch.full((16, 1), EOS, dtype=torch.long)
    generated = model.generate(first, prefix, temperature=0, top_k=0, top_p=1.0, use_kv_cache=False)
    assert generated.shape == (16, sum(LEVELS))
    with torch.no_grad():
        logits = model(inputs_from_codes(vqvae, model, generated, EOS))
    assert torch.equal(logits.argmax(dim=-1), generated[:, LEVELS[0]:])


def test_upstream_generate_script_runs_on_the_export(exported, upstream_root):
    environment = {**os.environ, "NCM_DEVICE": "cpu", "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        [sys.executable, "generate.py", "--config", str(exported["dir"] / "generation.yaml"),
         "--samples", "2", "--batch-size", "2"],
        cwd=upstream_root, env=environment, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("Generated") == 2


def test_generator_export_brings_its_tokenizer_along_and_refuses_another_one(exported, trained_tokenizer, tmp_path):
    export_generator(exported["run_dir"], tmp_path / "fresh")
    assert sorted(p.name for p in (tmp_path / "fresh").iterdir()) == [
        "bpe_merges.pickle", "bpe_vocab.pickle", "config.yaml", "generation.yaml", "generator.pt", "tokenizer.pt"]
    ours = load_checkpoint(tmp_path / "fresh" / "tokenizer.pt")["model"]
    theirs = load_checkpoint(trained_tokenizer["path"])["model"]
    assert all(torch.equal(ours[name], theirs[name]) for name in theirs)

    other = load_checkpoint(trained_tokenizer["path"])
    other["model"]["encoder.wte.weight"] = other["model"]["encoder.wte.weight"] + 1.0
    (tmp_path / "wrong").mkdir()
    atomic_save(other, tmp_path / "wrong" / "tokenizer.pt")
    with pytest.raises(ValueError, match="not the tokenizer this generator was trained on"):
        export_generator(exported["run_dir"], tmp_path / "wrong")
    with pytest.raises(ValueError, match="Nothing to export"):
        export(tmp_path / "nothing")
    with pytest.raises(ValueError, match="expected tokenizer"):
        export(tmp_path / "mixed", tokenizer_run=exported["run_dir"])


@pytest.fixture(scope="module")
def other_tokenizer_run(dataset, tmp_path_factory):
    """A second tokenizer with other weights (another seed)."""
    run_dir = tmp_path_factory.mktemp("other_tokenizer") / "run"
    config = tokenizer_config(dataset, run_dir)
    config.seed = 8
    TokenizerTrainer(config).fit()
    return run_dir


def copy_export(exported, target):
    target.mkdir()
    for path in exported["dir"].iterdir():
        (target / path.name).write_bytes(path.read_bytes())
    return target


def test_check_confirms_that_generator_and_tokenizer_belong_together(exported, dataset):
    result = run_check(exported["dir"], OmegaConf.create(dataset["data"]), device="cpu", max_windows=16)
    assert result["tokenizer_pairing"] == "matches"
    assert "trained on the tokenizer.pt next to it    matches" in format_report(result)


def test_a_tokenizer_is_not_written_next_to_a_generator_trained_on_another_one(
        exported, trained_tokenizer, other_tokenizer_run, dataset, tmp_path):
    out = copy_export(exported, tmp_path / "export")
    before = (out / "tokenizer.pt").read_bytes()
    with pytest.raises(FileExistsError, match="holds other tokenizer weights.*--overwrite-tokenizer"):
        export_tokenizer(other_tokenizer_run, out)
    with pytest.raises(SystemExit, match="ncm-train export: .*--overwrite-tokenizer"):
        main(["export", "--out", str(out), "--tokenizer-run", str(other_tokenizer_run)])
    assert (out / "tokenizer.pt").read_bytes() == before, "nothing was written"
    assert sorted(p.name for p in out.iterdir()) == sorted(p.name for p in exported["dir"].iterdir())

    # the same refusal comes from the generator.pt when no tokenizer.pt is in the way
    lonely = copy_export(exported, tmp_path / "lonely")
    (lonely / "tokenizer.pt").unlink()
    with pytest.raises(FileExistsError, match="trained on another tokenizer.*--overwrite-tokenizer"):
        export_tokenizer(other_tokenizer_run, lonely)
    assert not (lonely / "tokenizer.pt").exists()

    export_tokenizer(trained_tokenizer["run_dir"], out)  # the tokenizer the generator was trained on: fine
    assert run_check(out, OmegaConf.create(dataset["data"]), device="cpu", max_windows=16)[
        "tokenizer_pairing"] == "matches"

    # with the explicit flag the file is replaced, and the pair is then refused instead of loading silently
    main(["export", "--out", str(out), "--tokenizer-run", str(other_tokenizer_run), "--overwrite-tokenizer"])
    assert (out / "tokenizer.pt").read_bytes() != before
    with pytest.raises(ValueError, match="trained on another tokenizer.*do not belong together"):
        run_check(out, OmegaConf.create(dataset["data"]), device="cpu", max_windows=16)
    config_path = tmp_path / "tokenizer.yaml"
    OmegaConf.save(tokenizer_config(dataset, tmp_path / "unused"), config_path)
    with pytest.raises(SystemExit, match="ncm-train check: .*do not belong together"):
        main(["check", "--checkpoint-dir", str(out), "--config", str(config_path), "--device", "cpu"])


def test_a_tokenizer_with_other_weights_is_never_overwritten_without_the_flag(
        trained_tokenizer, other_tokenizer_run, tmp_path):
    """Also without a generator.pt next to it: a generator run elsewhere may name this file."""
    out = tmp_path / "export"
    export_tokenizer(trained_tokenizer["run_dir"], out)
    before = (out / "tokenizer.pt").read_bytes()
    with pytest.raises(FileExistsError, match="holds other tokenizer weights; a generator run may depend"):
        export_tokenizer(other_tokenizer_run, out)
    assert (out / "tokenizer.pt").read_bytes() == before
    export_tokenizer(trained_tokenizer["run_dir"], out)  # the same weights again: nothing to protect
    export_tokenizer(other_tokenizer_run, out, overwrite=True)
    assert (out / "tokenizer.pt").read_bytes() != before


def test_checks_that_refuse_a_directory_run_before_the_passes_over_the_data(
        exported, other_tokenizer_run, dataset, tmp_path, monkeypatch):
    import ncm_train.check as check

    def no_pass(*args, **kwargs):
        raise AssertionError("a pass over the data ran before the directory was refused")

    monkeypatch.setattr(check, "tokenizer_metrics", no_pass)
    monkeypatch.setattr(check, "generator_metrics", no_pass)
    mismatched = copy_export(exported, tmp_path / "mismatched")
    export_tokenizer(other_tokenizer_run, mismatched, overwrite=True)
    with pytest.raises(ValueError, match="do not belong together"):
        run_check(mismatched, OmegaConf.create(dataset["data"]), device="cpu")

    def unsupported(model):
        raise NotImplementedError("Generator training supports the unconditional model only")

    monkeypatch.setattr(check, "require_supported", unsupported)
    config_path = tmp_path / "tokenizer.yaml"
    OmegaConf.save(tokenizer_config(dataset, tmp_path / "unused"), config_path)
    with pytest.raises(SystemExit, match="ncm-train check: Generator training supports the unconditional model"):
        main(["check", "--checkpoint-dir", str(exported["dir"]), "--config", str(config_path), "--device", "cpu"])


@pytest.fixture(scope="module")
def other_pair(dataset, other_tokenizer_run, tmp_path_factory):
    """A second tokenizer and a generator trained on it."""
    root = tmp_path_factory.mktemp("other_pair")
    export_tokenizer(other_tokenizer_run, root / "tokenizer")
    GeneratorTrainer(generator_config(dataset, root / "gen", root / "tokenizer" / "tokenizer.pt")).fit()
    return {"tokenizer_run": other_tokenizer_run, "generator_run": root / "gen",
            "tokenizer_export": root / "tokenizer"}


def files_of(directory):
    return {p.name: p.read_bytes() for p in directory.iterdir()}


def test_exporting_both_runs_checks_the_pair_before_writing_anything(
        exported, trained_tokenizer, other_tokenizer_run, tmp_path):
    with pytest.raises(ValueError, match="was not trained on the tokenizer of .*Nothing was written"):
        export(tmp_path / "mismatch", tokenizer_run=other_tokenizer_run, generator_run=exported["run_dir"])
    assert not (tmp_path / "mismatch").exists()
    # the same pair again replaces the files in one go, without the flag
    out = copy_export(exported, tmp_path / "export")
    export(out, tokenizer_run=trained_tokenizer["run_dir"], generator_run=exported["run_dir"])
    assert load_checkpoint(out / "generator.pt")["inference"]["tokenizer_fingerprint"] == state_fingerprint(
        load_checkpoint(out / "tokenizer.pt")["model"])


def test_a_joint_export_that_fails_leaves_the_old_pair_and_a_good_one_warns_about_nothing(
        exported, other_pair, dataset, tmp_path, monkeypatch, capsys):
    import ncm_train.export as export_module

    out = copy_export(exported, tmp_path / "export")
    before = files_of(out)
    with pytest.raises(FileExistsError, match="holds other tokenizer weights"):  # another pair needs the flag
        export(out, tokenizer_run=other_pair["tokenizer_run"], generator_run=other_pair["generator_run"])
    real_save = export_module.atomic_save

    def failing_save(payload, path):
        if path.name.startswith("generator.pt"):
            raise OSError("disk full")
        real_save(payload, path)

    monkeypatch.setattr(export_module, "atomic_save", failing_save)
    with pytest.raises(OSError, match="disk full"):
        export(out, tokenizer_run=other_pair["tokenizer_run"], generator_run=other_pair["generator_run"],
               overwrite_tokenizer=True)
    assert files_of(out) == before, "the old pair is untouched and no temporary file is left"

    monkeypatch.setattr(export_module, "atomic_save", real_save)
    capsys.readouterr()
    export(out, tokenizer_run=other_pair["tokenizer_run"], generator_run=other_pair["generator_run"],
           overwrite_tokenizer=True)
    printed = capsys.readouterr().out
    assert "warning" not in printed
    assert "pass --checkpoint-dir" in printed, "generation.yaml holds an absolute path"
    assert sorted(files_of(out)) == sorted(before)
    assert run_check(out, OmegaConf.create(dataset["data"]), device="cpu", max_windows=16)[
        "tokenizer_pairing"] == "matches"


def test_a_generator_export_needs_every_pre_tokenizer_file(exported, trained_tokenizer, tmp_path):
    """Nothing is written when a file is missing, and a tokenizer.pt that is already there does not
    hide a missing vocabulary."""
    source = tmp_path / "trained_on"
    source.mkdir()
    for name in ("tokenizer.pt", "bpe_merges.pickle"):  # the vocabulary is gone
        (source / name).write_bytes((trained_tokenizer["export_dir"] / name).read_bytes())
    checkpoint = load_checkpoint(exported["run_dir"] / "checkpoints" / "step_00000006.pt")
    checkpoint["extra"]["tokenizer_path"] = str(source / "tokenizer.pt")
    atomic_save(checkpoint, tmp_path / "generator_run.pt")

    with pytest.raises(FileNotFoundError, match="bpe_vocab.pickle is neither in .*Nothing was written"):
        export_generator(tmp_path / "generator_run.pt", tmp_path / "fresh")
    assert not (tmp_path / "fresh").exists() or not any((tmp_path / "fresh").iterdir())

    half = tmp_path / "half"
    half.mkdir()
    (half / "tokenizer.pt").write_bytes((source / "tokenizer.pt").read_bytes())
    with pytest.raises(FileNotFoundError, match="bpe_vocab.pickle"):
        export_generator(tmp_path / "generator_run.pt", half)
    assert sorted(p.name for p in half.iterdir()) == ["tokenizer.pt"]

    (source / "bpe_vocab.pickle").write_bytes((trained_tokenizer["export_dir"] / "bpe_vocab.pickle").read_bytes())
    export_generator(tmp_path / "generator_run.pt", half)  # now both missing files come from the source
    assert sorted(p.name for p in half.iterdir()) == [
        "bpe_merges.pickle", "bpe_vocab.pickle", "config.yaml", "generation.yaml", "generator.pt", "tokenizer.pt"]


def test_a_generator_without_a_recorded_fingerprint_is_reported_and_guarded(
        exported, trained_tokenizer, dataset, tmp_path):
    """The official generator.pt records no fingerprint: check says so, and no tokenizer is written over."""
    out = copy_export(exported, tmp_path / "export")
    generator = load_checkpoint(out / "generator.pt")
    del generator["inference"]["tokenizer_fingerprint"]
    atomic_save(generator, out / "generator.pt")
    result = run_check(out, OmegaConf.create(dataset["data"]), device="cpu", max_windows=16)
    assert result["tokenizer_pairing"] == "not recorded"
    assert "not recorded" in format_report(result)
    with pytest.raises(FileExistsError, match="fingerprint is not recorded"):
        export_tokenizer(trained_tokenizer["run_dir"], out)


def test_check_scores_the_tokenizer_on_text_and_the_generator_on_full_windows(exported, dataset):
    from conftest import PAD, WINDOW

    padded = OmegaConf.create({**dataset["data"], "window": {"mode": "story_start", "short_stories": "pad"}})
    result = run_check(exported["dir"], padded, device="cpu")
    tokenizer, generator = result["tokenizer"], result["generator"]
    assert result["window_mode"] == "story_start/pad" and result["generator_window_mode"] == "story_start/skip"
    assert tokenizer["windows"] > generator["windows"], "short stories are scored for the tokenizer only"
    assert tokenizer["ignored_positions"] > 0
    assert tokenizer["positions"] + tokenizer["ignored_positions"] == tokenizer["windows"] * WINDOW
    report = format_report(result)
    counts = f"{tokenizer['positions']} text positions counted, {tokenizer['ignored_positions']} pad positions left out"
    assert counts in report
    assert f"GENERATOR ({generator['windows']} windows, story_start/skip" in report
    full = run_check(exported["dir"], OmegaConf.create(dataset["data"]), device="cpu")
    assert full["generator"]["cross_entropy"] == generator["cross_entropy"], "the same full windows either way"
    assert full["tokenizer"]["ignored_positions"] == 0 and PAD == 1


def test_a_failure_while_renaming_removes_the_temporary_files_and_names_what_was_replaced(
        exported, other_pair, tmp_path, monkeypatch):
    import ncm_train.export as export_module

    out = copy_export(exported, tmp_path / "export")
    before = files_of(out)
    real_replace = os.replace

    def locked_generator(source, target):
        if str(source).endswith(".staged") and Path(target).name == "generator.pt":
            raise PermissionError("generator.pt is in use by another program")
        real_replace(source, target)

    monkeypatch.setattr(export_module.os, "replace", locked_generator)
    with pytest.raises(RuntimeError) as error:
        export(out, tokenizer_run=other_pair["tokenizer_run"], generator_run=other_pair["generator_run"],
               overwrite_tokenizer=True)
    message = str(error.value)
    assert "stopped while renaming files into place (generator.pt is in use by another program)" in message
    assert "Already replaced: tokenizer.pt." in message
    assert "Not replaced: generator.pt, " in message and "config.yaml" in message
    after = files_of(out)
    assert sorted(after) == sorted(before), "no temporary file is left behind"
    assert after["tokenizer.pt"] != before["tokenizer.pt"] and after["generator.pt"] == before["generator.pt"]

    monkeypatch.setattr(export_module.os, "replace", real_replace)  # running the export again repairs it
    export(out, tokenizer_run=other_pair["tokenizer_run"], generator_run=other_pair["generator_run"],
           overwrite_tokenizer=True)
    assert load_checkpoint(out / "generator.pt")["inference"]["tokenizer_fingerprint"] == state_fingerprint(
        load_checkpoint(out / "tokenizer.pt")["model"])


def moved_run(exported, tmp_path, config_path=None, relative_path=None):
    """The exported generator run as if trained elsewhere: its recorded tokenizer path is gone (a
    container path), as is its config's tokenizer.path unless `config_path` is given; the relative
    path is left out, as in checkpoints written before it was recorded, unless `relative_path` is given."""
    checkpoint = load_checkpoint(exported["run_dir"] / "checkpoints" / "step_00000006.pt")
    checkpoint["extra"]["tokenizer_path"] = "/__modal/volumes/vo-gone/tiny/official_tokenizer.pt"
    checkpoint["extra"].pop("tokenizer_relative_path")
    if relative_path is not None:
        checkpoint["extra"]["tokenizer_relative_path"] = str(relative_path)
    checkpoint["config"]["tokenizer"]["path"] = str(config_path or tmp_path / "gone" / "tokenizer.pt")
    atomic_save(checkpoint, tmp_path / "moved_run.pt")
    return tmp_path / "moved_run.pt"


EXPORT_FILES = ["bpe_merges.pickle", "bpe_vocab.pickle", "config.yaml", "generation.yaml", "generator.pt",
                "tokenizer.pt"]


def test_the_trainer_records_the_tokenizer_path_relative_to_the_working_directory(exported, trained_tokenizer):
    extra = load_checkpoint(exported["run_dir"] / "checkpoints" / "step_00000006.pt")["extra"]
    assert extra["tokenizer_relative_path"] == os.path.relpath(trained_tokenizer["path"])
    assert extra["tokenizer_path"] == str(Path(trained_tokenizer["path"]).resolve())


def test_a_generator_whose_tokenizer_path_is_gone_names_the_tokenizer_option(exported, trained_tokenizer, tmp_path):
    run = moved_run(exported, tmp_path)
    with pytest.raises(FileNotFoundError, match="training-time path /__modal/.* is gone; the run config's "
                                                "tokenizer.path .* is gone. Pass --tokenizer PATH"):
        export_generator(run, tmp_path / "out")
    with pytest.raises(SystemExit, match="ncm-train export: .*Pass --tokenizer PATH"):
        main(["export", "--out", str(tmp_path / "out"), "--generator-run", str(run)])
    assert not (tmp_path / "out").exists()

    # an export directory holding the tokenizer and its pre-tokenizer files
    main(["export", "--out", str(tmp_path / "out"), "--generator-run", str(run),
          "--tokenizer", str(trained_tokenizer["export_dir"])])
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == EXPORT_FILES
    assert files_of(tmp_path / "out")["tokenizer.pt"] == Path(trained_tokenizer["path"]).read_bytes()
    assert recorded_fingerprint(tmp_path / "out" / "generator.pt") == state_fingerprint(
        load_checkpoint(trained_tokenizer["path"])["model"])
    # or the tokenizer.pt itself
    export_generator(run, tmp_path / "out2", tokenizer=trained_tokenizer["path"])
    first, second = files_of(tmp_path / "out"), files_of(tmp_path / "out2")
    assert sorted(second) == EXPORT_FILES
    assert all(second[name] == first[name] for name in EXPORT_FILES if name != "generation.yaml")


def test_a_tokenizer_with_other_weights_is_refused(exported, other_pair, tmp_path):
    other = other_pair["tokenizer_export"]
    run = moved_run(exported, tmp_path)
    with pytest.raises(ValueError, match="--tokenizer .* is not the tokenizer this generator was trained on: "
                                         "its weights have the fingerprint .*Nothing was written"):
        export_generator(run, tmp_path / "out", tokenizer=other)
    with pytest.raises(SystemExit, match="ncm-train export: --tokenizer .* is not the tokenizer"):
        main(["export", "--out", str(tmp_path / "out"), "--generator-run", str(run), "--tokenizer", str(other)])
    assert not (tmp_path / "out").exists()
    # found at a path the run names, but holding other weights: refused too, naming the option
    run = moved_run(exported, tmp_path, config_path=other / "tokenizer.pt")
    with pytest.raises(ValueError, match="tokenizer.path .* holds other tokenizer weights. Pass --tokenizer"):
        export_generator(run, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    with pytest.raises(FileNotFoundError, match="--tokenizer .*missing.*: no tokenizer.pt there"):
        export_generator(run, tmp_path / "out", tokenizer=tmp_path / "missing")
    with pytest.raises(SystemExit, match="--tokenizer names the tokenizer of a generator run"):
        main(["export", "--out", str(tmp_path / "out"), "--tokenizer-run", str(other_pair["tokenizer_run"]),
              "--tokenizer", str(other)])


def test_the_run_config_and_the_relative_path_are_looked_up_from_the_current_directory(
        exported, trained_tokenizer, tmp_path, monkeypatch, capsys):
    here = tmp_path / "checkout"
    (here / "data").mkdir(parents=True)
    for path in trained_tokenizer["export_dir"].iterdir():
        (here / "data" / path.name).write_bytes(path.read_bytes())
    monkeypatch.chdir(here)
    run = moved_run(exported, tmp_path, config_path="data/tokenizer.pt")
    export_generator(run, tmp_path / "from_config")
    assert sorted(p.name for p in (tmp_path / "from_config").iterdir()) == EXPORT_FILES
    assert "[export] tokenizer: data/tokenizer.pt (the run config's tokenizer.path)" in capsys.readouterr().out

    run = moved_run(exported, tmp_path, relative_path="data/tokenizer.pt")
    export_generator(run, tmp_path / "from_relative")
    assert sorted(p.name for p in (tmp_path / "from_relative").iterdir()) == EXPORT_FILES
    assert "(the path relative to the training directory)" in capsys.readouterr().out


def test_pre_tokenizer_files_come_from_beside_the_tokenizer_or_from_its_config(
        exported, trained_tokenizer, dataset, tmp_path):
    lonely = tmp_path / "lonely"
    lonely.mkdir()
    tokenizer = load_checkpoint(trained_tokenizer["path"])
    atomic_save(tokenizer, lonely / "tokenizer.pt")
    run = moved_run(exported, tmp_path)
    with pytest.raises(FileNotFoundError, match="bpe_vocab.pickle is neither in .* nor at .*lonely/bpe_vocab.pickle "
                                                ".*Nothing was written"):
        export_generator(run, tmp_path / "out", tokenizer=lonely)
    assert not (tmp_path / "out").exists()
    # the tokenizer's config naming the files by a path (the weights, so the fingerprint, are the same)
    pre_tokenizer = tokenizer["inference"]["config"]["pre_tokenizer"]
    pre_tokenizer["vocab_file_path"] = str(dataset["root"] / "bpe_vocab.pickle")
    pre_tokenizer["merges_file_path"] = str(dataset["root"] / "bpe_merges.pickle")
    atomic_save(tokenizer, lonely / "tokenizer.pt")
    export_generator(run, tmp_path / "out", tokenizer=lonely)
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == EXPORT_FILES
