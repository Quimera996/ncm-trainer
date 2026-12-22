"""`ncm-train generate`: upstream's sampler, plus a temperature per level."""

import argparse
import json
import os
import subprocess
import sys

import pytest
import torch
from omegaconf import OmegaConf

from conftest import CODEBOOK, EOS, LEVELS, generator_config
from ncm_train.cli import build_parser, main
from ncm_train.conditioning import inputs_from_codes
from ncm_train.export import export
from ncm_train.generate import check_levels, generate, parse_level_temperatures, per_level_temperatures
from ncm_train.generator_trainer import GeneratorTrainer

OPTIONS = argparse.Namespace(precision="fp32", kv_cache=False, resize_matmul=False, compile=False,
                             cuda_graphs=False)
K = len(LEVELS)


@pytest.fixture(scope="module")
def exported(dataset, trained_tokenizer, tmp_path_factory):
    """A tiny generator trained on the tiny tokenizer, exported next to it (official layout)."""
    root = tmp_path_factory.mktemp("generate")
    GeneratorTrainer(generator_config(dataset, root / "run", trained_tokenizer["path"])).fit()
    out = root / "export"
    export(out, tokenizer_run=trained_tokenizer["run_dir"], generator_run=root / "run")
    return out


@pytest.fixture()
def model(exported, monkeypatch):
    """The exported generator, loaded by upstream's inference class on CPU."""
    monkeypatch.setenv("NCM_DEVICE", "cpu")
    from utils.generation import Generator

    return Generator(OmegaConf.load(exported / "config.yaml"), exported, OPTIONS).model


def sample(model, temperatures, seed, first, **settings):
    settings = {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "use_kv_cache": False, **settings}
    prefix = torch.full((first.shape[0], 1), EOS, dtype=torch.long)
    torch.manual_seed(seed)
    with per_level_temperatures(model, temperatures):
        return model.generate(first, prefix, **settings)


def level_slice(level):
    """Columns of 1-based `level` in the codes of all levels."""
    start = sum(LEVELS[: level - 1])
    return slice(start, start + LEVELS[level - 1])


# --- parsing and validation ---

def test_level_temperatures_are_parsed_from_lists_and_repeated_options():
    assert parse_level_temperatures(None) == {}
    assert parse_level_temperatures(["9:0,10:0", " 11:0.5 , 12:1e-1"]) == {9: 0.0, 10: 0.0, 11: 0.5, 12: 0.1}
    args = build_parser().parse_args(["generate", "--checkpoint-dir", "x", "--level-temperature", "3:0",
                                      "--level-temperature", "4:0.7"])
    assert parse_level_temperatures(args.level_temperatures) == {3: 0.0, 4: 0.7}


@pytest.mark.parametrize("text, message", [
    ("9", "is not LEVEL:TEMPERATURE"),
    ("9:", "is not LEVEL:TEMPERATURE"),
    ("a:0", "is not LEVEL:TEMPERATURE"),
    ("9:0,,10:0", "is not LEVEL:TEMPERATURE"),
    ("9:-0.1", "finite and >= 0"),
    ("9:nan", "finite and >= 0"),
    ("9:inf", "finite and >= 0"),
    ("9:0,9:1", "given more than once"),
])
def test_bad_level_temperatures_are_refused(text, message):
    with pytest.raises(ValueError, match=message):
        parse_level_temperatures([text])


def test_only_the_levels_the_generator_predicts_take_a_temperature():
    check_levels({2: 0.0, 12: 1.0}, 12)
    with pytest.raises(ValueError, match="level 1 is drawn from the stored unigram"):
        check_levels({1: 0.0}, 12)
    for level in (0, 13, -2):
        with pytest.raises(ValueError, match=f"level {level} does not exist: the generator predicts levels 2..12"):
            check_levels({level: 0.0}, 12)


# --- the sampling ---

def test_argmax_levels_are_the_most_likely_codes_and_sampled_levels_are_not(model):
    """Level 2 sampled, levels 3 and 4 argmax: given the codes generated before them, the argmax levels are
    exactly what the model finds most likely; the sampled level is not (and varies with the seed)."""
    first = torch.randint(0, CODEBOOK, (64, LEVELS[0]), generator=torch.Generator().manual_seed(0))
    runs = [sample(model, {3: 0.0, 4: 0.0}, seed, first) for seed in (1, 2)]
    for codes in runs:
        with torch.no_grad():
            predicted = model(inputs_from_codes(model.vqvae_local[0], model, codes, EOS)).argmax(dim=-1)
        most_likely = torch.cat([first, predicted], dim=1)
        for level in (3, 4):
            assert torch.equal(codes[:, level_slice(level)], most_likely[:, level_slice(level)]), level
        assert not torch.equal(codes[:, level_slice(2)], most_likely[:, level_slice(2)])
    assert not torch.equal(runs[0][:, level_slice(2)], runs[1][:, level_slice(2)])


def test_argmax_levels_do_not_depend_on_the_seed_and_sampled_levels_do(model):
    first = torch.randint(0, CODEBOOK, (64, LEVELS[0]), generator=torch.Generator().manual_seed(0))
    greedy = {level: 0.0 for level in range(2, K + 1)}
    assert torch.equal(sample(model, greedy, 1, first), sample(model, greedy, 2, first))
    for level in range(2, K + 1):  # one level sampled, the others argmax: only that level and later ones vary
        temperatures = {**greedy, level: 1.0}
        one, two = sample(model, temperatures, 1, first), sample(model, temperatures, 2, first)
        assert torch.equal(one[:, : level_slice(level).start], two[:, : level_slice(level).start])
        assert not torch.equal(one[:, level_slice(level)], two[:, level_slice(level)])


def test_a_level_temperature_equal_to_the_global_one_changes_nothing(model):
    first = torch.randint(0, CODEBOOK, (32, LEVELS[0]), generator=torch.Generator().manual_seed(0))
    for settings in ({}, {"temperature": 0.7, "top_k": 5, "top_p": 0.9, "use_kv_cache": True}):
        temperature = settings.get("temperature", 1.0)
        plain = sample(model, {}, 3, first, **settings)
        assert torch.equal(sample(model, {2: temperature, 4: temperature}, 3, first, **settings), plain)
        assert not torch.equal(sample(model, {4: 0.0}, 3, first, **settings), plain)


def test_temperature_zero_ignores_top_k_and_top_p_and_a_positive_one_uses_them(model):
    first = torch.randint(0, CODEBOOK, (32, LEVELS[0]), generator=torch.Generator().manual_seed(0))
    greedy = {level: 0.0 for level in range(2, K + 1)}
    assert torch.equal(sample(model, greedy, 1, first, top_k=3, top_p=0.5), sample(model, {}, 1, first,
                                                                                         temperature=0.0))
    # top-k 1 at a sampled level is argmax: the same codes as temperature 0 there
    assert torch.equal(sample(model, {2: 0.5, 3: 0.0, 4: 0.0}, 1, first, top_k=1), sample(model, greedy, 1, first))


def test_the_model_is_restored_after_the_block_and_its_checks_hold(model):
    cls = type(model)
    first = torch.zeros(2, LEVELS[0], dtype=torch.long)
    prefix = torch.full((2, 1), EOS, dtype=torch.long)
    with per_level_temperatures(model, {2: 0.0}):
        assert "generate" in model.__dict__ and "_sample_level" in model.__dict__
        with pytest.raises(ValueError, match="need the first level's codes"):
            model.generate(None, prefix)
        with pytest.raises(RuntimeError, match="unexpected sampling call"):
            model._sample_level(torch.zeros(2, LEVELS[1], CODEBOOK), 1.0, 0, 1.0)
    assert "generate" not in model.__dict__ and "_sample_level" not in model.__dict__
    assert model.generate.__func__ is cls.generate
    with pytest.raises(ValueError, match="level 5 does not exist"), per_level_temperatures(model, {5: 0.0}):
        pass
    assert model.generate(first, prefix, temperature=1.0, top_k=0, top_p=1.0).shape == (2, sum(LEVELS))


# --- the command ---

def run_upstream_generate(upstream_root, exported, out, *options):
    environment = {**os.environ, "NCM_DEVICE": "cpu", "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        [sys.executable, "generate.py", "--config", str(exported / "generation.yaml"), "--checkpoint-dir",
         str(exported), "--out", str(out), *options],
        cwd=upstream_root, env=environment, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    return [json.loads(line) for line in out.read_text().splitlines()]


@pytest.mark.parametrize("options", [
    [],
    ["--temperature", "0.8", "--top-k", "12", "--top-p", "0.9"],
])
def test_default_settings_sample_exactly_what_upstream_generate_samples(exported, upstream_root, tmp_path, options):
    """Upstream generate.py (its defaults: KV cache, resize matrices, BF16 only on CUDA) and this command on
    the same checkpoint, settings and seed: the same samples, bit for bit. A per-level temperature equal to the
    global one changes nothing either."""
    common = ["--samples", "10", "--batch-size", "4", "--seed", "5", *options]
    theirs = run_upstream_generate(upstream_root, exported, tmp_path / "upstream.jsonl", *common)
    temperature = options[1] if options else "1"
    for name, extra in (("ours", []), ("neutral", ["--level-temperature", f"2:{temperature},{K}:{temperature}"])):
        main(["generate", "--checkpoint-dir", str(exported), "--device", "cpu", "--out", str(tmp_path / name),
              "--format", "jsonl", *common, *extra])
        ours = [json.loads(line) for line in (tmp_path / name).read_text().splitlines()]
        assert len(ours) == len(theirs) == 10
        for mine, upstream in zip(ours, theirs, strict=True):
            # upstream records the precision it was asked for (bf16, its default), we the one that ran on CPU
            assert upstream["precision"] == "bf16" and mine["precision"] == "fp32"
            generation = dict(mine["generation"])
            if extra:
                assert generation.pop("level_temperatures") == {"2": float(temperature), str(K): float(temperature)}
            assert generation == upstream["generation"]
            assert ({**mine, "precision": None, "generation": None}
                    == {**upstream, "precision": None, "generation": None})
    assert len({tuple(record["raw_ids"]) for record in theirs}) > 1


def test_the_command_prints_text_or_jsonl_and_records_the_level_temperatures(exported, tmp_path, capsys):
    main(["generate", "--checkpoint-dir", str(exported), "--device", "cpu", "--samples", "3", "--batch-size", "2",
          "--level-temperature", f"3:0,{K}:0"])
    captured = capsys.readouterr()
    assert captured.out.count("Generated") == 3 and "Sample 3 · tiny · seed 7" in captured.out
    assert "per-level temperatures: 3:0, 4:0" in captured.err and "device cpu, precision fp32" in captured.err

    out = tmp_path / "samples" / "out.jsonl"
    main(["generate", "--checkpoint-dir", str(exported), "--device", "cpu", "--samples", "3", "--seed", "2",
          "--format", "jsonl", "--level-temperature", f"3:0,{K}:0", "--out", str(out)])
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    written = [json.loads(line) for line in out.read_text().splitlines()]
    assert printed == written and len(written) == 3
    for record in written:
        assert record["seed"] == 2 and record["task"] == "tiny" and isinstance(record["output"], str)
        assert record["generation"]["level_temperatures"] == {"3": 0.0, "4": 0.0}
        assert len(record["raw_ids"]) == 16

    with pytest.raises(SystemExit, match="Output already exists"):
        main(["generate", "--checkpoint-dir", str(exported), "--device", "cpu", "--out", str(out)])


@pytest.mark.parametrize("options, message", [
    (["--level-temperature", "5:0"], "level 5 does not exist: the generator predicts levels 2..4"),
    (["--level-temperature", "1:0"], "level 1 is drawn from the stored unigram"),
    (["--level-temperature", "3:-1"], "finite and >= 0"),
    (["--temperature", "-1"], "must be nonnegative"),
    (["--top-p", "1.5"], "top-p must be in"),
    (["--samples", "0"], "samples must be an integer >= 1"),
    (["--precision", "fp16"], None),
    (["--device", "nonsense"], "unknown device"),
])
def test_bad_options_are_refused_before_sampling(exported, options, message):
    with pytest.raises(SystemExit) as raised:
        main(["generate", "--checkpoint-dir", str(exported), "--device", "cpu", *options])
    if message is None:  # refused by argparse
        assert raised.value.code == 2
    else:
        assert message in str(raised.value)


def test_a_directory_without_a_generation_config_needs_one(exported, tmp_path):
    with pytest.raises(SystemExit, match="No generation config at .*pass --config"):
        main(["generate", "--checkpoint-dir", str(tmp_path), "--device", "cpu"])
    # a generation config from elsewhere, as upstream's configs/generation/<task>.yaml is used
    config = OmegaConf.load(exported / "generation.yaml")
    config.model_config = str(exported / "config.yaml")
    config.checkpoint_dir = "somewhere/else"
    OmegaConf.save(config, tmp_path / "mine.yaml")
    settings, records = generate(exported, config=tmp_path / "mine.yaml", samples=2, device="cpu")
    assert settings.checkpoint_dir == exported.resolve() and settings.samples == 2
    assert len(list(records)) == 2


def test_the_thread_count_is_upstreams_while_sampling_and_restored_after(exported):
    before = torch.get_num_threads()
    _, records = generate(exported, samples=1, device="cpu")
    next(records)
    assert torch.get_num_threads() == 4
    records.close()
    assert torch.get_num_threads() == before


def generation_config_with(exported, tmp_path, **generation):
    """The export's generation.yaml with extra `generation` settings, as a file of its own."""
    config = OmegaConf.load(exported / "generation.yaml")
    config.model_config = str(exported / "config.yaml")
    config.generation = {**config.generation, **generation}
    path = tmp_path / "generation.yaml"
    OmegaConf.save(config, path)
    return path


def test_level_temperatures_are_refused_with_soft_decisions(exported, tmp_path, monkeypatch):
    """Soft decisions decode the soft code mixture, not the sampled codes: a per-level temperature would do
    nothing. It is refused before the model is loaded; without it soft decisions sample as upstream does."""
    path = generation_config_with(exported, tmp_path, soft_decisions=True)
    import utils.generation

    def no_load(*args, **kwargs):
        raise AssertionError("the model was loaded")

    with monkeypatch.context() as patch:
        patch.setattr(utils.generation, "Generator", no_load)
        with pytest.raises(SystemExit, match="does not apply with generation.soft_decisions: true"):
            main(["generate", "--checkpoint-dir", str(exported), "--config", str(path), "--device", "cpu",
                  "--level-temperature", "3:0"])
    _, records = generate(exported, config=path, samples=2, device="cpu")
    assert len(list(records)) == 2


def test_level_temperatures_apply_with_classifier_free_guidance(exported, tmp_path):
    """cfg_scale guides the logits inside `_sample_level`, so per-level temperatures still take effect."""
    path = generation_config_with(exported, tmp_path, cfg_scale=0.5)

    def raw_ids(level_temperatures):
        _, records = generate(exported, config=path, samples=8, batch_size=8, device="cpu",
                              level_temperatures=level_temperatures)
        return [record["raw_ids"] for record in records]

    plain = raw_ids({})
    assert raw_ids({2: 1.0, K: 1.0}) == plain
    assert raw_ids({level: 0.0 for level in range(2, K + 1)}) != plain
