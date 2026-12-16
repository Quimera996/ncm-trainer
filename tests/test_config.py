import copy
import re

import pytest
from omegaconf import OmegaConf

from conftest import tokenizer_config
from ncm_train.config import accumulation_steps, finalize_config, load_config
from ncm_train.upstream import REPO_ROOT


def test_shipped_configs_load_with_the_paper_settings():
    tokenizer = load_config(REPO_ROOT / "configs/tinystories/tokenizer.yaml")
    assert (tokenizer.train.max_steps, tokenizer.train.global_batch_size) == (30000, 4096)
    assert (tokenizer.train.lr.peak, tokenizer.train.lr.floor, tokenizer.train.lr.warmup_steps) == (5e-4, 5e-5, 1000)
    assert tokenizer.train.optimizer.weight_decay == 0.01 and tokenizer.seed == 42
    assert tokenizer.vqvae.vector_quantizer_config.decay == 0.95
    assert accumulation_steps(tokenizer) * tokenizer.train.batch_size == 4096
    generator = load_config(REPO_ROOT / "configs/tinystories/generator.yaml")
    assert (generator.train.max_steps, generator.train.global_batch_size) == (50000, 2048)
    assert (generator.train.lr.peak, generator.train.lr.floor, generator.train.lr.warmup_steps) == (3e-4, 3e-5, 500)
    assert generator.train.optimizer.weight_decay == 0.1 and generator.train.loss_alpha == 0.0
    ablation = load_config(REPO_ROOT / "configs/tinystories/generator_ablation.yaml")
    assert (ablation.train.max_steps, ablation.train.global_batch_size) == (10000, 1024)
    for name in ("tokenizer", "generator"):
        assert load_config(REPO_ROOT / f"configs/smoke/{name}.yaml").stage == name


def test_overrides_and_checks(dataset, tmp_path):
    base = OmegaConf.to_container(tokenizer_config(dataset, tmp_path))
    path = tmp_path / "config.yaml"
    OmegaConf.save(OmegaConf.create(base), path)
    assert load_config(path, ["train.batch_size=4"]).train.batch_size == 4

    typo = copy.deepcopy(base)
    typo["train"]["warmup"] = 5
    with pytest.raises(ValueError, match="train.warmup"):
        finalize_config(typo)
    uneven = copy.deepcopy(base)
    uneven["train"]["batch_size"] = 3
    with pytest.raises(ValueError, match="multiple"):
        finalize_config(uneven)
    incomplete = copy.deepcopy(base)
    del incomplete["train"]["max_steps"]
    with pytest.raises(ValueError, match="train.max_steps"):
        finalize_config(incomplete)


@pytest.mark.parametrize("key, value, message", [
    ("eval.batch_size", 0, "eval.batch_size must be at least 1, got 0"),
    ("train.batch_size", 0, "train.batch_size must be at least 1, got 0"),
    ("train.global_batch_size", -16, "train.global_batch_size must be at least 1, got -16"),
    ("train.max_steps", "abc", "train.max_steps must be a whole number, got 'abc'"),
    ("train.max_steps", 2.5, "train.max_steps must be a whole number, got 2.5"),
    ("train.max_steps", True, "train.max_steps must be a whole number, got True"),
    ("train.lr.warmup_steps", 0, "train.lr.warmup_steps must be at least 1"),
    ("data.window", None, "data.window must be a mapping"),
    ("data.window", {"mode": "sliding"}, "data.window.mode must be one of story_start"),
    ("data.eos_token_id", -1, "data.eos_token_id must be at least 0"),
    ("log.every_steps", -1, "log.every_steps must be at least 0, got -1"),
    ("checkpoint.keep", -1, "checkpoint.keep must be at least 0"),
    ("checkpoint.keep_milestones", "yes", "checkpoint.keep_milestones must be true or false, got 'yes'"),
    ("checkpoint.every_minutes", "soon", "checkpoint.every_minutes must be a number, got 'soon'"),
    ("eval.max_windows", -5, "eval.max_windows must be at least 0"),
    ("train.lr.peak", 0, "train.lr.peak must be greater than 0"),
    ("train.lr.shape", "step", "train.lr.shape must be one of cosine, linear, constant"),
    ("train.precision", "fp8", "train.precision must be one of"),
    ("train.init", "xavier", "train.init must be one of upstream, normal, got 'xavier'"),
    ("train.optimizer.betas", [0.9], "train.optimizer.betas must be two numbers"),
    ("train.optimizer.betas", [0.9, 1.0], "train.optimizer.betas.1 must be below 1"),
    ("train.optimizer.weight_decay", -0.1, "train.optimizer.weight_decay must be at least 0"),
    ("train.grad_clip", float("nan"), "train.grad_clip must be finite"),
    ("train.ema_accumulation", "sqrt", "train.ema_accumulation must be one of"),
    ("train.kmeans_init.num_windows", 0, "train.kmeans_init.num_windows must be at least 1"),
    ("seed", -1, "seed must be at least 0"),
    ("train.optimizer.betas", 0.9, "train.optimizer.betas must be two numbers, got 0.9"),
    ("data", None, "data must be a mapping, got None"),
    ("train", None, "train must be a mapping, got None"),
    ("train.lr", 0.001, "train.lr must be a mapping, got 0.001"),
    ("eval", None, "eval must be a mapping"),
    ("data.pad_token_id", 0, "data.pad_token_id must differ from data.eos_token_id (both are 0)"),
    ("train.compile", "yes", "train.compile must be true or false, got 'yes'"),
    ("train.compile", 1, "train.compile must be true or false, got 1"),
    ("train.compile_mode", "fast", "train.compile_mode must be one of default, reduce-overhead, max-autotune, "
                                   "max-autotune-no-cudagraphs, got 'fast'"),
    ("train.compile_mode", None, "train.compile_mode must be one of"),
    ("train.compile_cache_limit", 0, "train.compile_cache_limit must be at least 1, got 0"),
    ("train.compile_cache_limit", 16.5, "train.compile_cache_limit must be a whole number, got 16.5"),
    ("train.compile_cache_limit", True, "train.compile_cache_limit must be a whole number, got True"),
    ("train.compile_cache_limit", None, "train.compile_cache_limit must be set"),
    ("train.deadline_unix", -5, "train.deadline_unix must be at least 0, got -5"),
    ("train.deadline_unix", "soon", "train.deadline_unix must be a number, got 'soon'"),
])
def test_bad_values_are_refused_when_the_config_is_finalized(key, value, message, dataset, tmp_path):
    config = OmegaConf.to_container(tokenizer_config(dataset, tmp_path))
    node = config
    *parents, last = key.split(".")
    for part in parents:
        node = node[part]
    node[last] = value
    with pytest.raises(ValueError, match=re.escape(message)):
        finalize_config(config)


def test_zero_is_accepted_where_it_means_off_or_all(dataset, tmp_path):
    config = OmegaConf.to_container(tokenizer_config(dataset, tmp_path))
    config["log"]["every_steps"] = 0
    config["checkpoint"] = {"every_steps": 0, "every_minutes": 0, "keep": 0}
    config["eval"] = {"every_steps": 0, "max_windows": 0, "batch_size": 1}
    config["train"]["grad_clip"] = 0
    config["train"]["lr"]["peak"] = "5e-4"  # YAML reads this spelling as text; it is still a number
    finalized = finalize_config(config)
    assert finalized.eval.max_windows == 0 and float(finalized.train.lr.peak) == 5e-4


def test_generator_values_are_checked_too(dataset, tmp_path):
    from conftest import generator_config

    for override, message in [({"corruption": {"start": 1.5, "end": 0.2}}, "train.corruption.start must be at most 1"),
                              ({"loss_alpha": "big"}, "train.loss_alpha must be a number"),
                              ({"level0_unigram_windows": 0}, "train.level0_unigram_windows must be at least 1")]:
        with pytest.raises(ValueError, match=message):
            generator_config(dataset, tmp_path, tmp_path / "tokenizer.pt", **override)


def minimal(stage):
    shared = {
        "stage": stage, "task": "t", "run_dir": "runs/t",
        "data": {"train_bin": "a.bin", "valid_bin": "b.bin", "eos_token_id": 0, "pad_token_id": 1},
        "train": {"max_steps": 10, "global_batch_size": 8, "batch_size": 8,
                  "lr": {"peak": 1e-3, "floor": 1e-4, "warmup_steps": 2}, "optimizer": {"weight_decay": 0.01}},
    }
    if stage == "tokenizer":
        return {**shared, "pre_tokenizer": {}, "vqvae": {}}
    return {**shared, "tokenizer": {"path": "tokenizer.pt"}, "model": {}}


def test_defaults_differ_per_stage_where_the_evidence_does():
    tokenizer = finalize_config(minimal("tokenizer"))
    assert tokenizer.data.window == {"mode": "story_start", "short_stories": "pad"}
    assert tokenizer.train.ignore_pad_in_loss is True
    assert tokenizer.train.lr.shape == "constant"
    generator = finalize_config(minimal("generator"))
    assert generator.data.window == {"mode": "story_start", "short_stories": "skip"}
    assert generator.train.lr.shape == "cosine"
    assert "ignore_pad_in_loss" not in generator.train
    for config in (tokenizer, generator):
        assert config.train.init == "upstream" and config.train.optimizer.decay_1d is False
        assert (config.train.compile, config.train.compile_mode, config.train.compile_cache_limit) == \
            (False, "default", 64)

    for name in ("tinystories", "smoke"):
        shipped = load_config(REPO_ROOT / f"configs/{name}/tokenizer.yaml")
        assert (shipped.data.window.short_stories, shipped.train.lr.shape) == ("pad", "constant")
        assert shipped.train.ignore_pad_in_loss is True
    for path in ("tinystories/generator.yaml", "tinystories/generator_ablation.yaml", "smoke/generator.yaml"):
        shipped = load_config(REPO_ROOT / "configs" / path)
        assert (shipped.data.window.short_stories, shipped.train.lr.shape) == ("skip", "cosine")

    unpadded = minimal("tokenizer")
    unpadded["data"]["pad_token_id"] = None
    with pytest.raises(ValueError, match="data.pad_token_id must be set when data.window.short_stories is pad"):
        finalize_config(unpadded)
