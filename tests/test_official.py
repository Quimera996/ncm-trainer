"""Tests against the official TinyStories checkpoint. Skipped when it (or the validation data) is absent."""

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from ncm_train.check import format_report, run_check
from ncm_train.checkpoint import atomic_save, load_checkpoint
from ncm_train.export import export
from ncm_train.generator_trainer import load_frozen_tokenizer

pytestmark = pytest.mark.official


def test_check_script_reproduces_the_official_quality(official_dir, official_valid_data):
    """Window sets: the tokenizer on the first 64 validation stories from their start, short ones
    padded and pad positions not counted (the tokenizer default); the generator on the first 16
    validation stories of at least 128 tokens (the generator default)."""
    padded = {**official_valid_data, "window": {"mode": "story_start", "short_stories": "pad"}}
    result = run_check(official_dir, OmegaConf.create(padded), device="cpu",
                       max_windows=64, generator_windows=16, batch_size=8)
    tokenizer, generator = result["tokenizer"], result["generator"]
    assert result["window_mode"] == "story_start/pad" and result["generator_window_mode"] == "story_start/skip"
    assert tokenizer["windows"] == 64 and generator["windows"] == 16
    assert 0 < tokenizer["ignored_positions"] and tokenizer["positions"] + tokenizer["ignored_positions"] == 64 * 128
    assert tokenizer["accuracy"] > 0.999  # the paper reports 99.98 %
    by_level = tokenizer["accuracy_by_level"]
    assert len(by_level) == 12 and by_level[-1] == tokenizer["accuracy"]
    assert all(a <= b + 0.01 for a, b in zip(by_level, by_level[1:], strict=False)), "more levels, better text"
    assert by_level[0] < 0.2
    # every code was hit at some point of training; the paper's 90.12 % is use on held-out text
    assert result["tokenizer_training_utilization"]["utilization_mean"] == 1.0
    assert 0.0 < tokenizer["utilization_mean"] < 0.9 and len(tokenizer["utilization_by_level"]) == 12
    assert 0.5 < generator["cross_entropy"] < 1.5
    assert len(generator["cross_entropy_by_level"]) == 11
    assert generator["level0_unigram_support"] == 3237
    assert result["tokenizer_pairing"] == "not recorded"  # the official generator.pt carries no fingerprint
    assert "TOKENIZER" in format_report(result) and "GENERATOR" in format_report(result)

    # the same tokenizer on full windows only (stories of at least 128 tokens, nothing padded)
    full = run_check(official_dir, OmegaConf.create(official_valid_data), device="cpu",
                     max_windows=64, generator_windows=16, batch_size=8)
    assert full["window_mode"] == "story_start/skip" and full["tokenizer"]["ignored_positions"] == 0
    assert full["tokenizer"]["accuracy"] > 0.999
    assert full["generator"]["cross_entropy"] == generator["cross_entropy"], "the generator windows are the same"


def test_our_export_of_the_official_weights_equals_the_official_files(official_dir, tmp_path):
    """Feed the official weights through our export: the files must come out with the same structure,
    the same tensors and, where the official files state them, the same config values. The
    differences are the two keys we add to generator.pt's `inference` block: the tokenizer fingerprint
    and `weights` (`raw` here: the checkpoint given to the export holds no weight EMA of ours)."""
    tokenizer = load_checkpoint(official_dir / "tokenizer.pt")
    generator = load_checkpoint(official_dir / "generator.pt")
    tokenizer_config = tokenizer["inference"]["config"]
    generator_config = generator["inference"]["config"]
    _, _, fingerprint = load_frozen_tokenizer(official_dir / "tokenizer.pt", torch.device("cpu"))

    def run(stage, model, config, extra):
        path = tmp_path / stage / "checkpoints" / "step_00000001.pt"
        atomic_save({"format": 1, "stage": stage, "step": 1, "model": model, "optimizer": {}, "scaler": {},
                     "config": config, "elapsed_seconds": 0.0, "extra": extra}, path)
        return tmp_path / stage

    tokenizer_run = run("tokenizer", tokenizer["model"], {
        "vqvae": tokenizer_config["vqvae"],
        "pre_tokenizer": tokenizer_config["pre_tokenizer"],
        "export_files": {"bpe_vocab": str(official_dir / "bpe_vocab_8192.pickle"),
                         "bpe_merges": str(official_dir / "bpe_merges_8192.pickle")},
    }, {})
    generation = {k: v for k, v in generator_config["generation"].items() if k != "level0_unigram"}
    generator_run = run("generator", generator["model"], {
        "task": "tinystories", "model": generator_config["model"], "generation": generation,
    }, {"level0_unigram": generator["inference"]["level0_unigram"], "tokenizer_fingerprint": fingerprint,
        "tokenizer_path": str(official_dir / "tokenizer.pt")})
    out = tmp_path / "export"
    export(out, tokenizer_run=tokenizer_run, generator_run=generator_run)

    for name, official in (("tokenizer.pt", tokenizer), ("generator.pt", generator)):
        ours = load_checkpoint(out / name)
        added = {"tokenizer_fingerprint", "weights"} if name == "generator.pt" else set()
        assert list(ours) == list(official) and set(ours["inference"]) == set(official["inference"]) | added
        assert ours["inference"]["config"] == official["inference"]["config"]
        assert list(ours["model"]) == list(official["model"])
        for key, tensor in official["model"].items():
            assert ours["model"][key].dtype == tensor.dtype and torch.equal(ours["model"][key], tensor), key
    ours = load_checkpoint(out / "generator.pt")["inference"]
    assert torch.equal(ours["level0_unigram"], generator["inference"]["level0_unigram"])
    assert ours["tokenizer_fingerprint"] == fingerprint and ours["weights"] == "raw"
    ours, theirs = OmegaConf.load(out / "config.yaml"), OmegaConf.load(official_dir / "config.yaml")
    for block in ("task", "checkpoints", "data", "model", "tokenizer", "generation"):
        assert ours[block] == theirs[block], block
    for name in ("bpe_vocab_8192.pickle", "bpe_merges_8192.pickle"):
        assert (out / name).read_bytes() == (official_dir / name).read_bytes()


def test_story_openings_are_what_the_official_first_level_unigram_was_built_from(official_dir, official_valid_data):
    """Evidence for the window mode: first-level codes of story openings land on codes the official
    unigram knows, with the probability mass a sample from that unigram would have."""
    from ncm_train.data import open_windows
    from ncm_train.upstream import encode_codes

    vqvae, _, _ = load_frozen_tokenizer(official_dir / "tokenizer.pt", torch.device("cpu"))
    unigram = load_checkpoint(official_dir / "generator.pt")["inference"]["level0_unigram"].double()
    assert round(1 / float(unigram[unigram > 0].min())) == 65536  # counted over 65,536 windows
    openings = open_windows(OmegaConf.create(official_valid_data), "valid", 128)
    chunks = open_windows(OmegaConf.create({**official_valid_data, "window": {"mode": "stream_chunks"}}), "valid", 128)
    picks = np.arange(256)

    def mean_official_probability(windows):
        codes = encode_codes(vqvae, torch.from_numpy(windows.get(picks)))[:, 0]
        return float(unigram[codes].mean())

    expected = float((unigram * unigram).sum())  # for codes drawn from the official unigram itself
    assert mean_official_probability(openings) == pytest.approx(expected, rel=0.35)
    assert mean_official_probability(chunks) < 0.6 * expected


def test_released_tokenizer_weights_show_torch_default_initialisation(official_dir):
    """Evidence behind the `train.init: upstream` default. Token ids 2..10 are control bytes that never
    occur in TinyStories, so their embedding rows got no gradient: only weight decay touched them."""
    weights = load_checkpoint(official_dir / "tokenizer.pt")["model"]["encoder.wte.weight"]
    untouched = weights[2:11]
    spread = float(untouched.std())
    assert 0.80 < spread < 0.92, "N(0, 1) shrunk by weight decay; an N(0, 0.02) init would leave about 0.017"
    centred = (untouched - untouched.mean()) / untouched.std()
    assert float((centred ** 4).mean()) == pytest.approx(3.0, abs=0.3), "still Gaussian"
    # the pad row (id 1) is not like them: the pad token was an input when the tokenizer was trained
    assert float(weights[1].std()) < 0.3


def test_released_tokenizer_never_predicts_pad(official_dir, official_valid_data):
    """Evidence behind `train.ignore_pad_in_loss`: on short validation stories padded to 128 tokens the
    released tokenizer recovers the text and none of the pad positions."""
    from ncm_train.data import open_windows
    from ncm_train.upstream import encode_codes

    padded = {**official_valid_data, "window": {"mode": "story_start", "short_stories": "pad"}}
    windows = open_windows(OmegaConf.create(padded), "valid", 128)
    batch = windows.get(windows.evaluation_indices(400))
    batch = batch[(batch == 1).any(axis=1)][:16]  # the short stories among the first 400
    assert len(batch) == 16
    vqvae, _, _ = load_frozen_tokenizer(official_dir / "tokenizer.pt", torch.device("cpu"))
    tokens = torch.from_numpy(batch)
    with torch.no_grad():
        prediction = vqvae.decode(encode_codes(vqvae, tokens)).argmax(-1)
    text = tokens != 1
    assert float((prediction == tokens)[text].float().mean()) > 0.999
    assert int((prediction == 1).sum()) == 0 and float((prediction == tokens)[~text].float().mean()) == 0.0
