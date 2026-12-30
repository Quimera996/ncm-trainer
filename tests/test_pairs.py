"""Pairs from files (`data.pairs_dir`, M2.1): fitting, weighted sampling, the codes cache, training and export.

Every pair here is synthetic: random token ids of the tiny test vocabulary."""

import copy
import json

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from test_continuation import continuation_config, records
from test_resume import Interrupted, assert_same_run, interrupt_after

from conftest import EOS, PAD, VOCAB, WINDOW
from ncm_train.codes_cache import encode_for_config
from ncm_train.config import accumulation_steps, finalize_config, load_config
from ncm_train.continuation import continue_prompt, evaluate_export, load_runtime
from ncm_train.data import generator_windows, split_data_file
from ncm_train.export import SHORT_PROMPTS_KEY, export
from ncm_train.generator_trainer import GeneratorTrainer
from ncm_train.pairs import (
    MANIFEST_FILE,
    PromptPairs,
    manifest_sha256,
    verify_pairs_file,
    write_manifest,
    write_pairs,
)


def random_pairs(seed: int, count: int, kinds=(0, 1, 2)):
    """`count` synthetic pairs: prompts of 1..WINDOW tokens, targets of 0..WINDOW - 1, ids 2..VOCAB - 1."""
    rng = np.random.default_rng(seed)
    prompts = [rng.integers(2, VOCAB, int(rng.integers(1, WINDOW + 1))).tolist() for _ in range(count)]
    targets = [rng.integers(2, VOCAB, int(rng.integers(0, WINDOW))).tolist() for _ in range(count)]
    return prompts, targets, [kinds[i % len(kinds)] for i in range(count)]


def make_pairs_dir(root, train=96, valid=24, weights=None):
    root.mkdir(parents=True, exist_ok=True)
    prompts, targets, kinds = random_pairs(0, train)
    write_pairs(root / "pairs_train.npz", prompts, targets, kinds, weights)
    write_pairs(root / "pairs_validation.npz", *random_pairs(1, valid))
    write_manifest(root)
    return root


def pairs_config(dataset, run_dir, tokenizer_path, pairs_dir, model=None, **train):
    config = OmegaConf.to_container(continuation_config(dataset["data"], run_dir, tokenizer_path, model=model, **train))
    config["data"].update(pairs_dir=str(pairs_dir), train_bin=None, valid_bin=None, train_offsets=None)
    return finalize_config(config)


@pytest.fixture(scope="module")
def pairs_dir(tmp_path_factory):
    return make_pairs_dir(tmp_path_factory.mktemp("pairs"))


def open_split(pairs_dir, split="train", **options):
    path, digest = verify_pairs_file(pairs_dir, split)
    return PromptPairs(path, WINDOW, EOS, PAD, PAD, vocab_size=VOCAB, sha256=digest, **options)


# --- fitting ----------------------------------------------------------------------------------------------------------


def test_a_prompt_is_padded_at_the_end_and_a_target_gets_the_end_token_then_padding(tmp_path):
    path = write_pairs(tmp_path / "p.npz", [[5, 6, 7], list(range(2, 2 + WINDOW))], [[9, 10], []])
    pairs = PromptPairs(path, WINDOW, EOS, PAD, PAD)
    prompts, targets = pairs.prompts([0, 1]), pairs.get([0, 1])
    assert prompts[0].tolist() == [5, 6, 7] + [PAD] * (WINDOW - 3)
    assert prompts[1].tolist() == list(range(2, 2 + WINDOW))  # a full prompt: no padding
    assert targets[0].tolist() == [9, 10, EOS] + [PAD] * (WINDOW - 3)
    assert targets[1].tolist() == [EOS] + [PAD] * (WINDOW - 1)  # an empty target: the end token alone
    assert pairs.successor_lengths([0, 1]).tolist() == [3, 1] and pairs.prompt_lengths([0, 1]).tolist() == [3, WINDOW]
    assert pairs.short_prompts.pad_token_id == PAD and pairs.short_count == 0 and pairs.full_count == 2
    # the prompt pad id is the model's, the target pad id the data's
    other = PromptPairs(path, WINDOW, EOS, PAD, 63 + 1)
    assert other.prompts([0])[0, 3] == 64 and other.get([0])[0, 3] == PAD


def test_a_target_padded_like_a_files_last_window_is_what_the_compressor_saw(dataset, trained_tokenizer, tmp_path):
    """The compressor has no padding mask; its training windows of a file's last chunk are the tokens, the file's end
    token, then pad. A fitted target is exactly such a window."""
    from ncm_train.data import open_windows

    data = copy.deepcopy(dataset["data"])
    data["window"] = {"mode": "story_start", "short_stories": "pad"}
    windows = open_windows(OmegaConf.create(data), "valid", WINDOW)
    short = next(i for i in range(len(windows)) if PAD in windows.get([i])[0])
    window = windows.get([short])[0].tolist()
    end = window.index(EOS)
    path = write_pairs(tmp_path / "p.npz", [[5]], [window[:end]])
    assert PromptPairs(path, WINDOW, EOS, PAD, PAD).get([0])[0].tolist() == window


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda p, t, k, w: (p[:1] + [list(range(2, 3 + WINDOW))], t, k, w), "prompts longer than the window"),
        (lambda p, t, k, w: (p, t[:1] + [list(range(2, 2 + WINDOW))], k, w), "targets longer than 15 tokens"),
        (lambda p, t, k, w: (p[:1] + [[]], t, k, w), "empty prompts"),
        (lambda p, t, k, w: (p, t, [0, 4], w), "kinds other than"),
        (lambda p, t, k, w: (p, t, k, [0.0, 0.0]), "not all 0"),
        (lambda p, t, k, w: (p, t, k, [1.0, -1.0]), ">= 0"),
        (lambda p, t, k, w: (p, [[4, EOS], [5]], k, w), "target of pair 0 holds 0"),
        (lambda p, t, k, w: ([[4], [5, PAD]], t, k, w), "prompt of pair 1 holds 1"),
        (lambda p, t, k, w: ([[4], [VOCAB]], t, k, w), "outside the tokenizer's vocabulary"),
    ],
)
def test_pairs_that_do_not_fit_the_window_or_hold_reserved_ids_are_refused(tmp_path, change, message):
    prompts, targets, kinds, weights = change([[4], [5]], [[6], [7]], [0, 1], [1.0, 1.0])
    path = write_pairs(tmp_path / "p.npz", prompts, targets, kinds, weights)
    with pytest.raises(ValueError, match=message):
        PromptPairs(path, WINDOW, EOS, PAD, PAD, vocab_size=VOCAB)


def test_a_file_missing_an_array_or_of_another_type_is_refused(tmp_path):
    path = write_pairs(tmp_path / "p.npz", [[4]], [[5]])
    arrays = dict(np.load(path))
    np.savez(tmp_path / "missing.npz", **{k: v for k, v in arrays.items() if k != "weight"})
    with pytest.raises(ValueError, match="lacks weight"):
        PromptPairs(tmp_path / "missing.npz", WINDOW, EOS, PAD, PAD)
    np.savez(tmp_path / "typed.npz", **{**arrays, "prompt_tokens": arrays["prompt_tokens"].astype(np.int32)})
    with pytest.raises(ValueError, match="prompt_tokens must be a 1-D uint16"):
        PromptPairs(tmp_path / "typed.npz", WINDOW, EOS, PAD, PAD)
    np.savez(tmp_path / "offsets.npz", **{**arrays, "target_offsets": np.array([0, 2], np.int64)})
    with pytest.raises(ValueError, match="target_offsets must rise"):
        PromptPairs(tmp_path / "offsets.npz", WINDOW, EOS, PAD, PAD)


# --- the manifest -----------------------------------------------------------------------------------------------------


def test_the_manifest_digest_is_checked_before_the_pairs_are_read(tmp_path):
    root = make_pairs_dir(tmp_path / "pairs", train=8, valid=4)
    path, digest = verify_pairs_file(root, "train")
    assert path.name == "pairs_train.npz" and len(digest) == 64
    write_pairs(root / "pairs_train.npz", *random_pairs(5, 8))  # changed after the manifest was written
    with pytest.raises(ValueError, match="does not match manifest.json"):
        verify_pairs_file(root, "train")
    (root / MANIFEST_FILE).write_text(json.dumps({"counts": {"train": 8}}))
    with pytest.raises(ValueError, match="records no SHA-256 for pairs_train.npz"):
        verify_pairs_file(root, "train")
    (root / MANIFEST_FILE).unlink()
    with pytest.raises(FileNotFoundError, match="no manifest.json"):
        verify_pairs_file(root, "valid")


@pytest.mark.parametrize(
    "layout",
    [
        lambda d: {"files": {"pairs_train.npz": {"sha256": d, "count": 8}}},
        lambda d: {"sha256": {"pairs_train.npz": d}, "counts": {"train": 8}},
        lambda d: {"splits": [{"split": "train", "file": "out/pairs_train.npz", "sha256": d}]},
        lambda d: {"pairs_train.npz": d.upper()},
    ],
    ids=["files", "sha256 map", "list of files", "flat"],
)
def test_the_manifest_digest_is_found_in_the_common_layouts(layout):
    digest = "ab" * 32
    assert manifest_sha256(layout(digest), "pairs_train.npz") == digest
    assert manifest_sha256(layout(digest), "pairs_validation.npz") is None


# --- weighted sampling ------------------------------------------------------------------------------------------------


def test_pairs_are_drawn_by_weight_statelessly_and_never_with_weight_zero(tmp_path):
    weights = [0.0, 1.0, 3.0, 0.0, 6.0, 0.0]
    path = write_pairs(tmp_path / "p.npz", [[4]] * 6, [[5]] * 6, weights=weights)
    pairs = PromptPairs(path, WINDOW, EOS, PAD, PAD, update_batch=64)
    first = pairs.update_indices(7, 3)
    assert np.array_equal(first, pairs.update_indices(7, 3)) and len(first) == 64
    assert not np.array_equal(first, pairs.update_indices(7, 4)) and not np.array_equal(
        first, pairs.update_indices(8, 3)
    )
    many = np.concatenate([pairs.update_indices(7, step) for step in range(400)])
    counts = np.bincount(many, minlength=6) / len(many)
    assert counts[[0, 3, 5]].sum() == 0
    assert np.allclose(counts[[1, 2, 4]], [0.1, 0.3, 0.6], atol=0.01)
    assert np.array_equal(pairs.sample_indices(7, 0, 2, 16), pairs.sample_indices(7, 0, 2, 16))
    assert set(pairs.sample_indices(7, 0, 2, 1000).tolist()) == {1, 2, 4}


def test_the_evaluation_set_spreads_over_the_file_and_each_pair_is_its_own_story(tmp_path):
    prompts, targets, _ = random_pairs(3, 90)
    path = write_pairs(tmp_path / "p.npz", prompts, targets, [i // 30 for i in range(90)])  # sorted by kind
    pairs = PromptPairs(path, WINDOW, EOS, PAD, PAD)
    chosen = pairs.evaluation_indices(10)
    assert chosen[0] == 0 and chosen[-1] == len(pairs) - 1 and len(chosen) == 10
    assert set(pairs.kinds(chosen).tolist()) == {0, 1, 2}
    assert np.array_equal(pairs.stories(chosen), chosen) and len(pairs.evaluation_indices(0)) == len(pairs)


# --- config -----------------------------------------------------------------------------------------------------------


def test_the_config_gates_pairs_from_files(dataset, trained_tokenizer, tmp_path, pairs_dir):
    config = pairs_config(dataset, tmp_path / "run", trained_tokenizer["path"], pairs_dir)
    assert split_data_file(config, "valid").name == "pairs_validation.npz"
    raw = OmegaConf.to_container(config)
    for change, message in [
        (lambda c: c["continuation"].update(enabled=False), "needs continuation.enabled"),
        (lambda c: c["model"].update(prefix_pad_token_id=None), "needs model.prefix_pad_token_id"),
        (lambda c: c["data"].update(pad_token_id=None), "needs data.pad_token_id"),
        (lambda c: c["continuation"].update(short_prompt_fraction=0.5, min_prompt_tokens=4), "must be 0"),
    ]:
        broken = copy.deepcopy(raw)
        change(broken)
        with pytest.raises(ValueError, match=message):
            finalize_config(broken)


def test_the_m21_recipe_fine_tunes_the_continuation_model_and_keeps_its_batch_on_any_gpu():
    config = load_config("configs/ruby/generator_m21.yaml")
    base = load_config("configs/ruby/generator_continuation.yaml")
    assert OmegaConf.to_container(config.model) == OmegaConf.to_container(base.model)  # init_from needs the same model
    assert config.data.pairs_dir and config.data.codes_dir and config.continuation.short_prompt_fraction == 0
    assert config.train.max_steps == 5000 and config.train.global_batch_size == 1024
    assert config.train.lr.peak == 1e-4 and config.train.lr.shape == "cosine" and config.train.lr.warmup_steps <= 200
    assert config.train.init_from and config.train.init_from_weights == "ema"
    assert config.train.ema.enabled and config.train.ema.decay == 0.999 and config.train.ema.device == "cpu"
    assert config.checkpoint.every_steps == 250 and config.train.precision == "auto"
    assert accumulation_steps(config) == 64  # RTX 4070: 16 x 64
    assert accumulation_steps(load_config("configs/ruby/generator_m21.yaml", ["train.batch_size=64"])) == 16  # 5090


# --- training ---------------------------------------------------------------------------------------------------------


def test_a_pairs_run_trains_on_masked_prompts_and_reports_every_kind(dataset, trained_tokenizer, tmp_path, pairs_dir):
    config = pairs_config(dataset, tmp_path / "run", trained_tokenizer["path"], pairs_dir)
    config.eval.every_steps = 3
    trainer = GeneratorTrainer(config)
    assert isinstance(trainer.train_windows, PromptPairs) and trainer.mask_prompts and trainer.draws_per_update
    prompts, targets, replacements = trainer.host_batch(1, 0, 8)
    indices = trainer.train_windows.update_indices(7, 1)[:8]
    assert np.array_equal(prompts.numpy(), trainer.train_windows.prompts(indices))
    assert np.array_equal(targets.numpy(), trainer.train_windows.get(indices))
    # the loss is the model's own forward with the prompt padding masked
    trainer.model.eval()
    loss, _ = trainer.micro_batch_loss((prompts, targets, replacements), 1, 0)
    from ncm_train.conditioning import generator_inputs
    from ncm_train.losses import generator_loss

    inputs, wanted = generator_inputs(
        trainer.vqvae, trainer.model, targets, EOS, trainer.rates, None, None, replacements, prompts=prompts
    )
    with torch.no_grad():
        logits = trainer.model(inputs, prefix_pad_mask=prompts == PAD)
    assert torch.allclose(loss, generator_loss(logits, wanted, trainer.weights)[0], atol=1e-6)
    trainer.model.train()
    assert trainer.fit()["step"] == 6
    evaluation = records(tmp_path / "run", "eval")[-1]
    assert set(evaluation["valid_cross_entropy_by_kind"]) == {"function", "repair", "continuation"}
    assert sum(evaluation["valid_windows_by_kind"].values()) == evaluation["valid_windows"] == 24
    assert evaluation["valid_mismatched_cross_entropy"] > 0


def _run(dataset, trained_tokenizer, run_dir, pairs_dir, **train):
    config = pairs_config(dataset, run_dir, trained_tokenizer["path"], pairs_dir, model={"dropout": 0.0}, **train)
    return config


def test_micro_batches_of_4_accumulate_to_the_update_of_one_batch_of_8(dataset, trained_tokenizer, tmp_path, pairs_dir):
    """The pairs and corruption of an update are drawn for the whole update: 2 x 4 trains what 1 x 8 trains (dropout
    off; the sums differ in rounding only)."""
    trained = {}
    for batch in (4, 8):
        config = _run(
            dataset,
            trained_tokenizer,
            tmp_path / f"b{batch}",
            pairs_dir,
            batch_size=batch,
            global_batch_size=8,
            max_steps=4,
        )
        trainer = GeneratorTrainer(config)
        assert trainer.accumulation == 8 // batch
        if batch == 4:
            split = torch.cat([trainer.host_batch(2, micro, 4)[2] for micro in range(2)])
        else:
            assert torch.equal(trainer.host_batch(2, 0, 8)[2], split)  # the same corruption draws
        trainer.fit()
        trained[batch] = trainer
    for name, tensor in trained[8].model.state_dict().items():
        assert torch.allclose(tensor, trained[4].model.state_dict()[name], atol=1e-5, rtol=1e-4), name
    a, b = records(tmp_path / "b4"), records(tmp_path / "b8")
    assert [round(r["loss"], 4) for r in a] == [round(r["loss"], 4) for r in b]


@pytest.mark.parametrize("cached", [False, True], ids=["encoded per batch", "codes cache"])
def test_a_resumed_pairs_run_reproduces_the_uninterrupted_run(dataset, trained_tokenizer, tmp_path, pairs_dir, cached):
    codes = None
    if cached:
        codes = tmp_path / "codes"
        encode_for_config(
            pairs_config(dataset, tmp_path / "x", trained_tokenizer["path"], pairs_dir),
            ("train",),
            out=codes,
            device="cpu",
        )

    def make(run_dir, resume=False):
        config = pairs_config(dataset, run_dir, trained_tokenizer["path"], pairs_dir)
        config.data.codes_dir = None if codes is None else str(codes)
        return GeneratorTrainer(config, resume=resume)

    straight = make(tmp_path / "straight")
    assert straight.fit()["step"] == 6
    first_half = make(tmp_path / "resumed")
    interrupt_after(first_half, 3)
    with pytest.raises(Interrupted):
        first_half.fit()
    resumed = make(tmp_path / "resumed", resume=True)
    assert resumed.step == 3 and resumed.fit()["step"] == 6
    assert_same_run(resumed, straight, tmp_path / "resumed", tmp_path / "straight")


def test_a_run_resumed_with_another_micro_batch_keeps_the_pairs_of_every_update(
    dataset, trained_tokenizer, tmp_path, pairs_dir, capsys
):
    """Started at batch 8 (the big GPU), continued at batch 4 (the small one): the same global batch, pairs and
    corruption; without dropout the weights end as an uninterrupted run at batch 8 within rounding."""
    straight = GeneratorTrainer(_run(dataset, trained_tokenizer, tmp_path / "straight", pairs_dir))
    straight.fit()
    first = GeneratorTrainer(_run(dataset, trained_tokenizer, tmp_path / "moved", pairs_dir))
    interrupt_after(first, 3)
    with pytest.raises(Interrupted):
        first.fit()
    capsys.readouterr()
    moved = GeneratorTrainer(_run(dataset, trained_tokenizer, tmp_path / "moved", pairs_dir, batch_size=4), resume=True)
    assert "windows of every update stay the same" in capsys.readouterr().out
    assert moved.accumulation == 4 and moved.fit()["step"] == 6
    for name, tensor in straight.model.state_dict().items():
        assert torch.allclose(tensor, moved.model.state_dict()[name], atol=1e-5, rtol=1e-4), name


# --- the codes cache --------------------------------------------------------------------------------------------------


def test_cached_target_codes_train_bit_for_bit_like_encoding_them(dataset, trained_tokenizer, tmp_path, pairs_dir):
    config = pairs_config(dataset, tmp_path / "plain", trained_tokenizer["path"], pairs_dir)
    config.eval.every_steps = 3
    results = encode_for_config(config, ("train", "valid"), out=tmp_path / "codes", device="cpu")
    assert [r["count"] for r in results] == [96, 24]
    header = json.loads((tmp_path / "codes" / "train.json").read_text())
    assert header["window"]["mode"] == "prompt_pairs" and header["data"]["path"].endswith("pairs_train.npz")
    assert header["data"]["sha256"] == verify_pairs_file(pairs_dir, "train")[1]
    cached_config = copy.deepcopy(config)
    cached_config.run_dir, cached_config.data.codes_dir = str(tmp_path / "cached"), str(tmp_path / "codes")
    plain, cached = GeneratorTrainer(config), GeneratorTrainer(cached_config)
    assert cached.train_codes is not None and cached.valid_codes is not None
    plain.fit()
    cached.fit()
    for event in ("train", "eval"):
        for x, y in zip(records(tmp_path / "plain", event), records(tmp_path / "cached", event), strict=True):
            for key in ("loss", "grad_norm", "valid_cross_entropy", "valid_cross_entropy_by_kind"):
                assert x.get(key) == y.get(key), (event, key)
    for name, tensor in plain.model.state_dict().items():
        assert torch.equal(tensor, cached.model.state_dict()[name]), name


def test_a_cache_of_another_npz_or_compressor_is_refused(dataset, trained_tokenizer, tmp_path):
    root = make_pairs_dir(tmp_path / "pairs", train=16, valid=8)
    config = pairs_config(dataset, tmp_path / "run", trained_tokenizer["path"], root)
    encode_for_config(config, ("train",), out=tmp_path / "codes", device="cpu")
    config.data.codes_dir = str(tmp_path / "codes")
    GeneratorTrainer(config)  # fits
    # the same number of pairs, other targets: a new npz and manifest
    write_pairs(root / "pairs_train.npz", *random_pairs(9, 16))
    write_manifest(root)
    with pytest.raises(ValueError, match="window starts_sha256|token file"):
        GeneratorTrainer(config)
    # a cache made with another compressor
    encode_for_config(config, ("train",), out=tmp_path / "codes2", device="cpu")
    header_path = tmp_path / "codes2" / "train.json"
    header = json.loads(header_path.read_text())
    header["tokenizer_fingerprint"] = "0" * 64
    header_path.write_text(json.dumps(header))
    config.data.codes_dir, config.run_dir = str(tmp_path / "codes2"), str(tmp_path / "run2")
    with pytest.raises(ValueError, match="tokenizer fingerprint"):
        GeneratorTrainer(config)


# --- export, continue, continue-eval ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pairs_export(dataset, trained_tokenizer, tmp_path_factory, pairs_dir):
    root = tmp_path_factory.mktemp("pairs-export")
    config = pairs_config(dataset, root / "run", trained_tokenizer["path"], pairs_dir, max_steps=2)
    GeneratorTrainer(config).fit()
    export(root / "export", generator_run=root / "run", data_samples=False)
    return {"config": config, "export": root / "export"}


def test_the_export_of_a_pairs_run_continues_and_is_measured_by_continue_eval(pairs_export):
    out = pairs_export["export"]
    inference = torch.load(out / "generator.pt", weights_only=True)["inference"]
    assert inference[SHORT_PROMPTS_KEY]["pairs_files"] is True
    assert not (out / "prompts.pickle").exists()  # --no-data-samples
    runtime = load_runtime(out, device="cpu")
    text = runtime.decode(list(range(10, 14)), cut_at_eos=False)
    result = continue_prompt(runtime, text, temperature=0)
    assert result["prompt_tokens"] == 4 and len(result["continuations"]) == 1
    measured = evaluate_export(out, pairs_export["config"], max_windows=8, greedy_windows=4, batch_size=4, device="cpu")
    assert measured["pairs"] == 24 and str(measured["short_pairs"]).startswith("not measured")
    assert measured["continuation"]["windows"] == 8 and measured["greedy"]["windows"] == 4
    assert set(measured["continuation"]["cross_entropy_by_kind"]) <= {"function", "repair", "continuation"}


def test_the_pairs_are_the_same_through_generator_windows(pairs_export, pairs_dir):
    pairs = generator_windows(pairs_export["config"], "valid", WINDOW)
    assert isinstance(pairs, PromptPairs) and len(pairs) == 24
    assert pairs.identity() == open_split(pairs_dir, "valid").identity()


# --- targets that go on, the best checkpoint, the real hand-over file -------------------------------------------------


def test_a_target_that_goes_on_is_a_full_window_without_an_end_token(tmp_path, monkeypatch):
    full = list(range(2, 2 + WINDOW))
    path = write_pairs(tmp_path / "p.npz", [[5], [7]], [[9, 10], full], complete=[1, 0])
    pairs = PromptPairs(path, WINDOW, EOS, PAD, PAD)
    targets = pairs.get([0, 1])
    assert targets[0].tolist() == [9, 10, EOS] + [PAD] * (WINDOW - 3)
    assert targets[1].tolist() == full  # no end token, no pad: a window from inside a file
    assert pairs.successor_lengths([0, 1]).tolist() == [3, WINDOW] and pairs.complete([0, 1]).tolist() == [1, 0]
    with pytest.raises(ValueError, match="complete targets longer than"):  # the end token needs its place
        PromptPairs(write_pairs(tmp_path / "q.npz", [[5]], [full], complete=[1]), WINDOW, EOS, PAD, PAD)
    with pytest.raises(ValueError, match=r"go on \(target_complete 0\) of other than 16 tokens.*first pair 1 \(15\)"):
        PromptPairs(
            write_pairs(tmp_path / "s.npz", [[5], [6]], [full, full[:-1]], complete=[0, 0]), WINDOW, EOS, PAD, PAD
        )
    with pytest.raises(ValueError, match="target_complete must hold"):
        PromptPairs(write_pairs(tmp_path / "r.npz", [[5]], [[6]], complete=[2]), WINDOW, EOS, PAD, PAD)
    # the fitting rule is part of the cache identity: codes fitted by another rule are never reused
    from ncm_train import pairs as pairs_module

    before = pairs.identity()["starts_sha256"]
    monkeypatch.setattr(pairs_module, "FIT_RULE", pairs_module.FIT_RULE - 1)
    assert pairs.identity()["starts_sha256"] != before


def test_the_best_score_is_the_kept_kinds_cross_entropy_of_the_average_weighted_by_pairs(
    dataset, trained_tokenizer, tmp_path, pairs_dir
):
    config = pairs_config(dataset, tmp_path / "run", trained_tokenizer["path"], pairs_dir)
    config.checkpoint.keep_best_kinds = ["function", "repair"]
    trainer = GeneratorTrainer(config)
    metrics = {
        "valid_cross_entropy_by_kind": {"function": 9.0, "repair": 9.0, "continuation": 0.0},
        "valid_cross_entropy_by_kind_ema": {"function": 1.0, "repair": 4.0, "continuation": 0.0},
        "valid_windows_by_kind": {"function": 2, "repair": 1, "continuation": 5},
    }
    assert trainer.best_score(metrics) == pytest.approx(2.0)
    del metrics["valid_cross_entropy_by_kind_ema"]
    assert trainer.best_score(metrics) == pytest.approx(9.0)
    raw = OmegaConf.to_container(config)
    for kinds in (["functions"], [], "function"):
        raw["checkpoint"]["keep_best_kinds"] = kinds
        with pytest.raises(ValueError, match="keep_best_kinds must be a list"):
            finalize_config(copy.deepcopy(raw))
    plain = OmegaConf.to_container(continuation_config(dataset["data"], tmp_path / "x", trained_tokenizer["path"]))
    plain["checkpoint"]["keep_best_kinds"] = ["function"]
    with pytest.raises(ValueError, match="needs data.pairs_dir"):
        finalize_config(plain)


def test_a_run_keeps_its_best_checkpoint_by_function_and_repair_loss(
    dataset, trained_tokenizer, tmp_path, pairs_dir, capsys
):
    config = pairs_config(dataset, tmp_path / "run", trained_tokenizer["path"], pairs_dir, ema={"enabled": True})
    config.checkpoint.keep_best_kinds = ["function", "repair"]
    config.eval.every_steps = 3
    trainer = GeneratorTrainer(config)
    trainer.fit()
    evals = records(tmp_path / "run", "eval")
    bests = records(tmp_path / "run", "best")
    scores = [trainer.best_score(record) for record in evals]
    assert len(evals) == 2 and bests and bests[0]["step"] == 3
    winner = scores.index(min(scores))  # the earlier one on a tie
    record = json.loads((tmp_path / "run" / "best" / "best.json").read_text())
    assert record["score"] == pytest.approx(min(scores)) and record["weights"] == "ema"
    assert record["step"] == evals[winner]["step"] and record["kinds"] == ["function", "repair"]
    saved = torch.load(tmp_path / "run" / "best" / "best.pt", weights_only=True, map_location="cpu")
    assert saved["step"] == record["step"]
    # a fresh start in the same run directory moves the earlier best aside
    import shutil

    shutil.rmtree(tmp_path / "run" / "checkpoints")
    GeneratorTrainer(config)
    assert (tmp_path / "run" / "best.1" / "best.json").is_file() and not (tmp_path / "run" / "best").exists()


def real_pairs_dir():
    import os
    from pathlib import Path

    found = Path(os.environ.get("NCM_M21_PAIRS_DIR", "data/ruby-m21"))
    return found if (found / "pairs_validation.npz").is_file() else None


@pytest.mark.skipif(real_pairs_dir() is None, reason="no M2.1 pairs (set NCM_M21_PAIRS_DIR, or data/ruby-m21)")
def test_the_real_validation_pairs_load_as_the_trainer_reads_them():
    """The hand-over file of the data builder (not in this repository): manifest, arrays and fitting. Only shapes
    and counts are checked; no text of it is read or kept."""
    root = real_pairs_dir()
    manifest = json.loads((root / MANIFEST_FILE).read_text())
    path, digest = verify_pairs_file(root, "valid")
    pairs = PromptPairs(path, 128, 0, 1, 1, vocab_size=8192, sha256=digest, update_batch=1024)
    with np.load(path) as npz:
        assert {"target_complete", "prompt_tokens", "target_tokens", "kind", "weight"} <= set(npz.files)
    kinds = pairs.kinds(np.arange(len(pairs)))
    counts = (manifest.get("splits", {}).get("validation") or {}).get("counts")
    if counts:
        assert [int((kinds == i).sum()) for i in range(3)] == [
            counts[k] for k in ("function", "repair", "continuation")
        ]
    everything = np.arange(len(pairs))
    complete = pairs.complete(everything)
    assert complete[kinds < 2].all()  # functions and repairs always end
    chosen = pairs.evaluation_indices(256)
    targets, lengths = pairs.get(chosen), pairs.target_lengths(chosen)
    ended = pairs.complete(chosen)
    assert targets.shape == (len(chosen), 128) and pairs.prompts(chosen).shape == (len(chosen), 128)
    assert all(targets[i, lengths[i]] == 0 for i in np.flatnonzero(ended))
    assert not (targets[~ended] == 0).any() and (lengths[~ended] == 128).all()
    draws = np.bincount(kinds[pairs.update_indices(0, 0, 100_000)], minlength=3) / 100_000
    assert np.allclose(draws, [0.6, 0.25, 0.15], atol=0.02)  # the builder's mix


def test_the_best_bar_travels_in_the_checkpoint_and_a_record_of_other_settings_is_moved_aside(
    dataset, trained_tokenizer, tmp_path, pairs_dir, capsys
):
    def make(max_steps, resume=False, **changes):
        config = pairs_config(
            dataset, tmp_path / "run", trained_tokenizer["path"], pairs_dir, ema={"enabled": True}, max_steps=max_steps
        )
        config.checkpoint.keep_best_kinds = ["function", "repair"]
        config.eval.every_steps = 3
        for key, value in changes.items():
            OmegaConf.update(config, key, value)
        return GeneratorTrainer(config, resume=resume)

    make(6).fit()
    record = json.loads((tmp_path / "run" / "best" / "best.json").read_text())
    assert record["kinds"] == ["function", "repair"] and record["weights"] == "ema" and record["max_windows"] == 32
    saved = torch.load(tmp_path / "run" / "checkpoints" / "step_00000006.pt", weights_only=False)["extra"]
    assert saved["best_checkpoint"]["step"] == 3  # the evaluation at 6 comes after that checkpoint is written
    # moved to another machine without best/: the bar comes from the checkpoint, with a warning
    import shutil

    shutil.rmtree(tmp_path / "run" / "best")
    capsys.readouterr()
    moved = make(9, resume=True)
    assert moved._best_bar() == saved["best_checkpoint"]
    assert "copy best/ from the machine the run came from" in capsys.readouterr().out
    # a best.json made under other settings (another evaluation set) is no bar: moved aside
    (tmp_path / "run" / "best").mkdir()
    (tmp_path / "run" / "best" / "best.json").write_text(json.dumps({**record, "max_windows": 999, "score": 0.0}))
    other = make(9, resume=True)
    assert other._best_bar() is None and (tmp_path / "run" / "best.1" / "best.json").is_file()
    other.fit()
    assert json.loads((tmp_path / "run" / "best" / "best.json").read_text())["max_windows"] == 32
    assert not list((tmp_path / "run" / "best").glob("*.tmp"))


def test_the_m21_benchmark_runs_on_pairs(dataset, trained_tokenizer, tmp_path, pairs_dir):
    """The docs ask for `ncm-train benchmark --check-grads` before the rental: it runs a pairs config."""
    from ncm_train.benchmark import run_benchmark

    config = pairs_config(dataset, tmp_path / "unused", trained_tokenizer["path"], pairs_dir)
    path = tmp_path / "m21.yaml"
    OmegaConf.save(config, path)
    (tmp_path / "bench").mkdir()
    results = run_benchmark(path, [], warmup=1, steps=2, profile_steps=0, run_dir=tmp_path / "bench")
    assert len(results) == 1 and not results[0].get("error"), results
