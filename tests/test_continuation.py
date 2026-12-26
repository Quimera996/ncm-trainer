"""Continuation: the window before as the generator's prefix, the next window as its output."""

import copy
import hashlib
import json
import os
import pickle
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from test_resume import Interrupted, assert_same_run, interrupt_after

from conftest import CODEBOOK, EOS, LEVELS, PAD, VOCAB, WINDOW, generator_config, tokenizer_config
from ncm_train.checkpoint import state_fingerprint
from ncm_train.cli import main
from ncm_train.codes_cache import encode_for_config
from ncm_train.conditioning import generator_inputs, inputs_from_codes, predicted_lengths, prompt_prefix
from ncm_train.config import LEGACY_VALUES, finalize_config, with_defaults
from ncm_train.continuation import (
    compare_tokens,
    continue_jsonl,
    continue_prompt,
    edit_distance,
    evaluate_export,
    heal_completion,
    load_runtime,
    prompt_seed,
    prompt_window,
    read_prompts,
    split_trailing_whitespace,
)
from ncm_train.data import (
    ShortPrompts,
    TokenWindows,
    WindowPairs,
    WindowSpec,
    generator_windows,
    line_end_tables,
    open_pairs,
    short_prompt_stats,
)
from ncm_train.evaluation import continuation_metrics, mismatched_indices, prompt_length_buckets
from ncm_train.export import SHORT_PROMPTS_KEY, ema_text, export
from ncm_train.generator_forward import GeneratorForward, head_logits, hidden_states, level_layout
from ncm_train.generator_trainer import GeneratorTrainer
from ncm_train.losses import generator_loss, per_position_cross_entropy
from ncm_train.tokenizer_trainer import TokenizerTrainer
from ncm_train.upstream import encode_codes
from ncm_train.weight_ema import CHECKPOINT_KEY as EMA_STATE_KEY

FIRST_LEVEL_HEAD = ["lm_head_l0.log_inv_T", "lm_head_l0.proj.weight"]
# the continuation block of a config that does not set it, and of a checkpoint from before the block
CONTINUATION_OFF = {"enabled": False, "min_successor_tokens": None, "short_prompt_fraction": 0.0,
                    "min_prompt_tokens": 16, "short_prompt_line_end": 0.9}


def continuation_config(data, run_dir, tokenizer_path, min_successor=4, model=None, **train):
    """The test generator as a continuation model: the window before is the prefix, the first level is predicted."""
    config = OmegaConf.to_container(generator_config({"data": data}, run_dir, tokenizer_path, **train))
    config["model"].update(prefix_len=WINDOW, predict_level0=True, context_length=2 * WINDOW, **(model or {}))
    config["continuation"] = {"enabled": True, "min_successor_tokens": min_successor}
    return finalize_config(config)


def records(run_dir, event="train"):
    lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    return [r for r in map(json.loads, lines) if r["event"] == event]


# --- pairs ---------------------------------------------------------------------------------------------------------


def stories(*lengths):
    """A stream of stories of these lengths (end token included); token i of the stream is 2 + i % 60."""
    total = sum(lengths)
    tokens = (2 + np.arange(total) % 60).astype(np.uint16)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    tokens[offsets[1:] - 1] = EOS
    return tokens, offsets


def test_pairs_are_a_full_prompt_window_and_the_window_after_it_in_one_story():
    tokens, offsets = stories(10, 40, 20, 52)  # windows of 8: 1, 5, 2 and 6 full windows (+ the rest)
    pairs = WindowPairs(tokens, offsets, 8, min_successor_tokens=3, pad_token_id=PAD)
    # story 40: successors 1..4 full; story 20: successor 1 full, successor 2 has 4 tokens (>= 3); story 52: 1..6
    assert len(pairs) == 4 + 2 + 6
    starts = pairs.starts(np.arange(len(pairs)))
    assert starts.tolist() == [18, 26, 34, 42, 58, 66, 78, 86, 94, 102, 110, 118]
    assert pairs.successor_lengths([5, 11]).tolist() == [4, 4]
    assert np.array_equal(pairs.prompts([0]), tokens[10:18][None].astype(np.int64))
    assert np.array_equal(pairs.get([0]), tokens[18:26][None].astype(np.int64))
    padded = pairs.get([5])[0]  # successor 2 of the 20-token story: its 4 last tokens (the end token last), then pad
    assert padded.tolist() == [*tokens[66:70].tolist(), PAD, PAD, PAD, PAD] and padded[3] == EOS
    assert np.array_equal(pairs.prompts([5])[0], tokens[58:66])
    # full successors only (the default), and two prompt windows (the data class takes more; configs take one)
    assert len(WindowPairs(tokens, offsets, 8)) == 4 + 1 + 5
    two = WindowPairs(tokens, offsets, 8, prompt_windows=2)
    assert len(two) == 3 + 0 + 4 and np.array_equal(two.prompts([0])[0], tokens[10:26])
    with pytest.raises(ValueError, match="needs data.pad_token_id"):
        WindowPairs(tokens, offsets, 8, min_successor_tokens=3)
    with pytest.raises(ValueError, match="No story holds"):
        WindowPairs(*stories(10, 12), 8)


def test_pairs_sample_statelessly_like_windows_and_have_an_identity_of_their_own():
    tokens, offsets = stories(*([40] * 50))
    pairs = WindowPairs(tokens, offsets, 8)
    windows = TokenWindows(tokens, WindowSpec(8, "story_start", "skip"), offsets)
    assert len(pairs) == 200 and len(windows) == 50
    # the same (seed, update, micro-batch) draws the same numbers as `TokenWindows` (over its own count)
    rng = np.random.default_rng(np.random.SeedSequence([3, 0, 5, 1]))
    assert np.array_equal(pairs.sample_indices(3, 5, 1, 16), rng.integers(0, 200, size=16))
    assert np.array_equal(pairs.sample(3, 5, 1, 16), pairs.get(pairs.sample_indices(3, 5, 1, 16)))
    assert pairs.identity()["mode"] == "story_pairs" and pairs.identity() != windows.identity()
    assert WindowPairs(tokens, offsets, 8, min_successor_tokens=4, pad_token_id=PAD).identity()["starts_sha256"] \
        != pairs.identity()["starts_sha256"]
    assert pairs.identity() == WindowPairs(tokens, offsets, 8).identity()
    assert list(pairs.evaluation_indices(5)) == [0, 1, 2, 3, 4]


def test_the_config_gates_continuation(dataset, trained_tokenizer, tmp_path):
    config = generator_config(dataset, tmp_path, trained_tokenizer["path"])
    assert config.continuation == CONTINUATION_OFF and config.train.init_from is None
    raw = OmegaConf.to_container(config)
    raw["continuation"]["enabled"] = True
    with pytest.raises(ValueError, match="predict_level0: true"):
        finalize_config(raw)
    raw["model"]["predict_level0"] = True
    raw["data"]["window"]["mode"] = "stream_chunks"
    with pytest.raises(ValueError, match="story_start"):
        finalize_config(raw)
    raw["data"]["window"]["mode"] = "story_start"
    with pytest.raises(ValueError, match="model.prefix_len .1. must equal the window length"):
        GeneratorTrainer(finalize_config(raw))
    with pytest.raises(ValueError, match="min_successor_tokens must be at least 1"):
        continuation_config(dataset["data"], tmp_path, trained_tokenizer["path"], min_successor=0)
    # the trainer refuses a conditional model without continuation, as before
    raw = OmegaConf.to_container(generator_config(dataset, tmp_path, trained_tokenizer["path"]))
    raw["model"]["prefix_len"] = WINDOW
    with pytest.raises(NotImplementedError, match="prefix_len != 1"):
        GeneratorTrainer(finalize_config(raw))
    # checkpoints of the code before continuation resume as continuation off
    assert LEGACY_VALUES["generator"]["continuation.enabled"] is False
    filled = with_defaults({"train": {"max_steps": 5}}, "generator")
    assert filled["continuation"] == CONTINUATION_OFF
    assert filled["train"]["init_from"] is None


# --- prefix and mask ------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def model(dataset, trained_tokenizer, tmp_path_factory):
    trainer = GeneratorTrainer(continuation_config(dataset["data"], tmp_path_factory.mktemp("built"),
                                                   trained_tokenizer["path"]))
    return trainer


def test_the_prefix_is_the_prompt_and_the_targets_are_every_level(model):
    vqvae, generator, pairs = model.vqvae, model.model, model.train_windows
    assert model.predicted_lengths == LEVELS and model.positions_per_window == sum(LEVELS)
    indices = np.arange(6)
    prompts, successors = (torch.from_numpy(pairs.prompts(indices)), torch.from_numpy(pairs.get(indices)))
    inputs, targets = generator_inputs(vqvae, generator, successors, EOS, prompts=prompts)
    width = vqvae.embed_dim
    assert inputs.shape == (6, WINDOW + sum(LEVELS[1:]), width) and targets.shape == (6, sum(LEVELS))
    assert torch.equal(targets, encode_codes(vqvae, successors))
    assert torch.equal(inputs[:, :WINDOW], vqvae.encoder.wte(prompts).float())  # raw_token_prefix
    assert torch.equal(inputs[:, WINDOW:], vqvae.vq.idx_to_ncm_input(targets).float())
    with pytest.raises(ValueError, match=r"prompts must be \[batch, 16\]"):
        prompt_prefix(vqvae, generator, prompts[:, :4])
    generator.eval()
    logits = generator(inputs)
    assert logits.shape == (6, sum(LEVELS), CODEBOOK)


def test_the_prefix_can_be_the_tokenizer_encoder_output(dataset, trained_tokenizer, tmp_path):
    config = continuation_config(dataset["data"], tmp_path, trained_tokenizer["path"], max_steps=2,
                                 model={"raw_token_prefix": False})
    trainer = GeneratorTrainer(config)
    pairs, vqvae = trainer.train_windows, trainer.vqvae
    prompts = torch.from_numpy(pairs.prompts(np.arange(3)))
    inputs, _ = generator_inputs(vqvae, trainer.model, torch.from_numpy(pairs.get(np.arange(3))), EOS, prompts=prompts)
    assert torch.equal(inputs[:, :WINDOW], vqvae.encode_z(prompts).float())
    assert trainer.fit()["step"] == 2


def test_the_prefix_is_seen_by_every_level_and_no_level_sees_its_own_codes(model):
    """The mask: the prompt is visible to every level (changing it changes every level's logits); the first level is
    predicted from the prompt alone, and level k from the prompt and the levels before it, so changing the codes of
    level k (the input of level k + 1 onwards) leaves levels 1..k as they were, in the model's own forward and in
    level-by-level attention."""
    vqvae, generator, pairs = model.vqvae, model.model.eval(), model.train_windows
    layout = level_layout(generator)
    assert layout.prefix == WINDOW and layout.segments[0] == (WINDOW, WINDOW + LEVELS[1])
    mask = layout.dense_mask()[0, 0]
    assert (mask[WINDOW:, :WINDOW] == 0).all() and (mask[:WINDOW, WINDOW:] == -torch.inf).all()
    indices = np.arange(4)
    prompts, codes = torch.from_numpy(pairs.prompts(indices)), encode_codes(vqvae, torch.from_numpy(pairs.get(indices)))
    level = GeneratorForward(generator, torch.device("cpu"), attention="level", conditional=True)
    bounds = np.cumsum([0, *LEVELS])
    for forward in (generator, level):
        base = forward(inputs_from_codes(vqvae, generator, codes, EOS, prompts))
        other_prompt = forward(inputs_from_codes(vqvae, generator, codes, EOS, prompts.roll(1, 0)))
        for k in range(len(LEVELS)):
            span = slice(bounds[k], bounds[k + 1])
            assert not torch.allclose(base[:, span], other_prompt[:, span]), k
        for k in range(len(LEVELS) - 1):
            changed = codes.clone()
            changed[:, bounds[k] : bounds[k + 1]] = (changed[:, bounds[k] : bounds[k + 1]] + 1) % CODEBOOK
            out = forward(inputs_from_codes(vqvae, generator, changed, EOS, prompts))
            assert torch.allclose(out[:, : bounds[k + 1]], base[:, : bounds[k + 1]], atol=1e-6), k
            assert not torch.allclose(out[:, bounds[k + 1] :], base[:, bounds[k + 1] :]), k


@pytest.mark.parametrize("training", [True, False], ids=["train mode", "eval mode"])
def test_the_training_forward_with_a_prompt_is_the_models_forward(model, training):
    generator = model.model.train(training)
    x = torch.randn(3, WINDOW + sum(LEVELS[1:]), generator.transformer.wte.in_features)
    torch.manual_seed(3)
    expected = generator(x)
    torch.manual_seed(3)
    assert torch.equal(head_logits(generator, hidden_states(generator, x)), expected)
    torch.manual_seed(3)
    assert torch.equal(GeneratorForward(generator, torch.device("cpu"), conditional=True)(x), expected)
    generator.eval()
    results = []
    for layout in (None, level_layout(generator)):
        generator.zero_grad(set_to_none=True)
        hidden = hidden_states(generator, x, layout=layout)
        head_logits(generator, hidden).square().mean().backward()
        results.append((hidden.detach(), {n: p.grad.clone() for n, p in generator.named_parameters()}))
    assert torch.allclose(results[1][0], results[0][0], rtol=1e-5, atol=1e-6)
    for name, grad in results[0][1].items():
        assert torch.allclose(results[1][1][name], grad, rtol=1e-4, atol=1e-7), name
    generator.zero_grad(set_to_none=True)


# --- training ---------------------------------------------------------------------------------------------------------


# A 2-update run of the test generator with continuation off, computed with the code of 8d62e0c (before
# continuation) on macOS arm64, CPU, torch 2.15.0: CPU float results may differ on other machines or torch versions.
BEFORE_CONTINUATION = {
    "machine": ("darwin", "arm64", "2.15.0"),
    "tokenizer": "7877227667d963f430ca5b452d1f281a59f0113989af19e601b97c91ed9afafa",
    "losses": [2.827716827392578, 2.785959243774414],
    "grad_norms": [0.4131838083267212, 0.417779803276062],
    "weights": "ba6809c045f5bfa5a961d74b7a99d45911319a3df6f449ad637ce489250d74b1",
    "unigram": "49d9dfa946401a88479eeb09eba0cdac1b51286b6d6d7e6b2dd007a9d48393be",
}


def test_continuation_off_keeps_the_batches_and_checkpoints_of_before(dataset, trained_tokenizer, tmp_path):
    trainer = GeneratorTrainer(generator_config(dataset, tmp_path, trained_tokenizer["path"], max_steps=2))
    batch = trainer.host_batch(0, 0, 8)
    assert len(batch) == 2 and batch[0].shape == (8, WINDOW)  # windows and corruption, no prompts
    assert isinstance(trainer.train_windows, TokenWindows)
    trainer.fit()
    checkpoint = torch.load(sorted((tmp_path / "checkpoints").glob("*.pt"))[-1], weights_only=False)
    assert "init_from" not in checkpoint["extra"] and EMA_STATE_KEY not in checkpoint["extra"]
    if (sys.platform, platform.machine(), torch.__version__) != BEFORE_CONTINUATION["machine"]:
        pytest.skip(f"the numbers from before continuation were computed on {BEFORE_CONTINUATION['machine']}")
    tokenizer = torch.load(trained_tokenizer["path"], weights_only=True)["model"]
    assert state_fingerprint(tokenizer) == BEFORE_CONTINUATION["tokenizer"]  # the same input as then
    train = records(tmp_path)
    assert [r["loss"] for r in train] == BEFORE_CONTINUATION["losses"]
    assert [r["grad_norm"] for r in train] == BEFORE_CONTINUATION["grad_norms"]
    assert state_fingerprint(trainer.model.state_dict()) == BEFORE_CONTINUATION["weights"]
    assert state_fingerprint({"u": trainer.unigram}) == BEFORE_CONTINUATION["unigram"]


@pytest.mark.parametrize("options", [{}, {"level_attention": True}, {"loss_chunk_windows": 3}],
                         ids=["default attention", "level attention", "chunked loss"])
def test_a_resumed_continuation_run_reproduces_the_uninterrupted_run(dataset, trained_tokenizer, tmp_path, options):
    def make(run_dir, resume=False):
        return GeneratorTrainer(continuation_config(dataset["data"], run_dir, trained_tokenizer["path"], **options),
                                resume=resume)

    straight = make(tmp_path / "straight")
    batch = straight.host_batch(2, 1, 8)
    assert [part.shape for part in batch[:2]] == [(8, WINDOW), (8, WINDOW)]
    assert np.array_equal(batch[0].numpy(), straight.train_windows.prompts(
        straight.train_windows.sample_indices(7, 2, 1, 8)))
    assert straight.fit()["step"] == 6
    first_half = make(tmp_path / "resumed")
    interrupt_after(first_half, 3)
    with pytest.raises(Interrupted):
        first_half.fit()
    resumed = make(tmp_path / "resumed", resume=True)
    assert resumed.step == 3 and resumed.fit()["step"] == 6
    assert_same_run(resumed, straight, tmp_path / "resumed", tmp_path / "straight")


def test_codes_of_the_successor_windows_train_like_encoding_them(dataset, trained_tokenizer, tmp_path):
    config = continuation_config(dataset["data"], tmp_path / "plain", trained_tokenizer["path"])
    config.eval.every_steps = 3
    results = encode_for_config(config, ("train", "valid"), out=tmp_path / "codes", device="cpu")
    plain = GeneratorTrainer(config)
    assert [r["count"] for r in results] == [len(plain.train_windows), len(plain.valid_windows)]
    header = json.loads((tmp_path / "codes" / "train.json").read_text())
    assert header["window"]["mode"] == "story_pairs" and header["window"]["count"] == len(plain.train_windows)
    cached_config = copy.deepcopy(config)
    cached_config.run_dir, cached_config.data.codes_dir = str(tmp_path / "cached"), str(tmp_path / "codes")
    cached = GeneratorTrainer(cached_config)
    plain.fit()
    cached.fit()
    for event in ("train", "eval"):
        a, b = records(tmp_path / "plain", event), records(tmp_path / "cached", event)
        assert len(a) == len(b) > 0
        for x, y in zip(a, b, strict=True):
            for key in ("loss", "grad_norm", "valid_cross_entropy", "valid_mismatched_cross_entropy"):
                assert x.get(key) == y.get(key), (event, key)
    for name, tensor in plain.model.state_dict().items():
        assert torch.equal(tensor, cached.model.state_dict()[name]), name
    # codes of plain windows are never taken for pairs
    plain_codes = tmp_path / "plain-codes"
    encode_for_config(generator_config(dataset, tmp_path / "x", trained_tokenizer["path"]), ("train",),
                      out=plain_codes, device="cpu")
    cached_config.data.codes_dir, cached_config.run_dir = str(plain_codes), str(tmp_path / "wrong")
    with pytest.raises(ValueError, match="window mode"):
        GeneratorTrainer(cached_config)


def test_a_continuation_model_starts_from_an_unconditional_generator(dataset, trained_tokenizer, tmp_path, capsys):
    source = GeneratorTrainer(generator_config(dataset, tmp_path / "unconditional", trained_tokenizer["path"]))
    source.fit()
    config = continuation_config(dataset["data"], tmp_path / "continued", trained_tokenizer["path"],
                                 init_from=str(tmp_path / "unconditional"), max_steps=1)
    trainer = GeneratorTrainer(config)
    record = trainer.init_record
    assert record["new_keys"] == FIRST_LEVEL_HEAD
    assert record["own_buffers"] == ["attn_mask_for_masking", "lvl_1L"]  # never copied from the source
    assert "freshly initialised: lm_head_l0.log_inv_T, lm_head_l0.proj.weight" in capsys.readouterr().out
    for name, parameter in source.model.named_parameters():
        assert torch.equal(dict(trainer.model.named_parameters())[name], parameter), name
    trainer.fit()
    checkpoint = torch.load(next((tmp_path / "continued" / "checkpoints").glob("*.pt")), weights_only=False)
    assert checkpoint["extra"]["init_from"]["new_keys"] == FIRST_LEVEL_HEAD
    # an export works as a source too; another architecture or tokenizer is refused
    export(tmp_path / "export", generator_run=tmp_path / "unconditional")
    for source_path in (tmp_path / "export", tmp_path / "export" / "generator.pt"):
        config.run_dir, config.train.init_from = str(tmp_path / f"from-{source_path.name}"), str(source_path)
        assert GeneratorTrainer(config).init_record["new_keys"] == FIRST_LEVEL_HEAD
    for change, message in (({"n_embd": 64}, "n_embd 32 -> 64"), ({"n_layer": 3}, "n_layer 2 -> 3"),
                            ({"dropout": 0.0}, "dropout 0.1 -> 0.0")):
        other_model = OmegaConf.to_container(config)
        other_model["model"].update(change)
        other_model["run_dir"] = str(tmp_path / f"other-{message.split()[0]}")
        with pytest.raises(ValueError, match=f"is another model: {message}"):
            GeneratorTrainer(finalize_config(other_model))
    other = tmp_path / "other.pt"
    checkpoint["extra"]["tokenizer_fingerprint"] = "0" * 64
    torch.save(checkpoint, other)
    config.run_dir, config.train.init_from = str(tmp_path / "other-run"), str(other)
    with pytest.raises(ValueError, match="another tokenizer"):
        GeneratorTrainer(config)


# --- conditioning works: a toy corpus --------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """8 two-window stories (A_t, then B_t, then the end token), each told many times; a tokenizer trained on them
    and a continuation model trained to write B_t after A_t, and the end token (then padding) after B_t."""
    root = tmp_path_factory.mktemp("toy")
    rng = np.random.default_rng(3)
    templates = [(rng.integers(2, VOCAB, WINDOW), rng.integers(2, VOCAB, WINDOW)) for _ in range(8)]

    def stream(count, seed):
        order = np.random.default_rng(seed).integers(0, len(templates), count)
        parts = [np.concatenate([*templates[i], [EOS]]) for i in order]
        return np.concatenate(parts).astype(np.uint16), np.arange(count + 1) * (2 * WINDOW + 1)

    train, offsets = stream(400, 0)
    valid, _ = stream(64, 1)
    train.tofile(root / "train.bin")
    valid.tofile(root / "valid.bin")
    np.save(root / "train_offsets.npy", offsets)
    vocabulary = {EOS: b"<|endoftext|>", PAD: b"<|pad|>", **{i: bytes([i + 30]) for i in range(2, VOCAB)}}
    (root / "bpe_vocab.pickle").write_bytes(pickle.dumps(vocabulary))
    (root / "bpe_merges.pickle").write_bytes(pickle.dumps([]))
    data = {"train_bin": str(root / "train.bin"), "valid_bin": str(root / "valid.bin"), "dtype": "uint16",
            "train_offsets": str(root / "train_offsets.npy"), "valid_offsets": None, "eos_token_id": EOS,
            "pad_token_id": PAD, "window": {"mode": "stream_random", "short_stories": "skip"}}
    tokenizer = tokenizer_config({"root": root, "data": data}, root / "tokenizer", max_steps=800,
                                 lr={"peak": 3e-3, "floor": 1e-4, "warmup_steps": 10, "shape": "constant"})
    tokenizer.checkpoint.every_steps = 0
    TokenizerTrainer(tokenizer).fit()
    data["window"]["mode"] = "story_start"
    config = continuation_config(data, root / "continuation", root / "tokenizer.pt", min_successor=1,
                                 max_steps=500, corruption={"start": 0.0, "end": 0.0},
                                 lr={"peak": 3e-3, "floor": 3e-4, "warmup_steps": 10, "shape": "cosine"})
    config.tokenizer.path = str(root / "export" / "tokenizer.pt")
    config.log.every_steps, config.checkpoint.every_steps = 100, 0
    export(root / "export", tokenizer_run=root / "tokenizer")
    trainer = GeneratorTrainer(config)
    windows = np.stack([window for pair in templates for window in pair])
    assert torch.equal(trainer.vqvae.decode(encode_codes(trainer.vqvae, torch.from_numpy(windows))).argmax(-1),
                       torch.from_numpy(windows))  # the toy tokenizer reconstructs every window exactly
    trainer.fit()
    return {"root": root, "trainer": trainer, "config": config, "data": data}


def test_a_toy_model_learns_to_write_the_window_its_prompt_calls_for(toy):
    trainer = toy["trainer"]
    generator, vqvae, pairs = trainer.model.eval(), trainer.vqvae, trainer.valid_windows
    indices = pairs.evaluation_indices(64)
    prompts, truth = torch.from_numpy(pairs.prompts(indices)), encode_codes(vqvae, torch.from_numpy(pairs.get(indices)))
    assert len({tuple(row) for row in truth.tolist()}) == 9  # 8 second windows and the end: different codes
    greedy = {"temperature": 0, "top_k": 0, "top_p": 1.0, "use_kv_cache": True}
    given = generator.generate(None, prompts, **greedy)
    mismatched = generator.generate(None, prompts.roll(1, 0), **greedy)
    exact = (given == truth).all(dim=1).float().mean().item()
    chance = (mismatched == truth).all(dim=1).float().mean().item()
    assert exact >= 0.9 and chance <= 0.3, (exact, chance)
    metrics = trainer.evaluate()
    assert metrics["valid_mismatched_cross_entropy"] > 10 * metrics["valid_cross_entropy"]


def test_greedy_generation_with_a_prompt_is_what_training_teaches(toy):
    """Upstream's generation with a prompt, level by level, picks the codes our one-pass training input makes the
    model pick again: training and sampling build the same prefix and the same level inputs."""
    trainer = toy["trainer"]
    generator, vqvae, pairs = trainer.model.eval(), trainer.vqvae, trainer.train_windows
    prompts = torch.from_numpy(pairs.prompts(np.arange(16)))
    generated = generator.generate(None, prompts, temperature=0, top_k=0, top_p=1.0, use_kv_cache=False)
    with torch.no_grad():
        logits = generator(inputs_from_codes(vqvae, generator, generated, EOS, prompts))
    assert torch.equal(logits.argmax(dim=-1), generated)


# --- export, continue, evaluate ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def exported(toy):
    out = toy["root"] / "export"
    export(out, generator_run=toy["root"] / "continuation")
    return out


def test_the_export_carries_validation_prompts_for_upstream(exported, toy):
    config = OmegaConf.load(exported / "config.yaml")
    assert config.data == {"test": "prompts.pickle", "test_refs": "references.pickle"}
    assert config.model.prefix_len == WINDOW and config.model.predict_level0
    assert OmegaConf.load(exported / "generation.yaml").data_dir == str(exported.resolve())
    prompts = pickle.loads((exported / "prompts.pickle").read_bytes())
    references = pickle.loads((exported / "references.pickle").read_bytes())
    pairs = toy["trainer"].valid_windows
    assert len(prompts) == len(references) == 16
    indices = pairs.evaluation_indices(16)
    assert prompts == pairs.prompts(indices).tolist()
    # each reference is its successor's real tokens (the end token included), not the padded window
    assert references == [row[:count].tolist() for row, count in zip(pairs.get(indices),
                                                                     pairs.successor_lengths(indices), strict=True)]
    assert any(len(reference) < WINDOW for reference in references)  # a cut reference is among them


def test_the_data_samples_are_flagged_and_can_be_left_out(toy, tmp_path, capsys):
    """prompts.pickle and references.pickle are real validation windows: the export says so, and
    --no-data-samples leaves them out (and the config entries that point at them)."""
    export(tmp_path / "with", generator_run=toy["root"] / "continuation")
    printed = capsys.readouterr().out
    assert "contain 16 windows of your validation data" in printed and "do not upload" in printed
    assert "--no-data-samples" in printed
    main(["export", "--out", str(tmp_path / "without"), "--generator-run", str(toy["root"] / "continuation"),
          "--no-data-samples"])
    printed = capsys.readouterr().out
    assert "windows of your validation data" not in printed and "no prompts.pickle" in printed
    without = tmp_path / "without"
    assert not (without / "prompts.pickle").exists() and not (without / "references.pickle").exists()
    assert not OmegaConf.load(without / "config.yaml").data
    assert "data_dir" not in OmegaConf.load(without / "generation.yaml")
    assert "prompts" not in (without / "generation.yaml").read_text()
    # the model is the same, and `continue` still works on it
    assert torch.load(without / "generator.pt", weights_only=False)["model"].keys() == \
        torch.load(tmp_path / "with" / "generator.pt", weights_only=False)["model"].keys()
    assert load_runtime(without, device="cpu") is not None
    with pytest.raises(ValueError, match="--no-data-samples is about a generator run"):
        export(tmp_path / "tokenizer-only", tokenizer_run=toy["root"] / "tokenizer", data_samples=False)


def test_no_data_samples_into_an_earlier_export_removes_its_prompts_and_references(toy, tmp_path, capsys):
    """An export with the data samples, then one with --no-data-samples into the same directory: the earlier
    prompts.pickle and references.pickle are deleted (those two names only), and the output says so."""
    out = tmp_path / "export"
    export(out, generator_run=toy["root"] / "continuation")
    assert (out / "prompts.pickle").is_file() and (out / "references.pickle").is_file()
    (out / "notes.txt").write_text("mine", encoding="utf-8")
    kept = sorted(path.name for path in out.iterdir() if path.name not in ("prompts.pickle", "references.pickle"))
    capsys.readouterr()
    main(["export", "--out", str(out), "--generator-run", str(toy["root"] / "continuation"), "--no-data-samples"])
    printed = capsys.readouterr().out
    assert f"removed prompts.pickle, references.pickle from {out}" in printed
    assert sorted(path.name for path in out.iterdir()) == kept  # nothing else deleted, nothing left staged
    assert (out / "notes.txt").read_text(encoding="utf-8") == "mine"
    # again: nothing left to delete, nothing said about it
    main(["export", "--out", str(out), "--generator-run", str(toy["root"] / "continuation"), "--no-data-samples"])
    assert "removed" not in capsys.readouterr().out


def test_upstream_generate_script_continues_the_exported_prompts(exported, upstream_root):
    environment = {**os.environ, "NCM_DEVICE": "cpu", "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        [sys.executable, "generate.py", "--config", str(exported / "generation.yaml"), "--samples", "2",
         "--batch-size", "2", "--temperature", "0", "--out", str(exported.parent / "samples.jsonl")],
        cwd=upstream_root, env=environment, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    samples = [json.loads(line) for line in (exported.parent / "samples.jsonl").read_text().splitlines()]
    assert len(samples) == 2 and all(len(s["prompt_ids"]) == WINDOW for s in samples)
    assert all(s["output"] == s["reference"] for s in samples)  # the toy model writes the right next window


def test_continue_writes_the_next_window_of_a_prompt(exported, baseline, toy, capsys, tmp_path):
    runtime = load_runtime(exported, device="cpu")
    pairs = toy["trainer"].valid_windows
    prompt_ids, truth = pairs.prompts([0])[0].tolist(), pairs.get([0])[0].tolist()
    text = runtime.decode(prompt_ids, cut_at_eos=False)
    assert runtime.tokenizer.pre_tokenizer.encode(text) == prompt_ids
    # a longer text: its last window is the prompt; the second window is the end token, where writing stops
    result = continue_prompt(runtime, runtime.decode([5]) + text, samples=2, windows=3, temperature=0)
    assert result["note"] is None and result["prompt_tokens"] == WINDOW + 1
    assert [sample["token_ids"] for sample in result["continuations"]] == [truth + [EOS]] * 2
    short = continue_prompt(runtime, text[:5], temperature=0)
    assert "fewer than the 16" in short["note"]
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(text + "\n", encoding="utf-8")  # the file's final line break is no part of the prompt
    main(["continue", "--checkpoint-dir", str(exported), "--prompt-file", str(prompt_file), "--temperature", "0",
          "--device", "cpu", "--out", str(tmp_path / "out.json")])
    assert f"[continuation 1] {runtime.decode(truth)}" in capsys.readouterr().out
    assert json.loads((tmp_path / "out.json").read_text())["continuations"][0]["token_ids"] == truth
    # an empty prompt is refused before sampling, as an empty prompt of a --prompts-jsonl file
    with pytest.raises(ValueError, match="^prompt is empty$"):
        continue_prompt(runtime, "")
    (tmp_path / "empty.txt").write_text("\n", encoding="utf-8")
    for source in (["--prompt", ""], ["--prompt-file", str(tmp_path / "empty.txt")]):
        with pytest.raises(SystemExit, match="^ncm-train continue: prompt is empty$"):
            main(["continue", "--checkpoint-dir", str(exported), *source, "--device", "cpu",
                  "--out", str(tmp_path / "empty.json")])
    assert not (tmp_path / "empty.json").exists()
    with pytest.raises(SystemExit, match="unconditional generator"):
        main(["continue", "--checkpoint-dir", str(toy["root"] / "baseline"), "--prompt", "x", "--device", "cpu"])


def test_an_export_whose_prompt_pad_id_is_not_the_tokenizers_pad_is_refused_at_load(exported, tmp_path):
    """model.prefix_pad_token_id set to another id than the tokenizer's pad: upstream masks every prompt position
    holding it, so prompts holding that id would be masked; refused when loaded, whatever the prompt."""
    moved = tmp_path / "export"
    shutil.copytree(exported, moved)
    config = OmegaConf.load(moved / "config.yaml")
    other = int(config.model.prefix_pad_token_id) + 1
    config.model.prefix_pad_token_id = other
    OmegaConf.save(config, moved / "config.yaml")
    with pytest.raises(ValueError, match=rf"model.prefix_pad_token_id \({other}\) is not the tokenizer's pad token"):
        load_runtime(moved, device="cpu")
    with pytest.raises(SystemExit, match=rf"model.prefix_pad_token_id \({other}\)"):
        main(["continue", "--checkpoint-dir", str(moved), "--prompt", "x", "--device", "cpu"])


def test_an_export_without_a_prompt_pad_id_continues_full_prompts_and_refuses_padded_ones(exported, toy, tmp_path):
    """model.prefix_pad_token_id unset: the export loads and a full-window prompt is continued as before; a prompt
    that needs padding is refused (it would not be masked), by `continue` and before any line of a prompts file."""
    moved = tmp_path / "export"
    shutil.copytree(exported, moved)
    config = OmegaConf.load(moved / "config.yaml")
    config.model.prefix_pad_token_id = None
    OmegaConf.save(config, moved / "config.yaml")
    runtime, reference = load_runtime(moved, device="cpu"), load_runtime(exported, device="cpu")
    pairs = toy["trainer"].valid_windows
    text = runtime.decode(pairs.prompts([0])[0].tolist(), cut_at_eos=False)
    result = continue_prompt(runtime, text, temperature=0)
    assert result["continuations"] == continue_prompt(reference, text, temperature=0)["continuations"]
    message = r"model.prefix_pad_token_id \(None\) is not the tokenizer's pad token .*short prompts would not be masked"
    with pytest.raises(ValueError, match=message):
        continue_prompt(runtime, text[:5], temperature=0)
    with pytest.raises(SystemExit, match=message):
        main(["continue", "--checkpoint-dir", str(moved), "--prompt", text[:5], "--device", "cpu"])
    prompts = toy_prompts(runtime, pairs)
    assert [record["name"] for record in continue_jsonl(runtime, prompts[:2], samples=1, temperature=0)] == \
        ["full_0", "full_1"]
    with pytest.raises(ValueError, match=message):
        continue_jsonl(runtime, prompts, samples=1, temperature=0)  # refused before the first record is asked for


@pytest.fixture(scope="module")
def baseline(toy):
    """An unconditional generator on the toy tokenizer, exported."""
    config = OmegaConf.to_container(generator_config({"data": toy["data"]}, toy["root"] / "unconditional",
                                                     toy["config"].tokenizer.path, max_steps=20))
    run = GeneratorTrainer(finalize_config(config))
    run.fit()
    export(toy["root"] / "baseline", generator_run=toy["root"] / "unconditional")
    return toy["root"] / "baseline"


def test_continue_eval_compares_with_the_prompt_a_mismatched_one_and_an_unconditional_model(exported, baseline, toy,
                                                                                            tmp_path):
    result = evaluate_export(exported, toy["config"], baseline=baseline, max_windows=32, greedy_windows=16,
                             batch_size=8, device="cpu")
    continuation, greedy = result["continuation"], result["greedy"]
    # which weights the two exports hold, as their generator.pt says: both toy runs had no weight EMA
    assert (result["weights"], result["weights_ema"]) == ("raw", None)
    assert (result["baseline"]["weights"], result["baseline"]["weights_ema"]) == ("raw", None)
    assert continuation["windows"] == 32 and greedy["windows"] == 16
    assert continuation["cross_entropy"] < 0.1 < continuation["mismatched_cross_entropy"]
    assert result["baseline"]["cross_entropy_after_first"] > continuation["cross_entropy_after_first"]
    assert result["baseline"]["first_level_unigram_cross_entropy"] >= 0
    assert greedy["continuation"]["exact_match"] >= 0.9 and greedy["continuation"]["edit_distance"] <= 0.1
    assert greedy["codec"]["token_accuracy"] >= greedy["continuation"]["token_accuracy"] - 0.05
    assert set(greedy["baseline"]) == {"exact_match", "token_accuracy", "edit_distance"}
    out = tmp_path / "eval.json"
    config_file = tmp_path / "config.yaml"
    config_file.write_text(OmegaConf.to_yaml(toy["config"]), encoding="utf-8")
    main(["continue-eval", "--checkpoint-dir", str(exported), "--config", str(config_file), "--max-windows", "8",
          "--greedy-windows", "4", "--device", "cpu", "--out", str(out)])
    assert json.loads(out.read_text())["greedy"]["windows"] == 4
    with pytest.raises(SystemExit, match="unconditional generator"):
        main(["continue-eval", "--checkpoint-dir", str(baseline), "--config", str(config_file), "--device", "cpu"])


def test_continue_eval_loads_the_baseline_it_is_given_and_refuses_a_missing_or_non_export_one(exported, baseline, toy,
                                                                                              tmp_path):
    """--baseline is an export directory or its generator file, loaded from exactly that file (not from a
    generator.pt beside it); a missing one or a file that is not an exported generator is a clean refusal."""
    settings = {"max_windows": 8, "greedy_windows": 4, "batch_size": 8, "device": "cpu"}
    by_directory = evaluate_export(exported, toy["config"], baseline=baseline, **settings)["baseline"]
    by_file = evaluate_export(exported, toy["config"], baseline=baseline / "generator.pt", **settings)["baseline"]
    # reported as given, with the file loaded from it
    assert (by_directory["checkpoint_dir"], by_directory["file"]) == (str(baseline), str(baseline / "generator.pt"))
    assert (by_file["checkpoint_dir"], by_file["file"]) == (str(baseline / "generator.pt"),) * 2
    assert {key: value for key, value in by_file.items() if key != "checkpoint_dir"} == \
        {key: value for key, value in by_directory.items() if key != "checkpoint_dir"}
    mixed = tmp_path / "mixed"  # the baseline under another name, beside the continuation model's generator.pt
    mixed.mkdir()
    shutil.copyfile(exported / "generator.pt", mixed / "generator.pt")
    shutil.copyfile(baseline / "generator.pt", mixed / "unconditional.pt")
    renamed = evaluate_export(exported, toy["config"], baseline=mixed / "unconditional.pt", **settings)["baseline"]
    assert (renamed["checkpoint_dir"], renamed["file"]) == (str(mixed / "unconditional.pt"),) * 2  # not mixed/
    assert {key: value for key, value in renamed.items() if key not in ("checkpoint_dir", "file")} == \
        {key: value for key, value in by_directory.items() if key not in ("checkpoint_dir", "file")}
    torch.save({"model": {}, "config": {}, "extra": {}}, tmp_path / "training.pt")  # a training checkpoint's keys
    (tmp_path / "empty").mkdir()
    refused = {tmp_path / "nowhere": "no generator.pt there", tmp_path / "empty": "no generator.pt there",
               tmp_path / "training.pt": "not an exported generator"}
    config_file = tmp_path / "config.yaml"
    config_file.write_text(OmegaConf.to_yaml(toy["config"]), encoding="utf-8")
    for given, message in refused.items():
        with pytest.raises(ValueError, match=message):
            evaluate_export(exported, toy["config"], baseline=given, **settings)
        with pytest.raises(SystemExit, match=f"^ncm-train continue-eval: --baseline .*{message}"):
            main(["continue-eval", "--checkpoint-dir", str(exported), "--config", str(config_file),
                  "--baseline", str(given), "--max-windows", "8", "--greedy-windows", "4", "--device", "cpu"])


def test_continue_eval_refuses_a_baseline_of_another_tokenizer_before_loading_its_weights(exported, baseline, toy,
                                                                                         tmp_path):
    """A baseline trained on another tokenizer is refused by its fingerprint before its weights are loaded: its
    weights may not even fit the model built on this tokenizer (here an extra key a strict load would refuse)."""
    checkpoint = torch.load(baseline / "generator.pt", map_location="cpu", weights_only=False)
    checkpoint["inference"]["tokenizer_fingerprint"] = "0" * 64
    checkpoint["model"]["not_in_this_model"] = torch.zeros(1)
    torch.save(checkpoint, tmp_path / "other.pt")
    with pytest.raises(ValueError, match=r"--baseline .*other\.pt was trained on another tokenizer than"):
        evaluate_export(exported, toy["config"], baseline=tmp_path / "other.pt", max_windows=8, greedy_windows=4,
                        batch_size=8, device="cpu")


def test_token_comparison_counts_the_reference_tokens_only():
    assert edit_distance([1, 2, 3], [1, 3]) == 1 and edit_distance([], [4, 5]) == 2
    generated = np.array([[5, 6, EOS, 9], [5, 7, 8, 9]])
    reference = np.array([[5, 6, EOS, PAD], [5, 6, 7, 8]])
    result = compare_tokens(generated, reference, np.array([3, 4]), EOS)
    assert result["exact_match"] == 0.5 and result["token_accuracy"] == pytest.approx(4 / 7)
    assert result["edit_distance"] == pytest.approx((0 + 2 / 4) / 2)


def test_the_tinystories_recipe_is_the_short_recipe_with_a_prompt_prefix():
    from ncm_train.config import load_config
    from ncm_train.upstream import REPO_ROOT

    recipe = load_config(REPO_ROOT / "configs/tinystories/generator_continuation.yaml")
    ablation = load_config(REPO_ROOT / "configs/tinystories/generator_ablation.yaml")
    assert (recipe.train.max_steps, recipe.train.global_batch_size) == (10000, 1024)
    # full prompts only: TinyStories has no short prompts to serve (its stories are told from their start)
    assert recipe.continuation == {**CONTINUATION_OFF, "enabled": True, "min_successor_tokens": 32}
    assert (recipe.model.prefix_len, recipe.model.predict_level0, recipe.model.context_length) == (128, True, 256)
    assert recipe.train.init_from == "runs/tinystories/generator"
    assert recipe.export_eval == {}  # Gen. PPL samples unconditionally: not for a continuation model
    assert recipe.train.ema == {"enabled": True, "decay": 0.999, "warmup": True, "device": "cpu"}
    plain = OmegaConf.to_container(recipe)
    other = OmegaConf.to_container(ablation)
    for config in (plain, other):
        for key in ("run_dir", "continuation", "export_eval"):
            config.pop(key)
        for key in ("prefix_len", "predict_level0", "context_length"):
            config["model"].pop(key)
        for key in ("init_from", "batch_size", "ema"):
            config["train"].pop(key)
    assert plain == other  # everything else is the short recipe's


def test_init_from_refuses_a_shallower_source_that_records_no_config(dataset, trained_tokenizer, tmp_path):
    """Without a recorded config the weights decide: a 2-layer source never fills a 3-layer model."""
    GeneratorTrainer(generator_config(dataset, tmp_path / "source", trained_tokenizer["path"], max_steps=1)).fit()
    checkpoint = torch.load(next((tmp_path / "source" / "checkpoints").glob("*.pt")), weights_only=False)
    del checkpoint["config"]
    torch.save(checkpoint, tmp_path / "bare.pt")
    deeper = continuation_config(dataset["data"], tmp_path / "deeper", trained_tokenizer["path"],
                                 model={"n_layer": 3}, init_from=str(tmp_path / "bare.pt"))
    with pytest.raises(ValueError, match=r"lacks weights of this model: transformer\.blocks\.2\."):
        GeneratorTrainer(deeper)


def test_init_from_copies_no_buffer_and_checks_the_level_layout_again(dataset, trained_tokenizer, tmp_path,
                                                                      monkeypatch):
    GeneratorTrainer(generator_config(dataset, tmp_path / "source", trained_tokenizer["path"], max_steps=1)).fit()
    path = next((tmp_path / "source" / "checkpoints").glob("*.pt"))
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["model"]["attn_mask_for_masking"].zero_()  # a source whose buffers are wrong
    checkpoint["model"]["lvl_1L"].zero_()
    torch.save(checkpoint, path)
    config = generator_config(dataset, tmp_path / "plain", trained_tokenizer["path"], init_from=str(path),
                              level_attention=True)
    fresh = GeneratorTrainer(generator_config(dataset, tmp_path / "fresh", trained_tokenizer["path"]))
    trainer = GeneratorTrainer(config)
    for name, buffer in fresh.model.named_buffers():
        assert torch.equal(dict(trainer.model.named_buffers())[name], buffer), name
    # the layout check runs after the load: a mask broken there is caught before training
    from ncm_train import generator_trainer
    real = generator_trainer.init_from_checkpoint

    def load_and_break(model, *args, **options):
        record = real(model, *args, **options)
        model.attn_mask_for_masking[0, 0, 3, 2] = -torch.inf
        return record

    monkeypatch.setattr(generator_trainer, "init_from_checkpoint", load_and_break)
    config.run_dir = str(tmp_path / "broken")
    with pytest.raises(ValueError, match="not the prefix-plus-levels pattern"):
        GeneratorTrainer(config)


def test_the_mismatched_prompt_comes_from_another_story():
    tokens, offsets = stories(*([40] * 3), 64)  # stories of 4, 4, 4 and 7 pairs of windows of 8
    pairs = WindowPairs(tokens, offsets, 8)
    indices = pairs.evaluation_indices(0)
    others = mismatched_indices(pairs, indices)
    assert (pairs.stories(others) != pairs.stories(indices)).all()
    assert list(others[:2]) == list(indices[9:11])  # half the set (19 pairs) away
    with pytest.raises(ValueError, match="at least two stories"):
        mismatched_indices(pairs, pairs.evaluation_indices(4))


def test_ids_told_from_text_by_their_value_must_not_occur_in_the_stream(tmp_path):
    tokens, offsets = stories(40, 40)
    tokens[5] = PAD
    tokens.tofile(tmp_path / "train.bin")
    data = {"train_bin": str(tmp_path / "train.bin"), "dtype": "uint16", "train_offsets": None, "eos_token_id": EOS,
            "pad_token_id": None}
    assert len(open_pairs(data, "train", 8)) == 8  # neither id is reserved
    with pytest.raises(ValueError, match="model.prefix_pad_token_id"):
        open_pairs(data, "train", 8, prompt_pad_token_id=PAD)
    with pytest.raises(ValueError, match="data.pad_token_id"):
        open_pairs({**data, "pad_token_id": PAD}, "train", 8, min_successor_tokens=4)


# --- many prompts: `ncm-train continue --prompts-jsonl` (e.g. MultiPL-E problems for pass@k) -------------------------


def write_prompts(path, items):
    path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    return path


def toy_prompts(runtime, pairs):
    """Three prompts: two full prompt windows of the validation pairs, and a short one."""
    texts = [runtime.decode(pairs.prompts([index])[0].tolist(), cut_at_eos=False) for index in (0, 1)]
    return [{"name": "full_0", "prompt": texts[0], "tests": "ignored"}, {"name": "full_1", "prompt": texts[1]},
            {"name": "short", "prompt": texts[0][:5]}]


def test_continue_with_a_prompts_file_writes_the_completions_alone_one_line_per_prompt(exported, toy, tmp_path,
                                                                                         capsys):
    runtime = load_runtime(exported, device="cpu")
    pairs = toy["trainer"].valid_windows
    prompts = write_prompts(tmp_path / "prompts.jsonl", toy_prompts(runtime, pairs))
    out = tmp_path / "out" / "completions.jsonl"
    main(["continue", "--checkpoint-dir", str(exported), "--prompts-jsonl", str(prompts), "--out", str(out),
          "--samples", "3", "--batch-size", "2", "--temperature", "0", "--device", "cpu"])
    captured = capsys.readouterr()
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [line["name"] for line in lines] == ["full_0", "full_1", "short"]
    for line in lines:  # the format `ncm-m2-eval passk` reads: {"name": str, "completions": [str, ...]}
        assert isinstance(line["completions"], list) and len(line["completions"]) == 3
        assert all(isinstance(text, str) for text in line["completions"])
    for index, line in enumerate(lines[:2]):  # the next window alone, not the prompt; greedy: the same 3 times
        assert line["completions"] == [runtime.decode(pairs.get([index])[0].tolist())] * 3
        assert line["prompt_tokens"] == WINDOW and line["padded"] is False
    assert lines[2]["padded"] is True and lines[2]["prompt_tokens"] == 5
    summary = json.loads(captured.out.strip().splitlines()[-1])
    assert summary["prompts"] == 3 and summary["padded_prompts"] == 1 and summary["samples_per_prompt"] == 3
    assert "1 of 3 prompts have fewer than the 16 tokens" in captured.err
    # what the completions depend on is recorded, and written beside them
    assert (summary["batch_size"], summary["device"], summary["precision"]) == (2, "cpu", "fp32")
    assert summary["checkpoint_dir"] == str(exported) and summary["weights"] == "raw"
    assert summary["whitespace_mismatch_samples"] == 0
    assert json.loads((out.parent / "completions.jsonl.meta.json").read_text()) == summary
    assert not list(out.parent.glob("*.partial"))
    with pytest.raises(SystemExit, match="already exists"):  # never overwritten
        main(["continue", "--checkpoint-dir", str(exported), "--prompts-jsonl", str(prompts), "--out", str(out),
              "--device", "cpu"])
    with pytest.raises(SystemExit, match="needs --out"):
        main(["continue", "--checkpoint-dir", str(exported), "--prompts-jsonl", str(prompts), "--device", "cpu"])


def test_a_bad_setting_or_prompt_writes_nothing_and_a_failed_run_does_not_block_the_retry(exported, toy, tmp_path,
                                                                                          monkeypatch, capsys):
    import ncm_train.continuation as continuation

    runtime = load_runtime(exported, device="cpu")
    items = toy_prompts(runtime, toy["trainer"].valid_windows)
    prompts = write_prompts(tmp_path / "prompts.jsonl", items)
    out, meta = tmp_path / "completions.jsonl", tmp_path / "completions.jsonl.meta.json"

    def partials():
        return list(tmp_path.glob("completions.jsonl*.partial"))

    command = ["continue", "--checkpoint-dir", str(exported), "--prompts-jsonl", str(prompts), "--out", str(out),
               "--device", "cpu", "--samples", "2"]
    codes = continuation.smallest_codebook(runtime.model)  # a larger top-k fails in upstream's torch.topk
    assert continuation._set_sampling(runtime, None, codes, None)["top_k"] == codes
    for flag, value, message in (("--temperature", "-1", "temperature must be >= 0"),
                                 ("--top-p", "1.5", "top-p must be in"), ("--top-k", "-1", "top-k must be >= 0"),
                                 ("--top-k", str(codes + 1), f"top-k must be at most {codes}, the codes of"),
                                 ("--batch-size", "0", "at least 1")):
        with pytest.raises(SystemExit, match=message):  # the same --out every time: nothing is left behind
            main([*command, flag, value])
        assert not out.exists() and not partials() and not meta.exists()
    blank = write_prompts(tmp_path / "blank.jsonl", [*items, {"name": "blank", "prompt": " \n"}])
    with pytest.raises(SystemExit, match="prompt 'blank' is empty"):  # the last line, found before any sampling
        main(["continue", "--checkpoint-dir", str(exported), "--prompts-jsonl", str(blank), "--out", str(out),
              "--device", "cpu"])
    assert not out.exists() and not partials()
    # a run that fails half way leaves its completions as .partial only, and the retry runs
    sample = continuation._sample_windows
    calls = []

    def failing(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("out of luck")
        return sample(*args, **kwargs)

    monkeypatch.setattr(continuation, "_sample_windows", failing)
    with pytest.raises(SystemExit, match="out of luck.*partial completions in"):
        main(command)
    [partial] = partials()
    assert not out.exists() and not meta.exists() and len(partial.read_text().splitlines()) == 1
    monkeypatch.setattr(continuation, "_sample_windows", sample)
    main(command)
    assert len(out.read_text().splitlines()) == 3 and meta.is_file() and partials() == [partial]


def test_two_runs_on_one_out_never_write_into_one_file(exported, toy, tmp_path, monkeypatch, capsys):
    import ncm_train.continuation as continuation

    runtime = load_runtime(exported, device="cpu")
    prompts = write_prompts(tmp_path / "prompts.jsonl", toy_prompts(runtime, toy["trainer"].valid_windows))
    out = tmp_path / "completions.jsonl"
    command = ["continue", "--checkpoint-dir", str(exported), "--prompts-jsonl", str(prompts), "--out", str(out),
               "--device", "cpu", "--samples", "2"]
    sample, calls = continuation._sample_windows, []

    def second_run_meanwhile(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:  # the first run is half way: a second one on the same --out runs to the end
            main([*command, "--temperature", "0"])
        return sample(*args, **kwargs)

    monkeypatch.setattr(continuation, "_sample_windows", second_run_meanwhile)
    with pytest.raises(SystemExit, match="appeared while running; the completions are in ") as raised:
        main([*command, "--temperature", "3"])
    # the first run's completions are whole, in the file it names
    partial = Path(str(raised.value).rsplit("the completions are in ", 1)[1])
    assert partial.is_file() and partial.parent == tmp_path
    assert [json.loads(line)["name"] for line in partial.read_text().splitlines()] == ["full_0", "full_1", "short"]
    # the second run's are untouched by the first, under the summary of their own settings
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert [line["name"] for line in lines] == ["full_0", "full_1", "short"]
    assert all(len(set(line["completions"])) == 1 for line in lines)  # greedy: the same twice
    meta = json.loads((tmp_path / "completions.jsonl.meta.json").read_text())
    assert meta["sampling"]["temperature"] == 0


def test_a_prompts_file_run_writes_one_line_per_prompt_whatever_its_completions_hold(exported, toy, tmp_path,
                                                                                     monkeypatch):
    """U+2028, U+2029 and U+0085 in a completion are line breaks to str.splitlines() (MultiPL-E's tooling)."""
    import ncm_train.continuation as continuation

    load, odd = continuation.load_runtime, "\u2028a\u2029b\x85c"

    def odd_runtime(*args, **kwargs):
        runtime = load(*args, **kwargs)
        decode = runtime.decode
        runtime.decode = lambda ids, cut_at_eos=True: decode(ids, cut_at_eos=cut_at_eos) + odd
        return runtime

    runtime = load(exported, device="cpu")
    prompts = write_prompts(tmp_path / "prompts.jsonl", toy_prompts(runtime, toy["trainer"].valid_windows))
    out = tmp_path / "completions.jsonl"
    monkeypatch.setattr(continuation, "load_runtime", odd_runtime)
    main(["continue", "--checkpoint-dir", str(exported), "--prompts-jsonl", str(prompts), "--out", str(out),
          "--samples", "2", "--temperature", "0", "--device", "cpu"])
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    completions = [text for line in lines for text in json.loads(line)["completions"]]
    assert len(completions) == 6 and all(text.endswith(odd) for text in completions)


def test_the_completions_of_a_prompt_depend_on_the_seed_and_its_name_only(exported, toy):
    runtime = load_runtime(exported, device="cpu")
    items = toy_prompts(runtime, toy["trainer"].valid_windows)

    def run(prompts, seed):
        return {record["name"]: record["completions"] for record in
                continue_jsonl(runtime, prompts, samples=4, seed=seed, temperature=3.0, batch_size=2)}

    first = run(items, 11)
    assert run(items, 11) == first
    assert run(list(reversed(items)), 11) == first  # neither the order nor the other prompts matter
    assert run(items[1:2], 11)["full_1"] == first["full_1"]
    assert run(items, 12) != first
    assert prompt_seed(11, "a") != prompt_seed(11, "b") and prompt_seed(11, "a") == prompt_seed(11, "a")
    # the name feeds the seed: one prompt under two names is sampled with other random numbers
    twins = run([{"name": "a", "prompt": items[0]["prompt"]}, {"name": "b", "prompt": items[0]["prompt"]}], 11)
    assert twins["a"] != twins["b"]


def test_a_prompts_file_needs_unique_names_and_a_prompt_on_every_line(tmp_path):
    good = write_prompts(tmp_path / "good.jsonl", [{"name": "a", "prompt": "x\n"}, {"name": "b", "prompt": "y"}])
    assert read_prompts(good) == [{"name": "a", "prompt": "x\n"}, {"name": "b", "prompt": "y"}]  # kept as given
    for items, message in (([{"name": "a"}], "string fields name and prompt"),
                           ([{"name": "a", "prompt": "x"}, {"name": "a", "prompt": "y"}], "given twice"),
                           ([], "no prompts")):
        with pytest.raises(ValueError, match=message):
            read_prompts(write_prompts(tmp_path / "bad.jsonl", items))
    # written unescaped (ensure_ascii=False, as MultiPL-E files may be): U+2028, U+2029, U+0085 are no line breaks
    odd = {"name": "odd", "prompt": "# a\u2028b\u2029c\x85d\ndef f\n"}
    (tmp_path / "odd.jsonl").write_text(json.dumps(odd, ensure_ascii=False) + "\n", encoding="utf-8")
    assert read_prompts(tmp_path / "odd.jsonl") == [odd]
    (tmp_path / "broken.jsonl").write_text("{not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="broken.jsonl:1: not JSON"):
        read_prompts(tmp_path / "broken.jsonl")


class ScriptedRuntime:
    """Upstream's `Generator` as `continue_jsonl` uses it, with a real upstream BPE pre-tokenizer and a model that
    always writes `text` (then the end token). Records the prefixes it is given."""

    def __init__(self, tokenizer, text, length=16):
        self.config = OmegaConf.create({"model": {"prefix_len": length}})
        self.tokenizer = type("Tokenizer", (), {"pre_tokenizer": tokenizer})()
        self.eos, self.pad, self.device = EOS, PAD, torch.device("cpu")
        self.sampling = {"temperature": 1.0, "top_k": 0, "top_p": 1.0}
        self.window, self.prefixes = tokenizer.encode(text) + [EOS], []

    def generate_tokens(self, prefix, first):
        self.prefixes += prefix.tolist()
        return torch.tensor([self.window] * len(prefix))

    def decode(self, ids, cut_at_eos=True):
        ids = list(ids)
        if cut_at_eos and self.eos in ids:
            ids = ids[: ids.index(self.eos)]
        return self.tokenizer.pre_tokenizer.decode([i for i in ids if i not in (EOS, PAD)], skip_special_tokens=True)


def test_a_prompt_ending_in_a_line_break_is_continued_from_its_last_code_token(upstream_root):
    """The pre-tokenizer joins a line break with the indentation after it, so with "\\n " merges a method body
    starts with one such token. A prompt ending in "\\n" (every MultiPL-E prompt) is given to the model without
    it, and the "\\n" is taken off the front of what the model writes: prompt + completion is the model's text."""
    from tokenization.bpe_tokenizer import BPETokenizer

    vocabulary = {EOS: b"<|endoftext|>", PAD: b"<|pad|>", **{2 + byte: bytes([byte]) for byte in range(256)}}
    merges = [(b"\n", b" "), (b"\n ", b" ")]
    vocabulary.update({258: b"\n ", 259: b"\n  "})
    tokenizer = BPETokenizer(vocabulary, merges, {"eos": "<|endoftext|>", "pad": "<|pad|>"})
    newline = tokenizer.encode("\n")
    assert tokenizer.encode("def f(x)\n")[-1:] == newline  # a lone line break token at the end...
    # ...where the corpus has the line break and the indentation (but the space a word takes) as one token
    assert tokenizer.encode("def f(x)\n  x + 1")[8] == 258 and tokenizer.encode("def f(x)\n   x")[8] == 259
    prompt = "def f(x)\n"
    runtime = ScriptedRuntime(tokenizer, "\n  x + 1\nend")
    [record] = continue_jsonl(runtime, [{"name": "f", "prompt": prompt}], samples=2)
    real = tokenizer.encode("def f(x)")
    assert all(row[: len(real)] == real and set(row[len(real):]) == {PAD} for row in runtime.prefixes)
    assert record["completions"] == ["  x + 1\nend"] * 2 and record["whitespace_mismatch"] == 0
    assert prompt + record["completions"][0] == "def f(x)\n  x + 1\nend"  # the model's text
    assert record["prompt_tokens"] == len(real)
    # a model that does not start with the line break: kept as written after the prompt's, and counted
    [record] = continue_jsonl(ScriptedRuntime(tokenizer, "end"), [{"name": "f", "prompt": prompt}], samples=3)
    assert record["completions"] == ["end"] * 3 and record["whitespace_mismatch"] == 3
    # one that stops at once wrote nothing: no mismatch
    [record] = continue_jsonl(ScriptedRuntime(tokenizer, ""), [{"name": "f", "prompt": prompt}], samples=2)
    assert record["completions"] == ["", ""] and record["whitespace_mismatch"] == 0
    # a prompt without trailing whitespace is given whole and its completions are the model's text as written
    runtime = ScriptedRuntime(tokenizer, "\n  1\nend")
    [record] = continue_jsonl(runtime, [{"name": "g", "prompt": "def g"}], samples=1)
    assert record["completions"] == ["\n  1\nend"] and runtime.prefixes[0][:5] == tokenizer.encode("def g")


def test_a_completion_line_stays_one_line_for_any_line_splitter():
    from ncm_train.cli import completion_line

    record = {"name": "a", "completions": ["x\u2028y", "z\u2029w\x85v", "é"]}
    line = completion_line(record)
    assert line.endswith("\n") and len(line.splitlines()) == 1 and json.loads(line) == record


def test_init_from_weights_needs_init_from():
    from ncm_train.config import load_config
    from ncm_train.upstream import REPO_ROOT

    for weights in ("ema", "raw"):
        with pytest.raises(ValueError, match=f"train.init_from_weights {weights} needs train.init_from"):
            load_config(REPO_ROOT / "configs/tinystories/generator.yaml", [f"train.init_from_weights={weights}"])
    config = load_config(REPO_ROOT / "configs/tinystories/generator.yaml",
                         ["train.init_from=runs/x", "train.init_from_weights=ema"])
    assert config.train.init_from_weights == "ema"


def test_generate_and_check_refuse_a_continuation_export_and_name_what_to_use(exported, toy, tmp_path):
    with pytest.raises(SystemExit, match="continuation model.*ncm-train continue"):
        main(["generate", "--checkpoint-dir", str(exported), "--samples", "1", "--device", "cpu"])
    config_file = tmp_path / "config.yaml"
    config_file.write_text(OmegaConf.to_yaml(toy["config"]), encoding="utf-8")
    with pytest.raises(SystemExit, match="continuation model.*continue-eval"):
        main(["check", "--checkpoint-dir", str(exported), "--config", str(config_file), "--device", "cpu",
              "--max-windows", "4", "--generator-windows", "4"])


def test_generate_and_check_refuse_other_conditional_models_as_before(exported, toy, tmp_path, upstream_root):
    """XSum and Sudoku (a long prefix without predict_level0) and WMT14 (predict_level0 with a 96-token source for a
    64-token tokenizer window) are not continuation models (`ncm-train continue` refuses them too), so they get the
    refusals they got before continuation."""
    for task in ("xsum", "wmt14"):
        directory = tmp_path / task
        directory.mkdir()
        (directory / "config.yaml").write_text((upstream_root / f"config/eval/{task}.yaml").read_text())
        (directory / "generation.yaml").write_text("model_config: config.yaml\nsamples: 1\nbatch_size: 1\nseed: 0\n")
        for name in ("generator.pt", "tokenizer.pt"):
            (directory / name).touch()
        with pytest.raises(SystemExit, match=r"names conditioning data \(data: \.\.\.\).*use upstream generate\.py"):
            main(["generate", "--checkpoint-dir", str(directory), "--samples", "1", "--device", "cpu"])
    # `continue` keeps a prompt's last prefix_len tokens, upstream a source's first: it refuses WMT14 before loading
    with pytest.raises(ValueError, match=r"prefix \(model.prefix_len 96\) is not one tokenizer window \(64 tokens\)"):
        load_runtime(tmp_path / "wmt14", device="cpu")
    with pytest.raises(SystemExit, match=r"is not one tokenizer window"):
        main(["continue", "--checkpoint-dir", str(tmp_path / "wmt14"), "--prompt", "x", "--device", "cpu"])
    # the WMT14 rule on the toy export: predict_level0 kept, a prefix longer than the window, as `check` sees it
    import shutil

    longer = tmp_path / "longer"
    shutil.copytree(exported, longer)
    payload = torch.load(longer / "generator.pt", weights_only=False)
    payload["inference"]["config"]["model"]["prefix_len"] = WINDOW + 8
    payload["inference"]["config"]["model"]["context_length"] = 2 * WINDOW + 8
    from ncm_train.upstream import build_generator

    built = build_generator(toy["trainer"].vqvae, payload["inference"]["config"]["model"]).state_dict()
    payload["model"] = {name: built[name] if name.startswith("attn_mask") else tensor  # the mask of the longer prefix
                        for name, tensor in payload["model"].items()}
    torch.save(payload, longer / "generator.pt")
    longer_config = tmp_path / "longer.yaml"
    longer_config.write_text(OmegaConf.to_yaml(toy["config"]), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"Not supported: predict_level0, prefix_len != 1"):
        main(["check", "--checkpoint-dir", str(longer), "--config", str(longer_config), "--device", "cpu",
              "--max-windows", "4", "--generator-windows", "4"])
    # the toy continuation export with the first level's head taken away: a prompt-conditioned unconditional head
    conditional = tmp_path / "conditional"
    shutil.copytree(exported, conditional)
    payload = torch.load(conditional / "generator.pt", weights_only=False)
    payload["model"] = {name: tensor for name, tensor in payload["model"].items() if not name.startswith("lm_head_l0.")}
    payload["inference"]["config"]["model"]["predict_level0"] = False
    torch.save(payload, conditional / "generator.pt")
    config_file = tmp_path / "config.yaml"
    config_file.write_text(OmegaConf.to_yaml(toy["config"]), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"Not supported: prefix_len != 1"):
        main(["check", "--checkpoint-dir", str(conditional), "--config", str(config_file), "--device", "cpu",
              "--max-windows", "4", "--generator-windows", "4"])


def test_the_training_forward_refuses_a_continuation_model_outside_continuation(model):
    with pytest.raises(NotImplementedError, match="predict_level0"):
        GeneratorForward(model.model, torch.device("cpu"), attention="level")
    GeneratorForward(model.model, torch.device("cpu"), attention="level", conditional=True)


# --- continuation with a weight EMA -----------------------------------------------------------------------------------


def ema_continuation_config(dataset, run_dir, tokenizer_path, warmup=True, **train):
    config = continuation_config(dataset["data"], run_dir, tokenizer_path, **train)
    config.train.ema.enabled, config.train.ema.warmup = True, warmup
    config.eval.every_steps = 3
    return config


def test_a_continuation_run_with_a_weight_ema_scores_both_weights(dataset, trained_tokenizer, tmp_path):
    config = ema_continuation_config(dataset, tmp_path / "run", trained_tokenizer["path"])
    config.eval.every_steps = 0
    trainer = GeneratorTrainer(config)
    before = trainer.evaluate()  # no update yet: the average is the weights
    assert before["valid_cross_entropy_ema"] == before["valid_cross_entropy"]
    assert before["valid_mismatched_cross_entropy_ema"] == before["valid_mismatched_cross_entropy"]
    trainer.fit()
    weights, rng = state_fingerprint(trainer.model.state_dict()), torch.get_rng_state()
    result = trainer.evaluate()
    assert state_fingerprint(trainer.model.state_dict()) == weights and torch.equal(torch.get_rng_state(), rng)
    batch_size, max_windows = int(trainer.config.eval.batch_size), int(trainer.config.eval.max_windows)
    with trainer.weight_ema.swapped_into(trainer.model):
        by_hand = continuation_metrics(trainer.vqvae, trainer.model, trainer.valid_windows, EOS, trainer.precision,
                                       batch_size, max_windows)
    assert result["valid_cross_entropy_ema"] == by_hand["cross_entropy"] != result["valid_cross_entropy"]
    assert result["valid_cross_entropy_ema_by_level"] == by_hand["cross_entropy_by_level"]
    assert len(result["valid_cross_entropy_ema_by_level"]) == len(LEVELS)  # every level, the first included
    assert result["valid_cross_entropy_after_first_ema"] == by_hand["cross_entropy_after_first"]
    assert result["valid_mismatched_cross_entropy_ema"] == by_hand["mismatched_cross_entropy"]
    # `ncm-train evaluate` scores both weights of a continuation checkpoint, whatever train.ema.enabled says
    config = ema_continuation_config(dataset, tmp_path / "run", trained_tokenizer["path"])
    config.train.ema.enabled = False
    scored = GeneratorTrainer(config, evaluate_only=True).evaluate_checkpoint(6)
    assert scored["valid_cross_entropy_ema"] == result["valid_cross_entropy_ema"]
    assert scored["valid_mismatched_cross_entropy_ema"] == result["valid_mismatched_cross_entropy_ema"]


def test_a_continuation_run_with_a_weight_ema_resumes_and_exports_the_average(dataset, trained_tokenizer, tmp_path,
                                                                              capsys):
    source = GeneratorTrainer(generator_config(dataset, tmp_path / "source", trained_tokenizer["path"], max_steps=1))
    source.fit()

    def make(run_dir, resume=False):
        return GeneratorTrainer(ema_continuation_config(dataset, run_dir, trained_tokenizer["path"],
                                                        init_from=str(tmp_path / "source")), resume=resume)

    straight = make(tmp_path / "straight")
    assert straight.fit()["step"] == 6 and straight.weight_ema.updates == 6
    first_half = make(tmp_path / "resumed")
    interrupt_after(first_half, 4)
    with pytest.raises(Interrupted):
        first_half.fit()
    resumed = make(tmp_path / "resumed", resume=True)
    assert resumed.step == 3 and resumed.weight_ema.updates == 3 and resumed.fit()["step"] == 6
    assert_same_run(resumed, straight, tmp_path / "resumed", tmp_path / "straight")
    for name, tensor in straight.weight_ema.average.items():
        assert torch.equal(tensor, resumed.weight_ema.average[name]), name
    assert resumed.init_record == straight.init_record and resumed.init_record["weights"] == "raw"
    checkpoint = torch.load(sorted((tmp_path / "resumed" / "checkpoints").glob("*.pt"))[-1], weights_only=False)
    assert {"init_from", EMA_STATE_KEY} <= set(checkpoint["extra"])
    assert records(tmp_path / "straight", "eval")[-1]["valid_mismatched_cross_entropy_ema"] == \
        records(tmp_path / "resumed", "eval")[-1]["valid_mismatched_cross_entropy_ema"]
    with pytest.raises(ValueError, match="holds a weight EMA, but train.ema.enabled is false"):
        config = ema_continuation_config(dataset, tmp_path / "resumed", trained_tokenizer["path"])
        config.train.ema.enabled = False
        GeneratorTrainer(config, resume=True)
    # the export holds the average by default (the first level's head too), with the prompts for upstream
    capsys.readouterr()
    export(tmp_path / "export", generator_run=tmp_path / "straight")
    assert "generator weights: ema" in capsys.readouterr().out
    payload = torch.load(tmp_path / "export" / "generator.pt", weights_only=False)
    assert payload["inference"]["weights"] == "ema" and payload["inference"]["weights_ema"]["updates"] == 6
    assert any(name.startswith("lm_head_l0.") for name in straight.weight_ema.average)
    for name, tensor in straight.weight_ema.average.items():
        assert torch.equal(payload["model"][name], tensor), name
    for name, tensor in straight.model.state_dict().items():  # the buffers are the model's
        if name not in straight.weight_ema.average:
            assert torch.equal(payload["model"][name], tensor), name
    assert set(payload["model"]) == set(straight.model.state_dict())
    assert OmegaConf.load(tmp_path / "export" / "config.yaml").data == {"test": "prompts.pickle",
                                                                         "test_refs": "references.pickle"}
    assert (tmp_path / "export" / "references.pickle").is_file()
    assert "data_dir" in OmegaConf.load(tmp_path / "export" / "generation.yaml")
    export(tmp_path / "raw", generator_run=tmp_path / "straight", weights="raw")
    export(tmp_path / "source-export", generator_run=tmp_path / "source")
    raw = torch.load(tmp_path / "raw" / "generator.pt", weights_only=False)
    assert raw["inference"]["weights"] == "raw"
    for name, tensor in straight.model.state_dict().items():
        assert torch.equal(raw["model"][name], tensor), name
    for directory, weights in ((tmp_path / "export", "ema"), (tmp_path / "raw", "raw")):
        runtime = load_runtime(directory, device="cpu")  # both load strictly in upstream's runtime
        text = runtime.decode(straight.valid_windows.prompts([0])[0].tolist(), cut_at_eos=False)
        result = continue_prompt(runtime, text, samples=2)
        assert len(result["continuations"]) == 2
        # which export and which of its weights wrote them, in `continue`'s result and the --prompts-jsonl summary
        assert (result["checkpoint_dir"], result["weights"]) == (str(directory), weights)
        assert (result["weights_ema"] or {}).get("updates") == (6 if weights == "ema" else None)
        prompts = write_prompts(directory / "prompts.jsonl", [{"name": "p", "prompt": text}])
        out = directory / "completions.jsonl"
        capsys.readouterr()
        main(["continue", "--checkpoint-dir", str(directory), "--prompts-jsonl", str(prompts), "--out", str(out),
              "--device", "cpu"])
        summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert (summary["checkpoint_dir"], summary["weights"]) == (str(directory), weights)
        assert json.loads((directory / "completions.jsonl.meta.json").read_text())["weights"] == weights
        # and in continue-eval's result, the model's and the unconditional baseline's (raw: trained without an EMA)
        evaluated = evaluate_export(directory, straight.config, baseline=tmp_path / "source-export", max_windows=4,
                                    greedy_windows=2, batch_size=2, device="cpu")
        assert evaluated["weights"] == weights and evaluated["baseline"]["weights"] == "raw"
        assert (evaluated["weights_ema"] or {}).get("updates") == (6 if weights == "ema" else None)


def test_init_from_picks_the_average_or_the_raw_weights_by_a_rule_and_says_which(dataset, trained_tokenizer,
                                                                                 tmp_path, capsys):
    from test_weight_ema import ema_config

    source = GeneratorTrainer(ema_config(dataset, tmp_path / "source", trained_tokenizer["path"]))
    source.fit()
    average = {name: tensor.clone() for name, tensor in source.weight_ema.average.items()}
    raw = {name: tensor.clone() for name, tensor in source.model.named_parameters()}
    assert any(not torch.equal(average[name], raw[name]) for name in average)

    def build(name, init_from, weights=None):
        config = ema_continuation_config(dataset, tmp_path / name, trained_tokenizer["path"], warmup=False,
                                         init_from=str(init_from), max_steps=1)
        config.train.init_from_weights = weights
        return GeneratorTrainer(config)

    capsys.readouterr()
    trainer = build("default", tmp_path / "source")  # null: the average, as the export by default
    # with the average's record, as an export gives it: how much of it is still the source's initial weights
    options = source.config.train.ema
    record = {"decay": float(options.decay), "warmup": bool(options.warmup), "updates": 6}
    assert trainer.init_record["weights"] == "ema" and trainer.init_record["weights_ema"] == record
    assert f"(its weight EMA: {ema_text(record)})" in capsys.readouterr().out
    parameters = dict(trainer.model.named_parameters())
    for name, tensor in average.items():
        assert torch.equal(parameters[name], tensor), name
    # the run's own average is new: it starts from the weights the run starts from, the new head included
    assert trainer.weight_ema.updates == 0
    for name, tensor in trainer.weight_ema.average.items():
        assert torch.equal(tensor, parameters[name]), name
    trainer.fit()
    checkpoint = torch.load(next((tmp_path / "default" / "checkpoints").glob("*.pt")), weights_only=False)
    assert checkpoint["extra"]["init_from"]["weights"] == "ema" and checkpoint["extra"][EMA_STATE_KEY]["updates"] == 1
    assert checkpoint["extra"]["init_from"]["weights_ema"] == record
    from_raw = build("raw", tmp_path / "source", "raw")
    assert from_raw.init_record["weights"] == "raw" and from_raw.init_record["weights_ema"] is None
    for name, tensor in raw.items():
        assert torch.equal(dict(from_raw.model.named_parameters())[name], tensor), name
    # an export holds one kind: it gives that, and refuses the other
    export(tmp_path / "raw-export", generator_run=tmp_path / "source", weights="raw")
    export(tmp_path / "ema-export", generator_run=tmp_path / "source")
    assert build("from-raw-export", tmp_path / "raw-export").init_record["weights"] == "raw"
    capsys.readouterr()
    from_export = build("from-ema-export", tmp_path / "ema-export", "ema").init_record
    assert from_export["weights"] == "ema" and from_export["weights_ema"] == record
    assert f"(its weight EMA: {ema_text(record)})" in capsys.readouterr().out
    with pytest.raises(ValueError, match="holds ema weights; export the run with --weights raw"):
        build("refused", tmp_path / "ema-export", "raw")
    # a run without an EMA gives its raw weights, and refuses ema
    plain = GeneratorTrainer(generator_config(dataset, tmp_path / "plain", trained_tokenizer["path"], max_steps=1))
    plain.fit()
    assert build("from-plain", tmp_path / "plain").init_record["weights"] == "raw"
    with pytest.raises(ValueError, match="holds no weight EMA"):
        build("refused-ema", tmp_path / "plain", "ema")
    # an export that does not say (as the official files) is taken as it is and recorded so
    bare = torch.load(tmp_path / "raw-export" / "generator.pt", weights_only=False)
    del bare["inference"]["weights"]
    torch.save(bare, tmp_path / "bare.pt")
    assert build("from-bare", tmp_path / "bare.pt").init_record["weights"] == "not recorded"
    for weights in ("raw", "ema"):  # it cannot be asked for either kind: the fix is to leave the setting null
        with pytest.raises(ValueError, match="does not say which weights it holds .*leave train.init_from_weights "
                                             "null to take it as it is"):
            build(f"refused-bare-{weights}", tmp_path / "bare.pt", weights)
    with pytest.raises(ValueError, match="init_from_weights must be"):
        build("bad", tmp_path / "source", "average")


# --- continuation with the speed options: chunked loss, prefetching, pinned batches ------------------------------


def run_records(run_dir, event="train"):
    skip = ("seconds", "steps_per_s", "windows_per_s", "codes_per_s", "elapsed_s")
    return [{key: value for key, value in record.items() if key not in skip} for record in records(run_dir, event)]


def test_a_chunked_continuation_run_trains_like_the_plain_one(dataset, trained_tokenizer, tmp_path):
    """The first level's head (predict_level0) goes through the chunked loss too: the same losses and evaluations to
    FP32 rounding."""
    runs = {}
    for chunk in (0, 3):
        config = continuation_config(dataset["data"], tmp_path / str(chunk), trained_tokenizer["path"],
                                     loss_chunk_windows=chunk)
        config.eval.every_steps = 3
        trainer = GeneratorTrainer(config)
        assert isinstance(trainer.forward_model, GeneratorForward) == bool(chunk)
        trainer.fit()
        runs[chunk] = (run_records(tmp_path / str(chunk)), run_records(tmp_path / str(chunk), "eval"))
    assert len(runs[0][0]) == len(runs[3][0]) > 0
    for plain, chunked in zip(runs[0][0], runs[3][0], strict=True):
        for key in ("loss", "cross_entropy", "grad_norm"):
            assert chunked[key] == pytest.approx(plain[key], rel=1e-4), key
        assert len(chunked["cross_entropy_by_level"]) == len(LEVELS)
    for plain, chunked in zip(runs[0][1], runs[3][1], strict=True):
        for key in ("valid_cross_entropy", "valid_mismatched_cross_entropy"):
            assert chunked[key] == pytest.approx(plain[key], rel=1e-4), key


@pytest.mark.parametrize("cached", [False, True], ids=["encoded on the fly", "codes cache"])
def test_continuation_prefetching_trains_bit_for_bit_the_same(dataset, trained_tokenizer, tmp_path, cached):
    codes_dir = None
    if cached:
        codes_dir = tmp_path / "codes"
        encode_for_config(continuation_config(dataset["data"], tmp_path / "unused", trained_tokenizer["path"]),
                          ("train", "valid"), out=codes_dir, device="cpu")
    runs = {}
    for prefetch in (False, True):
        config = continuation_config(dataset["data"], tmp_path / str(prefetch), trained_tokenizer["path"],
                                     prefetch_batches=prefetch)
        config.data.codes_dir = None if codes_dir is None else str(codes_dir)
        config.eval.every_steps = 3
        trainer = GeneratorTrainer(config)
        trainer.fit()
        runs[prefetch] = (run_records(tmp_path / str(prefetch)), run_records(tmp_path / str(prefetch), "eval"),
                          {name: value.clone() for name, value in trainer.model.state_dict().items()})
    assert runs[False][0] == runs[True][0] and runs[False][1] == runs[True][1]
    assert all(torch.equal(value, runs[True][2][name]) for name, value in runs[False][2].items())


def test_the_continuation_batch_is_prompts_successors_and_corruption_all_pinned_on_cuda(dataset, trained_tokenizer,
                                                                                         tmp_path, monkeypatch):
    from ncm_train.data import BatchPrefetcher

    trainer = GeneratorTrainer(continuation_config(dataset["data"], tmp_path, trained_tokenizer["path"]))
    prompts, successors, replacements = trainer.host_batch(2, 1, 8)
    indices = trainer.train_indices(2, 1, 8)
    assert torch.equal(prompts, torch.from_numpy(trainer.train_windows.prompts(indices)))
    assert torch.equal(successors, torch.from_numpy(trainer.train_windows.get(indices)))
    pinned, moved = [], []
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: pinned.append(self.shape) or self)
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: moved.append(k.get("non_blocking")) or self)
    prefetcher = BatchPrefetcher(trainer.host_batch, torch.device("cpu"), accumulation=2, max_steps=1)
    prefetcher.pinned, prefetcher.device = True, torch.device("cuda")
    try:
        prefetcher.take(0, 0, 8)
    finally:
        prefetcher.close()
    assert pinned[:3] == [(8, WINDOW), (8, WINDOW), (8, sum(LEVELS[:-1]))] and moved[:3] == [True, True, True]


# --- short prompts: a file's first tokens as a padded prompt (continuation.short_prompt_fraction) ---------------------


def short_prompts(fraction=0.5, min_tokens=3, line_end=0.0, tables=(None, None)):
    return ShortPrompts(fraction, min_tokens, line_end, PAD, *tables)


def short_config(data, run_dir, tokenizer_path, fraction=0.5, min_prompt=4, line_end=0.9, **train):
    """`continuation_config` with short prompts (the test window is 16 tokens: prompts of 4..15)."""
    config = OmegaConf.to_container(continuation_config(data, run_dir, tokenizer_path, **train))
    config["continuation"].update(short_prompt_fraction=fraction, min_prompt_tokens=min_prompt,
                                  short_prompt_line_end=line_end)
    return finalize_config(config)


def test_short_pairs_are_a_files_first_tokens_padded_and_the_window_after_them():
    tokens, offsets = stories(10, 40, 20, 5, 52)
    full = WindowPairs(tokens, offsets, 8, min_successor_tokens=3, pad_token_id=PAD)
    pairs = WindowPairs(tokens, offsets, 8, min_successor_tokens=3, pad_token_id=PAD, short_prompts=short_prompts())
    # the full pairs come first, exactly as without short prompts, and stay the evaluation set
    everything = np.arange(len(full))
    assert pairs.full_count == len(full) and full.short_count == 0
    assert np.array_equal(pairs.prompts(everything), full.prompts(everything))
    assert np.array_equal(pairs.get(everything), full.get(everything))
    assert np.array_equal(pairs.evaluation_indices(), full.evaluation_indices())
    assert (pairs.prompt_lengths(everything) == 8).all() and len(full.short_evaluation_indices()) == 0
    # one short pair per story with room for 3 prompt tokens and 3 successor tokens: not the 5-token story
    short = pairs.short_evaluation_indices()
    assert len(pairs) == len(full) + 4 and pairs.short_count == 4
    assert short.tolist() == list(range(len(full), len(full) + 4)) and pairs.short_evaluation_indices(2).tolist() == \
        short[:2].tolist()
    assert pairs.stories(short).tolist() == [0, 1, 2, 4]
    story_lengths = np.diff(offsets)[[0, 1, 2, 4]]
    used = pairs.prompt_lengths(short)
    assert ((used >= 3) & (used <= np.minimum(7, story_lengths - 3))).all()
    for index, story, count, length in zip(short, [0, 1, 2, 4], used, story_lengths, strict=True):
        first, real = offsets[story], min(8, length - count)
        prompt, successor = pairs.prompts([index])[0], pairs.get([index])[0]
        assert prompt[:count].tolist() == tokens[first : first + count].tolist() and (prompt[count:] == PAD).all()
        assert successor[:real].tolist() == tokens[first + count : first + count + real].tolist()
        assert (successor[real:] == PAD).all() and pairs.successor_lengths([index]).tolist() == [real]
        assert EOS not in prompt.tolist()  # the prompt never reaches the end of its file
    with pytest.raises(ValueError, match="must be below the window length"):
        WindowPairs(tokens, offsets, 8, min_successor_tokens=3, pad_token_id=PAD, short_prompts=short_prompts(
            min_tokens=8))
    with pytest.raises(ValueError, match="prompt of one window"):
        WindowPairs(tokens, offsets, 8, prompt_windows=2, short_prompts=short_prompts())
    with pytest.raises(ValueError, match="line-end tables"):
        short_prompts(line_end=0.5)


# a line-end vocabulary: which tokens start a line (whitespace from a line break) and which end clean
LINE_VOCAB = {EOS: b"<|endoftext|>", PAD: b"<|pad|>", 2: b"\n", 3: b"\n  ", 4: b"def", 5: b"x ", 6: b" \n",
              7: b"\n\n ", 8: b"\nx", 9: b")"}


def test_the_line_end_tables_follow_the_held_back_whitespace_rule():
    breaks, clean = line_end_tables(LINE_VOCAB)
    assert len(breaks) == len(clean) == 11 and not breaks[10] and not clean[10]  # an id past the vocabulary: no
    assert [i for i in range(10) if breaks[i]] == [2, 3, 7]  # whitespace starting with a line break
    assert [i for i in range(2, 10) if clean[i]] == [4, 8, 9]  # no trailing whitespace


def test_short_prompts_are_cut_at_a_line_end_when_the_file_has_one():
    tables = line_end_tables(LINE_VOCAB)
    # one story told 300 times: line ends (a clean token, then a line break) at 3 and 9; 6 has " \\n" after "x "
    story = [4, 9, 4, 3, 4, 5, 6, 4, 9, 2, 4, 9, 4, 9, 4, 9, 4, 9, 9, EOS]
    tokens = np.asarray(story * 300, dtype=np.uint16)
    offsets = np.arange(301) * len(story)
    ends = {3, 9}
    cuts = {}
    for line_end in (1.0, 0.5, 0.0):
        pairs = WindowPairs(tokens, offsets, 16, min_successor_tokens=4, pad_token_id=PAD,
                            short_prompts=short_prompts(line_end=line_end, tables=tables))
        used = pairs.prompt_lengths(pairs.short_evaluation_indices())
        assert ((used >= 3) & (used <= 15)).all()
        cuts[line_end] = used
        stats = short_prompt_stats(pairs)
        assert stats["count"] == 300
        assert stats["line_end_share"] == pytest.approx(np.isin(used, list(ends)).mean())
    assert set(cuts[1.0].tolist()) == ends  # every line end of the range is drawn, nothing else
    assert set(cuts[0.0].tolist()) == set(range(3, 16))  # anywhere in the range
    assert 0.5 < np.isin(cuts[0.5], list(ends)).mean() < 0.75  # half at line ends, the rest anywhere (2 of 13 ends)
    # a file without a line end in the range is cut anywhere
    plain = np.asarray(([4, 9] * 10 + [EOS]) * 50, dtype=np.uint16)
    pairs = WindowPairs(plain, np.arange(51) * 21, 16, min_successor_tokens=4, pad_token_id=PAD,
                        short_prompts=short_prompts(line_end=1.0, tables=tables))
    assert len(set(pairs.prompt_lengths(pairs.short_evaluation_indices()).tolist())) > 5
    assert short_prompt_stats(pairs)["line_end_share"] == 0.0
    # the cuts are fixed: the same stream gives the same pairs
    again = WindowPairs(tokens, offsets, 16, min_successor_tokens=4, pad_token_id=PAD,
                        short_prompts=short_prompts(line_end=1.0, tables=tables))
    assert np.array_equal(again.prompt_lengths(again.short_evaluation_indices()), cuts[1.0])
    # and fixed across code versions (the validation short pairs of every run, `data.SHORT_PROMPT_SEED`): any change
    # to how the cuts are drawn must be deliberate and change these (computed with the code that introduced them)
    def digest(used):
        return hashlib.sha256(np.asarray(used, dtype=np.int64).tobytes()).hexdigest()

    assert cuts[0.5][:12].tolist() == [9, 3, 3, 9, 14, 3, 10, 5, 3, 6, 10, 9]
    assert digest(cuts[0.5]) == "54c3bf7d3866ae86782d666cacc81c3baae8fbb5edafcebfaf0fdf3e1977dcbc"
    assert cuts[0.0][:12].tolist() == [9, 5, 3, 10, 14, 4, 10, 5, 3, 6, 10, 15]
    assert digest(cuts[0.0]) == "aef93e162b5215be51bb027f74224acbdf06f7657fb6e845067c4e3657af3d9f"
    odd = WindowPairs(tokens[: 299 * len(story)], offsets[:300], 16, min_successor_tokens=4, pad_token_id=PAD,
                      short_prompts=short_prompts(tables=tables))  # 299 files: the seed takes no count either
    assert digest(odd.prompt_lengths(odd.short_evaluation_indices())) == \
        "7313648739b127b20cb35576d9740677dac536c373dcb3b4e47a8221c460bd60"
    assert again.identity() == WindowPairs(tokens, offsets, 16, min_successor_tokens=4, pad_token_id=PAD,
                                           short_prompts=short_prompts(line_end=1.0, tables=tables)).identity()
    # other line ends (another vocabulary), the same settings: other cuts, another identity (a codes cache's key)
    other = WindowPairs(tokens, offsets, 16, min_successor_tokens=4, pad_token_id=PAD, short_prompts=short_prompts(
        line_end=1.0, tables=line_end_tables({**LINE_VOCAB, 3: b"x"})))
    assert set(other.prompt_lengths(other.short_evaluation_indices()).tolist()) == {9}
    assert other.identity()["count"] == again.identity()["count"]
    assert other.identity()["starts_sha256"] != again.identity()["starts_sha256"]


def test_short_pairs_are_drawn_at_their_share_statelessly_and_are_in_the_identity():
    tokens, offsets = stories(*([40] * 50))
    plain = WindowPairs(tokens, offsets, 8)
    drawn = {}
    for fraction in (0.0, 0.5, 1.0):
        pairs = WindowPairs(tokens, offsets, 8, short_prompts=short_prompts(fraction))
        assert pairs.full_count == len(plain) and pairs.short_count == 50
        drawn[fraction] = pairs.sample_indices(3, 5, 1, 4000)
        assert np.array_equal(drawn[fraction], pairs.sample_indices(3, 5, 1, 4000))  # stateless
        assert not np.array_equal(drawn[fraction], pairs.sample_indices(3, 6, 1, 4000))
        assert np.array_equal(pairs.sample(3, 5, 1, 16), pairs.get(pairs.sample_indices(3, 5, 1, 16)))
    # share 0: the draws of pairs without short prompts, number for number
    assert np.array_equal(drawn[0.0], plain.sample_indices(3, 5, 1, 4000))
    assert 0.45 < (drawn[0.5] >= len(plain)).mean() < 0.55 and set(drawn[0.5][drawn[0.5] >= len(plain)]) == \
        set(range(len(plain), len(plain) + 50))
    assert (drawn[1.0] >= len(plain)).all()
    # the identity (a codes cache's key): the short pairs are in it, their training share is not
    half, fifth = (WindowPairs(tokens, offsets, 8, short_prompts=short_prompts(f)) for f in (0.5, 0.2))
    assert half.identity() == fifth.identity() and half.identity()["count"] == len(plain) + 50
    assert half.identity()["starts_sha256"] != plain.identity()["starts_sha256"]
    longer = WindowPairs(tokens, offsets, 8, short_prompts=short_prompts(0.5, min_tokens=4))
    assert longer.identity()["starts_sha256"] != half.identity()["starts_sha256"]


def test_the_config_checks_the_short_prompt_keys(dataset, trained_tokenizer, tmp_path):
    def build(**continuation):
        raw = OmegaConf.to_container(continuation_config(dataset["data"], tmp_path, trained_tokenizer["path"]))
        raw["continuation"].update(continuation)
        return finalize_config(raw)

    assert build().continuation.short_prompt_fraction == 0.0  # full prompts only unless asked
    bad = (("short_prompt_fraction", 1.5, "at most 1"), ("short_prompt_fraction", -0.1, "at least 0"),
           ("min_prompt_tokens", 0, "at least 1"), ("min_prompt_tokens", 2.5, "a whole number"),
           ("short_prompt_line_end", 2, "at most 1"))
    for key, value, message in bad:
        with pytest.raises(ValueError, match=f"continuation.{key} must be {message}"):
            build(**{key: value})
    with pytest.raises(ValueError, match=r"min_prompt_tokens \(16\) must be below model.prefix_len \(16\)"):
        build(short_prompt_fraction=0.5)
    raw = OmegaConf.to_container(continuation_config(dataset["data"], tmp_path, trained_tokenizer["path"]))
    raw["continuation"].update(short_prompt_fraction=0.5, min_prompt_tokens=4)
    raw["model"]["prefix_pad_token_id"] = None
    with pytest.raises(ValueError, match="needs model.prefix_pad_token_id"):
        finalize_config(raw)
    raw = OmegaConf.to_container(generator_config(dataset, tmp_path, trained_tokenizer["path"]))
    raw["continuation"]["short_prompt_fraction"] = 0.5
    with pytest.raises(ValueError, match="needs continuation.enabled"):
        finalize_config(raw)
    # checkpoints of the code before short prompts resume with none
    assert LEGACY_VALUES["generator"]["continuation.short_prompt_fraction"] == 0.0


@pytest.mark.parametrize("training", [True, False], ids=["train mode", "eval mode"])
def test_the_training_forward_masks_a_short_prompts_padding_as_the_models_forward(model, training):
    generator = model.model.train(training)
    x = torch.randn(3, WINDOW + sum(LEVELS[1:]), generator.transformer.wte.in_features)
    pad = torch.zeros(3, WINDOW, dtype=torch.bool)
    pad[0, 5:], pad[1, 12:] = True, True  # prompts of 5, 12 and 16 tokens
    torch.manual_seed(3)
    expected = generator(x, prefix_pad_mask=pad)
    torch.manual_seed(3)
    assert torch.equal(head_logits(generator, hidden_states(generator, x, prefix_pad_mask=pad)), expected)
    torch.manual_seed(3)
    assert torch.equal(GeneratorForward(generator, torch.device("cpu"), conditional=True)(x, prefix_pad_mask=pad),
                       expected)
    generator.eval()
    # what the padding positions hold does not matter once masked; it does without the mask
    changed = x.clone()
    changed[:, :WINDOW][pad] = torch.randn(int(pad.sum()), x.shape[-1])
    level = GeneratorForward(generator, torch.device("cpu"), attention="level", conditional=True)
    for forward in (generator, level):
        assert torch.allclose(forward(changed, prefix_pad_mask=pad), forward(x, prefix_pad_mask=pad), atol=1e-6)
    assert not torch.allclose(generator(changed), generator(x), atol=1e-3)
    results = []
    for layout in (None, level_layout(generator)):
        generator.zero_grad(set_to_none=True)
        hidden = hidden_states(generator, x, layout=layout, prefix_pad_mask=pad)
        head_logits(generator, hidden).square().mean().backward()
        results.append((hidden.detach(), {n: p.grad.clone() for n, p in generator.named_parameters()}))
    assert torch.allclose(results[1][0], results[0][0], rtol=1e-5, atol=1e-6)
    for name, grad in results[0][1].items():
        assert torch.allclose(results[1][1][name], grad, rtol=1e-4, atol=1e-7), name
    generator.zero_grad(set_to_none=True)


def test_greedy_generation_with_a_short_prompt_is_what_training_teaches(dataset, trained_tokenizer, tmp_path):
    """Upstream's generation pads and masks a short prompt (its `prefix_pad_token_id`); the training forward with the
    mask makes the model pick the same codes again, level by level attention too. Without the mask it would not."""
    trainer = GeneratorTrainer(short_config(dataset["data"], tmp_path, trained_tokenizer["path"], fraction=1.0))
    generator, vqvae, pairs = trainer.model.eval(), trainer.vqvae, trainer.valid_windows
    indices = pairs.short_evaluation_indices(8)
    prompts = torch.from_numpy(pairs.prompts(indices))
    assert (prompts == PAD).any(dim=1).all()
    generated = generator.generate(None, prompts, temperature=0, top_k=0, top_p=1.0, use_kv_cache=False)
    level = GeneratorForward(generator, torch.device("cpu"), attention="level", conditional=True)
    with torch.no_grad():
        inputs = inputs_from_codes(vqvae, generator, generated, EOS, prompts)
        assert torch.equal(generator(inputs, prefix_pad_mask=prompts == PAD).argmax(dim=-1), generated)
        assert torch.equal(level(inputs, prefix_pad_mask=prompts == PAD).argmax(dim=-1), generated)
        # unmasked, the padding is read: other logits (the model training would teach is not the one sampled)
        assert not torch.allclose(generator(inputs), generator(inputs, prefix_pad_mask=prompts == PAD), atol=1e-3)


def test_a_run_with_short_prompts_trains_on_both_masked_and_reports_both(dataset, trained_tokenizer, tmp_path,
                                                                         capsys):
    config = short_config(dataset["data"], tmp_path, trained_tokenizer["path"], fraction=0.5)
    config.eval.every_steps = 3
    trainer = GeneratorTrainer(config)
    out = capsys.readouterr().out
    assert f"[generator] valid: {trainer.valid_windows.full_count:,} full pairs, " in out and "short pairs" in out
    prompts, successors, replacements = trainer.host_batch(2, 1, 8)
    indices = trainer.train_indices(2, 1, 8)
    short = indices >= trainer.train_windows.full_count
    assert short.any() and not short.all()
    assert np.array_equal((prompts == PAD).any(dim=1).numpy(), short)  # a short prompt is padded, a full one not
    assert torch.equal(prompts, torch.from_numpy(trainer.train_windows.prompts(indices)))
    # the loss is the one of the forward with the prompts' padding masked
    inputs, targets = generator_inputs(trainer.vqvae, trainer.model, successors, EOS, trainer.rates, None, None,
                                       replacements, prompts=prompts)
    torch.manual_seed(0)
    loss, _ = trainer.micro_batch_loss((prompts, successors, replacements), 2, 1)
    torch.manual_seed(0)
    masked = generator_loss(trainer.model(inputs, prefix_pad_mask=prompts == PAD), targets, trainer.weights)[0]
    torch.manual_seed(0)
    unmasked = generator_loss(trainer.model(inputs), targets, trainer.weights)[0]
    assert torch.equal(loss, masked) and not torch.equal(loss, unmasked)
    trainer.fit()
    evaluation = records(tmp_path, "eval")
    assert len(evaluation) == 2
    for record in evaluation:
        assert record["valid_windows"] == 32 and record["valid_short_windows"] == 32
        assert record["valid_short_cross_entropy"] > 0 and len(record["valid_short_cross_entropy_by_level"]) == 4
        assert set(record["valid_short_cross_entropy_by_prompt_length"]) == {"1-15"}
        assert record["valid_short_windows_by_prompt_length"] == {"1-15": 32}
        assert record["valid_short_mismatched_cross_entropy"] > 0
    # the short metrics are those of the fixed short validation pairs
    direct = continuation_metrics(trainer.vqvae, trainer.model, trainer.valid_windows, EOS, trainer.precision, 16, 32,
                                  short_windows=32)
    assert direct["short_cross_entropy"] == pytest.approx(evaluation[-1]["valid_short_cross_entropy"], rel=1e-12)
    assert direct["cross_entropy"] == pytest.approx(evaluation[-1]["valid_cross_entropy"], rel=1e-12)
    # measured with the prompts' padding masked, as generation masks it
    pairs, generator = trainer.valid_windows, trainer.model.eval()
    short = pairs.short_evaluation_indices(32)
    prompts = torch.from_numpy(pairs.prompts(short))
    inputs, targets = generator_inputs(trainer.vqvae, generator, torch.from_numpy(pairs.get(short)), EOS,
                                       prompts=prompts)
    with torch.no_grad():
        masked = per_position_cross_entropy(generator(inputs, prefix_pad_mask=prompts == PAD), targets).mean()
        unmasked = per_position_cross_entropy(generator(inputs), targets).mean()
    assert direct["short_cross_entropy"] == pytest.approx(float(masked), rel=1e-5)
    assert direct["short_cross_entropy"] != pytest.approx(float(unmasked), rel=1e-5)


def test_short_prompts_are_padded_and_masked_with_the_prompt_pad_id_not_the_data_pad_id(dataset, trained_tokenizer,
                                                                                         tmp_path):
    """model.prefix_pad_token_id and data.pad_token_id are distinct ids: the short prompts are padded with the
    first and both the training loss and the evaluation mask by it; the second only pads successors."""
    spare = VOCAB - 1  # an id of the test vocabulary taken out of the toy streams below
    data = dict(dataset["data"])
    for split in ("train", "valid"):
        tokens = np.fromfile(data[f"{split}_bin"], dtype=np.uint16)
        tokens[tokens == spare] = spare - 1
        path = tmp_path / f"{split}.bin"
        tokens.tofile(path)
        data[f"{split}_bin"] = str(path)
    raw = OmegaConf.to_container(short_config(data, tmp_path / "run", trained_tokenizer["path"], line_end=0.0))
    raw["model"]["prefix_pad_token_id"] = spare
    trainer = GeneratorTrainer(finalize_config(raw))
    assert trainer.valid_windows.spec.pad_token_id == PAD != spare
    # training: a short prompt is padded with the prompt pad id, and the loss masks the positions holding it
    prompts, successors, replacements = trainer.host_batch(2, 1, 8)
    short = trainer.train_indices(2, 1, 8) >= trainer.train_windows.full_count
    assert short.any() and not (prompts == PAD).any()
    assert np.array_equal((prompts == spare).any(dim=1).numpy(), short)
    inputs, targets = generator_inputs(trainer.vqvae, trainer.model, successors, EOS, trainer.rates, None, None,
                                       replacements, prompts=prompts)
    torch.manual_seed(0)
    loss, _ = trainer.micro_batch_loss((prompts, successors, replacements), 2, 1)
    torch.manual_seed(0)
    masked = generator_loss(trainer.model(inputs, prefix_pad_mask=prompts == spare), targets, trainer.weights)[0]
    torch.manual_seed(0)
    by_data_pad = generator_loss(trainer.model(inputs, prefix_pad_mask=prompts == PAD), targets, trainer.weights)[0]
    assert torch.equal(loss, masked) and not torch.equal(loss, by_data_pad)
    # evaluation: the short metrics are those of the forward masked by the prompt pad id
    pairs, generator = trainer.valid_windows, trainer.model.eval()
    direct = continuation_metrics(trainer.vqvae, generator, pairs, EOS, trainer.precision, 16, 32, short_windows=32)
    indices = pairs.short_evaluation_indices(32)
    prompts = torch.from_numpy(pairs.prompts(indices))
    assert (prompts == spare).any(dim=1).all() and not (prompts == PAD).any()
    inputs, targets = generator_inputs(trainer.vqvae, generator, torch.from_numpy(pairs.get(indices)), EOS,
                                       prompts=prompts)
    with torch.no_grad():
        masked = per_position_cross_entropy(generator(inputs, prefix_pad_mask=prompts == spare), targets).mean()
        by_data_pad = per_position_cross_entropy(generator(inputs, prefix_pad_mask=prompts == PAD), targets).mean()
    assert direct["short_cross_entropy"] == pytest.approx(float(masked), rel=1e-5)
    assert direct["short_cross_entropy"] != pytest.approx(float(by_data_pad), rel=1e-5)


def test_short_prompt_metrics_are_bucketed_by_prompt_length():
    assert prompt_length_buckets(128) == [(1, 15), (16, 31), (32, 63), (64, 95), (96, 127)]
    assert prompt_length_buckets(16) == [(1, 15)] and prompt_length_buckets(40) == [(1, 15), (16, 31), (32, 39)]


@pytest.mark.parametrize("options", [{}, {"level_attention": True}, {"loss_chunk_windows": 3}, {"ema": True}],
                         ids=["default attention", "level attention", "chunked loss", "weight EMA"])
def test_a_resumed_short_prompt_run_reproduces_the_uninterrupted_run(dataset, trained_tokenizer, tmp_path, options):
    def make(run_dir, resume=False):
        train = {key: value for key, value in options.items() if key != "ema"}
        config = short_config(dataset["data"], run_dir, trained_tokenizer["path"], **train)
        config.train.ema.enabled = bool(options.get("ema"))
        config.eval.every_steps = 3
        return GeneratorTrainer(config, resume=resume)

    straight = make(tmp_path / "straight")
    assert straight.config.train.prefetch_batches  # batches prepared ahead
    assert straight.fit()["step"] == 6
    first_half = make(tmp_path / "resumed")
    interrupt_after(first_half, 3)
    with pytest.raises(Interrupted):
        first_half.fit()
    resumed = make(tmp_path / "resumed", resume=True)
    assert resumed.step == 3 and resumed.fit()["step"] == 6
    assert_same_run(resumed, straight, tmp_path / "resumed", tmp_path / "straight")
    a, b = run_records(tmp_path / "straight", "eval")[-1], run_records(tmp_path / "resumed", "eval")[-1]
    assert a == b and "valid_short_cross_entropy" in a
    assert ("valid_short_cross_entropy_ema" in a) == bool(options.get("ema"))


def test_short_prompt_runs_prefetch_and_read_cached_codes_bit_for_bit_the_same(dataset, trained_tokenizer, tmp_path):
    codes_dir = tmp_path / "codes"
    config = short_config(dataset["data"], tmp_path / "unused", trained_tokenizer["path"])
    results = encode_for_config(config, ("train", "valid"), out=codes_dir, device="cpu")
    probe = GeneratorTrainer(config)
    # the cache holds the successors of the short pairs too, after the full ones
    assert [r["count"] for r in results] == [len(probe.train_windows), len(probe.valid_windows)]
    assert probe.valid_windows.short_count > 0
    runs = {}
    for name, prefetch, cached in (("plain", False, False), ("prefetch", True, False), ("cached", True, True)):
        config = short_config(dataset["data"], tmp_path / name, trained_tokenizer["path"], prefetch_batches=prefetch)
        config.data.codes_dir = str(codes_dir) if cached else None
        config.eval.every_steps = 3
        trainer = GeneratorTrainer(config)
        assert (trainer.valid_codes is not None) == cached
        trainer.fit()
        runs[name] = (run_records(tmp_path / name), run_records(tmp_path / name, "eval"),
                      {key: value.clone() for key, value in trainer.model.state_dict().items()})
    for name in ("prefetch", "cached"):
        assert runs[name][0] == runs["plain"][0] and runs[name][1] == runs["plain"][1], name
        assert all(torch.equal(value, runs[name][2][key]) for key, value in runs["plain"][2].items()), name
    # codes of pairs without short prompts (or with other cuts) are never taken for these
    full_codes = tmp_path / "full-codes"
    encode_for_config(continuation_config(dataset["data"], tmp_path / "x", trained_tokenizer["path"]), ("train",),
                      out=full_codes, device="cpu")
    config = short_config(dataset["data"], tmp_path / "wrong", trained_tokenizer["path"])
    config.data.codes_dir = str(full_codes)
    with pytest.raises(ValueError, match="window count"):
        GeneratorTrainer(config)


def test_a_padded_prompt_gets_a_note_only_when_the_model_was_not_trained_on_it():
    assert prompt_window([5] * 20, 16, PAD) == ([5] * 16, None)
    prompt, note = prompt_window([5] * 6, 16, PAD)
    assert prompt == [5] * 6 + [PAD] * 10 and "fewer than the 16 the model was trained with" in note
    trained = {"fraction": 0.5, "min_prompt_tokens": 4, "line_end": 0.9}
    assert prompt_window([5] * 6, 16, PAD, trained) == ([5] * 6 + [PAD] * 10, None)
    assert prompt_window([5] * 4, 16, PAD, trained)[1] is None
    prompt, note = prompt_window([5] * 3, 16, PAD, trained)
    assert prompt == [5] * 3 + [PAD] * 13 and "fewer than the 4 of the shortest prompts" in note


@pytest.fixture(scope="module")
def short_export(dataset, trained_tokenizer, tmp_path_factory):
    """A short-prompt run of 2 updates, exported."""
    root = tmp_path_factory.mktemp("short")
    config = short_config(dataset["data"], root / "run", trained_tokenizer["path"], max_steps=2)
    GeneratorTrainer(config).fit()
    export(root / "export", generator_run=root / "run")
    return {"root": root, "config": config, "export": root / "export"}


def test_the_export_of_a_short_prompt_run_records_them_for_continue(short_export, exported, dataset, capsys):
    inference = torch.load(short_export["export"] / "generator.pt", weights_only=True)["inference"]
    assert inference[SHORT_PROMPTS_KEY] == {"fraction": 0.5, "min_prompt_tokens": 4, "line_end": 0.9}
    assert SHORT_PROMPTS_KEY not in torch.load(exported / "generator.pt", weights_only=True)["inference"]
    # upstream's prompts in the export: full validation pairs, as without short prompts
    prompts = pickle.loads((short_export["export"] / "prompts.pickle").read_bytes())
    assert all(PAD not in prompt for prompt in prompts)
    runtime = load_runtime(short_export["export"], device="cpu")
    assert runtime.provenance["short_prompts"]["min_prompt_tokens"] == 4
    assert "short_prompts" not in load_runtime(exported, device="cpu").provenance
    text = runtime.decode(list(range(10, 16)), cut_at_eos=False)
    result = continue_prompt(runtime, text, temperature=0)
    assert result["prompt_tokens"] == 6 and result["note"] is None
    assert "shortest prompts" in continue_prompt(runtime, text[:2], temperature=0)["note"]


def test_continue_eval_measures_short_prompts_whatever_the_training_share(short_export, exported, toy):
    result = evaluate_export(short_export["export"], short_export["config"], max_windows=8, greedy_windows=4,
                             batch_size=8, device="cpu")
    continuation = result["continuation"]
    valid = open_pairs(short_export["config"].data, "valid", WINDOW, min_successor_tokens=4, prompt_pad_token_id=PAD)
    assert result["pairs"] == len(valid) and result["short_pairs"] > 0  # the stories with 4 + 4 tokens
    # the count of the short pairs alone (one per story with 4 + 4 tokens), not of all pairs
    short_valid = generator_windows(short_export["config"], "valid", WINDOW, short_prompts=True)
    assert result["short_pairs"] == short_valid.short_count != len(short_valid)
    assert result["short_pairs"] == len(short_valid.short_evaluation_indices())
    assert continuation["short_windows"] == 8 and continuation["short_windows_by_prompt_length"] == {"1-15": 8}
    assert continuation["short_cross_entropy"] > 0 and continuation["windows"] == 8
    # the same short pairs with a config that does not train them (share 0): the cuts do not depend on the share
    raw = OmegaConf.to_container(short_export["config"])
    raw["continuation"]["short_prompt_fraction"] = 0.0
    same = evaluate_export(short_export["export"], finalize_config(raw), max_windows=8, greedy_windows=4,
                           batch_size=8, device="cpu")
    assert same["continuation"] == continuation
    # a config whose short prompts cannot be cut (the default 16 tokens of a 16-token window) measures full ones only
    plain = evaluate_export(exported, toy["config"], max_windows=8, greedy_windows=4, batch_size=8, device="cpu")
    assert plain["short_pairs"].startswith("not measured") and "short_windows" not in plain["continuation"]


@pytest.mark.parametrize("missing", ["file", "name"], ids=["vocabulary file gone", "no vocabulary named"])
def test_continue_eval_without_the_bpe_vocabulary_measures_full_pairs_unless_short_prompts_are_trained(
        short_export, tmp_path, monkeypatch, missing):
    """A hand-assembled export without its BPE vocabulary: the short pairs' line-end cuts cannot be made. A config
    that does not train short prompts measures the full pairs and says why; one that trains them stops."""
    moved = tmp_path / "export"
    shutil.copytree(short_export["export"], moved)
    (moved / "bpe_vocab.pickle").unlink()
    if missing == "name":
        payload = torch.load(moved / "tokenizer.pt", weights_only=True)
        del payload["inference"]["config"]["pre_tokenizer"]["vocab_file_path"]
        torch.save(payload, moved / "tokenizer.pt")
    monkeypatch.chdir(tmp_path)  # the recorded relative path (bpe_vocab.pickle) is not found from here either
    raw = OmegaConf.to_container(short_export["config"])
    raw["continuation"]["short_prompt_fraction"] = 0.0
    settings = {"max_windows": 8, "greedy_windows": 4, "batch_size": 8, "device": "cpu"}
    result = evaluate_export(moved, finalize_config(raw), **settings)
    reference = evaluate_export(short_export["export"], finalize_config(raw), **settings)
    assert result["short_pairs"].startswith("not measured") and "vocabulary" in result["short_pairs"]
    assert result["pairs"] == reference["pairs"] and result["greedy"] == reference["greedy"]
    assert result["continuation"] == {key: value for key, value in reference["continuation"].items()
                                      if not key.startswith("short_")}
    with pytest.raises(FileNotFoundError if missing == "file" else ValueError, match="vocabulary"):
        evaluate_export(moved, short_export["config"], **settings)


def test_continue_eval_refuses_a_config_whose_prompt_pad_id_is_not_the_exports(short_export):
    raw = OmegaConf.to_container(short_export["config"])
    raw["model"]["prefix_pad_token_id"] = PAD + 1
    with pytest.raises(ValueError, match=f"prefix_pad_token_id \\({PAD + 1}\\) is not the one of .* \\({PAD}\\)"):
        evaluate_export(short_export["export"], finalize_config(raw), max_windows=8, greedy_windows=4, batch_size=8,
                        device="cpu")


def without_short_pairs(monkeypatch, module, splits=("train", "valid")):
    """`generator_windows` of `module` giving no short pairs for `splits`, as a data set without room for any."""
    real = module.generator_windows

    def windows(config, split, window_length, short_prompts=None, vocab=None):
        if split in splits:
            short_prompts = False
        return real(config, split, window_length, short_prompts=short_prompts, vocab=vocab)

    monkeypatch.setattr(module, "generator_windows", windows)


@pytest.mark.parametrize("split", ["train", "valid"])
def test_a_short_prompt_run_refuses_a_split_without_short_pairs_before_training(dataset, trained_tokenizer, tmp_path,
                                                                                monkeypatch, split):
    from ncm_train import generator_trainer

    without_short_pairs(monkeypatch, generator_trainer, splits=(split,))
    config = short_config(dataset["data"], tmp_path / "run", trained_tokenizer["path"], max_steps=2)
    with pytest.raises(ValueError, match=f"short_prompt_fraction is 0.5, but the {split} split has no short pairs: "
                                         f"no story holds continuation.min_prompt_tokens \\(4\\) tokens and 4 more"):
        GeneratorTrainer(config)
    assert not (tmp_path / "run" / "metrics.jsonl").exists()


def test_continue_eval_reports_short_pairs_not_measured_when_there_are_none(short_export, monkeypatch):
    import ncm_train.data as data

    settings = {"max_windows": 8, "greedy_windows": 4, "batch_size": 8, "device": "cpu"}
    reference = evaluate_export(short_export["export"], short_export["config"], **settings)
    without_short_pairs(monkeypatch, data)
    result = evaluate_export(short_export["export"], short_export["config"], **settings)
    assert result["short_pairs"] == ("not measured: no short pairs (no validation story holds "
                                     "continuation.min_prompt_tokens (4) tokens and 4 more)")
    assert result["continuation"] == {key: value for key, value in reference["continuation"].items()
                                      if not key.startswith("short_")}
    assert result["pairs"] == reference["pairs"] and result["greedy"] == reference["greedy"]


def test_the_short_prompt_metrics_are_those_of_the_masked_forward_bucket_by_bucket(dataset, trained_tokenizer,
                                                                                   tmp_path, monkeypatch):
    """Every short_* metric by hand from the masked forward: the mismatched pass masks its own prompts' padding, and
    a prompt-length bucket is the per-position cross-entropy of exactly the pairs whose prompt length is in it
    (finer buckets than the 16-token test window has, so that the prompts of 4..15 tokens fall in three)."""
    buckets = [(1, 7), (8, 11), (12, 15)]
    monkeypatch.setattr("ncm_train.evaluation.prompt_length_buckets", lambda width: buckets)
    config = short_config(dataset["data"], tmp_path, trained_tokenizer["path"], line_end=0.0, max_steps=6)
    trainer = GeneratorTrainer(config)
    trainer.fit()
    vqvae, generator, pairs = trainer.vqvae, trainer.model.eval(), trainer.valid_windows
    direct = continuation_metrics(vqvae, generator, pairs, EOS, trainer.precision, 16, 32, short_windows=32)
    short = pairs.short_evaluation_indices(32)
    successors = torch.from_numpy(pairs.get(short))

    def masked(prompt_indices):
        prompts = torch.from_numpy(pairs.prompts(prompt_indices))
        inputs, targets = generator_inputs(vqvae, generator, successors, EOS, prompts=prompts)
        with torch.no_grad():
            logits = generator(inputs, prefix_pad_mask=prompts == PAD)
        return per_position_cross_entropy(logits, targets).double(), (logits.argmax(dim=-1) == targets).double()

    loss, hits = masked(short)
    mismatched, _ = masked(mismatched_indices(pairs, short))
    lengths = predicted_lengths(vqvae, generator)
    assert hits.sum() > 0  # accuracies that are not all 0
    assert direct["short_cross_entropy"] == pytest.approx(float(loss.mean()), rel=1e-6)
    assert direct["short_mismatched_cross_entropy"] == pytest.approx(float(mismatched.mean()), rel=1e-6)
    assert direct["short_accuracy_by_level"] == pytest.approx(
        [float(level.mean()) for level in hits.split(lengths, dim=1)], rel=1e-6)
    assert direct["short_cross_entropy_by_level"] == pytest.approx(
        [float(level.mean()) for level in loss.split(lengths, dim=1)], rel=1e-6)
    assert direct["short_cross_entropy_by_level"] != pytest.approx(direct["cross_entropy_by_level"], rel=1e-6)
    assert direct["short_cross_entropy_after_first"] == pytest.approx(float(loss[:, lengths[0]:].mean()), rel=1e-6)
    prompt_lengths = pairs.prompt_lengths(short)
    expected, counts = {}, {}
    for low, high in buckets:
        inside = torch.from_numpy((prompt_lengths >= low) & (prompt_lengths <= high))
        if inside.any():
            expected[f"{low}-{high}"], counts[f"{low}-{high}"] = float(loss[inside].mean()), int(inside.sum())
    assert len(counts) >= 2 and sum(counts.values()) == 32
    assert direct["short_windows_by_prompt_length"] == counts
    assert direct["short_cross_entropy_by_prompt_length"] == pytest.approx(expected, rel=1e-6)
    # the buckets' values are the count-weighted parts of the short cross-entropy
    by_length = direct["short_cross_entropy_by_prompt_length"]
    assert sum(by_length[label] * count for label, count in counts.items()) / 32 == \
        pytest.approx(direct["short_cross_entropy"], rel=1e-6)


def test_the_short_prompt_metrics_of_a_weight_ema_are_those_of_the_averaged_weights(dataset, trained_tokenizer,
                                                                                    tmp_path):
    config = short_config(dataset["data"], tmp_path, trained_tokenizer["path"])
    config.train.ema.enabled = True
    trainer = GeneratorTrainer(config)
    trainer.fit()
    result = trainer.evaluate()
    batch_size, max_windows = int(trainer.config.eval.batch_size), int(trainer.config.eval.max_windows)
    with trainer.weight_ema.swapped_into(trainer.model):
        by_hand = continuation_metrics(trainer.vqvae, trainer.model, trainer.valid_windows, EOS, trainer.precision,
                                       batch_size, max_windows, short_windows=max_windows)
    assert result["valid_short_cross_entropy_ema"] == by_hand["short_cross_entropy"]
    assert result["valid_short_cross_entropy_ema"] != result["valid_short_cross_entropy"]
    assert result["valid_short_cross_entropy_by_prompt_length_ema"] == by_hand["short_cross_entropy_by_prompt_length"]
    assert result["valid_short_cross_entropy_by_prompt_length_ema"] != \
        result["valid_short_cross_entropy_by_prompt_length"]


# A 6-update continuation run with a weight EMA (decay 0.9) and evaluations at 3 and 6, computed with the code of
# e57c7fc (before short prompts) on macOS arm64, CPU, torch 2.15.0.
BEFORE_SHORT_PROMPTS = {
    "machine": ("darwin", "arm64", "2.15.0"),
    "tokenizer": "7877227667d963f430ca5b452d1f281a59f0113989af19e601b97c91ed9afafa",
    "losses": [2.81764554977417, 2.7916064262390137, 2.753826141357422, 2.7097370624542236, 2.690676212310791,
               2.673908233642578],
    "grad_norms": [0.3936848044395447, 0.3889150619506836, 0.3885299563407898, 0.4016864001750946,
                   0.3969600200653076, 0.40393006801605225],
    "valid_cross_entropy": [2.7021497323595245, 2.660577186222734],
    "valid_cross_entropy_ema": [2.7170394330189147, 2.666014424685774],
    "valid_mismatched_cross_entropy": [2.7021593677586524, 2.6605915529974578],
    "weights": "8d456276cae1f8b6c154e398d10ba53ae02703042129da23688ea0bf6c5a2d2f",
}


def test_short_prompts_off_keeps_the_continuation_runs_of_before(dataset, trained_tokenizer, tmp_path):
    config = ema_continuation_config(dataset, tmp_path, trained_tokenizer["path"])
    config.train.ema.decay = 0.9
    trainer = GeneratorTrainer(config)
    assert trainer.train_windows.short_count == 0 and trainer.valid_windows.short_count == 0
    trainer.fit()
    if (sys.platform, platform.machine(), torch.__version__) != BEFORE_SHORT_PROMPTS["machine"]:
        pytest.skip(f"the numbers from before short prompts were computed on {BEFORE_SHORT_PROMPTS['machine']}")
    tokenizer = torch.load(trained_tokenizer["path"], weights_only=True)["model"]
    assert state_fingerprint(tokenizer) == BEFORE_SHORT_PROMPTS["tokenizer"]  # the same input as then
    train, evaluation = records(tmp_path), records(tmp_path, "eval")
    assert [r["loss"] for r in train] == BEFORE_SHORT_PROMPTS["losses"]
    assert [r["grad_norm"] for r in train] == BEFORE_SHORT_PROMPTS["grad_norms"]
    for key in ("valid_cross_entropy", "valid_cross_entropy_ema", "valid_mismatched_cross_entropy"):
        assert [r[key] for r in evaluation] == BEFORE_SHORT_PROMPTS[key], key
    assert not any(key.startswith("valid_short") for record in evaluation for key in record)
    assert state_fingerprint(trainer.model.state_dict()) == BEFORE_SHORT_PROMPTS["weights"]


def bpe_tokenizer(merges):
    """Upstream's BPE tokenizer over single bytes (ids 2..257) and `merges` (pairs of byte strings, in order)."""
    from tokenization.bpe_tokenizer import BPETokenizer

    vocab = {EOS: b"<|endoftext|>", PAD: b"<|pad|>", **{2 + byte: bytes([byte]) for byte in range(256)}}
    for first, second in merges:
        vocab[len(vocab)] = first + second
    special = {"eos_token": "<|endoftext|>", "pad_token": "<|pad|>"}
    return BPETokenizer(vocab, list(merges), special), vocab


def test_a_short_prompt_ends_as_a_prompts_file_prompt_does_with_its_line_break_held_back():
    """A short training prompt cut at a line end is what `continue --prompts-jsonl` gives the model for a prompt that
    ends at that line (its trailing line break held back), and the successor starts with that line break, which
    `heal_completion` takes off the model's text."""
    tokenizer, vocab = bpe_tokenizer([(b"\n", b" "), (b"\n ", b" "), (b"d", b"e"), (b"de", b"f"), (b" ", b" "),
                                      (b"\n", b"\n"), (b"e", b"n"), (b"en", b"d")])
    more = "\ndef sub(x, y)\n  x - y\nend\n" * 2  # files longer than a window and 4 tokens: full pairs too
    files = ["# Add two numbers.\n# add(1, 2) is 3\ndef add(x, y)\n  x + y\nend\n" + more,
             "def name(a)\n  return a * 2\nend\n\ndef other\n  nil\nend\n" + more,
             "# frozen\nclass Box\n  def size\n    @size\n  end\nend\n" + more]
    ids = [tokenizer.encode(text) + [EOS] for text in files]
    tokens = np.asarray([token for file in ids for token in file] * 40, dtype=np.uint16)
    offsets = np.concatenate([[0], np.cumsum([len(file) for file in ids] * 40)])
    pairs = WindowPairs(tokens, offsets, 64, min_successor_tokens=4, pad_token_id=PAD,
                        short_prompts=short_prompts(min_tokens=4, line_end=1.0, tables=line_end_tables(vocab)))
    short = pairs.short_evaluation_indices()
    assert short_prompt_stats(pairs)["line_end_share"] == 1.0
    cut_lines = set()
    for index in short:
        count = int(pairs.prompt_lengths([index])[0])
        prompt_ids = pairs.prompts([index])[0][:count].tolist()
        successor = pairs.get([index])[0][: pairs.successor_lengths([index])[0]].tolist()
        prompt_text = tokenizer.decode(prompt_ids)
        # the prompt as a prompts file holds it: up to the end of its line, with the line break
        stripped, suffix = split_trailing_whitespace(prompt_text + "\n")
        assert (stripped, suffix) == (prompt_text, "\n")
        assert tokenizer.encode(stripped) == prompt_ids  # what the batch mode gives the model
        written = tokenizer.decode(successor)
        healed, aligned = heal_completion(written, suffix)
        assert aligned and stripped + suffix + healed == prompt_text + written
        cut_lines.add(prompt_text.rsplit("\n", 1)[-1])
    assert "def add(x, y)" in cut_lines and len(cut_lines) > 3  # the cuts land on many lines, def lines among them
    # and the other way round: a MultiPL-E-like prompt ends at such a cut of its file
    prompt = "# Add two numbers.\n# add(1, 2) is 3\ndef add(x, y)\n"
    stripped, suffix = split_trailing_whitespace(prompt)
    head, whole = tokenizer.encode(stripped), tokenizer.encode(files[0])
    breaks, clean = line_end_tables(vocab)
    assert whole[: len(head)] == head and breaks[whole[len(head)]] and clean[head[-1]]
