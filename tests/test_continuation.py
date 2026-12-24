"""Continuation: the window before as the generator's prefix, the next window as its output."""

import copy
import json
import os
import pickle
import platform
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
from ncm_train.conditioning import generator_inputs, inputs_from_codes, prompt_prefix
from ncm_train.config import LEGACY_VALUES, finalize_config, with_defaults
from ncm_train.continuation import (
    compare_tokens,
    continue_jsonl,
    continue_prompt,
    edit_distance,
    evaluate_export,
    load_runtime,
    prompt_seed,
    read_prompts,
)
from ncm_train.data import TokenWindows, WindowPairs, WindowSpec, open_pairs
from ncm_train.evaluation import continuation_metrics, mismatched_indices
from ncm_train.export import ema_text, export
from ncm_train.generator_forward import GeneratorForward, head_logits, hidden_states, level_layout
from ncm_train.generator_trainer import GeneratorTrainer
from ncm_train.tokenizer_trainer import TokenizerTrainer
from ncm_train.upstream import encode_codes
from ncm_train.weight_ema import CHECKPOINT_KEY as EMA_STATE_KEY

FIRST_LEVEL_HEAD = ["lm_head_l0.log_inv_T", "lm_head_l0.proj.weight"]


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
    assert config.continuation == {"enabled": False, "min_successor_tokens": None} and config.train.init_from is None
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
    assert filled["continuation"] == {"enabled": False, "min_successor_tokens": None}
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
    with pytest.raises(SystemExit, match="unconditional generator"):
        main(["continue", "--checkpoint-dir", str(toy["root"] / "baseline"), "--prompt", "x", "--device", "cpu"])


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
    assert recipe.continuation == {"enabled": True, "min_successor_tokens": 32}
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
