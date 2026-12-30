"""The ncm-repo (M3) training loop on CPU: a tiny run end to end on synthetic packed data (written with m3data's
writer), resume and the 2k -> 8k phase switch (bit-identical to the uninterrupted run), the loader rule, the
validation subset, the loss, the checkpoint layout the ncm-repo export reads, the split fallback and checkpointing in
training, the compile path, the configs."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from repo_packed import write_packed

from conftest import CODEBOOK, EOS, LEVELS, WINDOW
from ncm_train.checkpoint import list_checkpoints, load_checkpoint
from ncm_train.config import apply_indexed_overrides, finalize_config, load_config, split_indexed_overrides
from ncm_train.repo_config import REPO_GENERATION_KEYS
from ncm_train.repo_data import PackedSplit, find_pass_dirs
from ncm_train.repo_model import CONTEXT_EMBEDDING
from ncm_train.repo_trainer import RepoTrainer, repo_loss
from ncm_train.schedule import wsd_learning_rate
from ncm_train.upstream import REPO_ROOT
from ncm_train.weight_ema import CHECKPOINT_KEY as EMA_STATE_KEY


@pytest.fixture(scope="module")
def packed(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("packed")
    write_packed(root, "train", "code", passes=2, sequences=12, length=64, part_sequences=2, seed=1)
    # English: documents of 33 tokens, so some start exactly at a 2k-piece boundary (format v3: r_0 in the previous doc)
    write_packed(root, "train", "english", passes=1, sequences=6, length=64, part_sequences=2, seed=2, doc_tokens=33)
    write_packed(root, "validation", "code", passes=1, sequences=8, length=64, part_sequences=2, seed=3)
    return root


def repo_config(tokenizer: dict, packed: Path, run_dir: Path, overrides: list[str] | None = None):
    config = {
        "stage": "generator",
        "task": "tiny-repo",
        "seed": 7,
        "device": "cpu",
        "run_dir": str(run_dir),
        "model": {"arch": "ncm-repo", "n_layer": 2, "n_head": 2, "n_embd": 32,
                  "vocab_size": [CODEBOOK] * (len(LEVELS) - 1), "flex_block_size": 16},
        "tokenizer": {"path": str(tokenizer["path"])},
        "data": {"train": [str(packed / "train")], "valid": [str(packed / "validation")], "eos_token_id": EOS,
                 "buffer_parts": 2},
        "train": {
            "phases": [
                {"name": "short", "seq_len": 2 * WINDOW, "steps": 3, "global_batch_size": 4, "batch_size": 2,
                 "eval_sequences": 4, "eval_batch_size": 2},
                {"name": "long", "seq_len": 4 * WINDOW, "steps": 2, "global_batch_size": 2, "batch_size": 1,
                 "checkpointing": "full", "eval_sequences": 2},
            ],
            "precision": "fp32",
            "attention": "dense",
            "loss_chunk_windows": 1,
            "lr": {"peak": 3e-3, "floor": 3e-4, "warmup_steps": 2},
            "optimizer": {"weight_decay": 0.1},
            "ema": {"enabled": True},
        },
        "log": {"every_steps": 1},
        "checkpoint": {"every_steps": 1, "every_minutes": 0, "keep": 0},
        "eval": {"every_steps": 2},
    }
    plain, indexed = split_indexed_overrides(overrides)
    merged = OmegaConf.merge(OmegaConf.create(config), OmegaConf.from_dotlist(plain))
    apply_indexed_overrides(merged, indexed)
    return finalize_config(merged)


def final_state(run_dir: Path) -> dict:
    found = list_checkpoints(run_dir / "checkpoints")
    return load_checkpoint(found[-1][1])


def records(run_dir: Path, event: str) -> list[dict]:
    lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    return [r for r in map(json.loads, lines) if r.get("event") == event]


def assert_same_state(a: dict, b: dict) -> None:
    assert a["step"] == b["step"]
    for name, tensor in a["model"].items():
        assert torch.equal(tensor, b["model"][name]), name
    ema_a, ema_b = a["extra"].get(EMA_STATE_KEY), b["extra"].get(EMA_STATE_KEY)
    assert (ema_a is None) == (ema_b is None)
    if ema_a is not None:
        for name, tensor in ema_a["parameters"].items():
            assert torch.equal(tensor, ema_b["parameters"][name]), name


@pytest.fixture(scope="module")
def full_run(trained_tokenizer, packed, tmp_path_factory) -> Path:
    run_dir = tmp_path_factory.mktemp("repo-run") / "run"
    summary = RepoTrainer(repo_config(trained_tokenizer, packed, run_dir)).fit()
    assert summary["finished"] and summary["step"] == 5
    return run_dir


# --- the run ---------------------------------------------------------------------------------------------------------


def test_tiny_run_end_to_end(full_run):
    train = records(full_run, "train")
    assert [r["step"] for r in train] == [1, 2, 3, 4, 5]
    assert all(np.isfinite(r["loss"]) for r in train)
    # 4 sequences of 32 tokens per update, then 2 of 64: windows and tokens per update follow the phase
    assert len(train[0]["cross_entropy_by_level"]) == len(LEVELS)
    evals = records(full_run, "eval")
    assert [(r["step"], r["valid_phase"]) for r in evals] == [(2, "short"), (3, "short"), (4, "long"), (5, "long")]
    assert evals[0]["valid_windows"] == 4 * 2 and evals[2]["valid_windows"] == 2 * 4
    assert set(evals[0]["valid_cross_entropy_by_context"]) == {"<128", "<1k", "<4k", ">=4k"}
    assert "valid_cross_entropy_ema" in evals[0]
    assert (full_run / "phases" / "short.pt").is_file()  # the end of phase 1 is kept
    assert load_checkpoint(full_run / "phases" / "short.pt")["step"] == 3


def test_learning_rate_is_wsd_with_the_decay_over_the_last_phase(full_run):
    rates = [r["lr"] for r in records(full_run, "train")]
    expected = [wsd_learning_rate(s, peak=3e-3, floor=3e-4, warmup_steps=2, max_steps=5, decay_steps=2)
                for s in range(5)]
    assert rates == pytest.approx(expected)
    assert rates[1] == pytest.approx(3e-3) and rates[2] == pytest.approx(3e-3) and rates[4] == pytest.approx(3e-4)


def test_checkpoint_has_what_the_ncm_repo_export_reads(full_run, trained_tokenizer):
    checkpoint = final_state(full_run)
    assert checkpoint["stage"] == "generator" and checkpoint["format"] == 1
    config = checkpoint["config"]
    assert config["model"]["arch"] == "ncm-repo"
    assert set(config["generation"]) <= set(REPO_GENERATION_KEYS) | {"cfg_scale"}
    assert {"decay", "warmup"} <= set(config["train"]["ema"])
    extra = checkpoint["extra"]
    assert extra["tokenizer_fingerprint"] and Path(extra["tokenizer_path"]) == Path(trained_tokenizer["path"]).resolve()
    assert EMA_STATE_KEY in extra and extra["phase"] == "long"
    # the model block in the checkpoint builds the model and its state loads strictly
    from ncm_train.generator_trainer import load_frozen_tokenizer
    from ncm_train.repo_model import NcmRepoModel

    vqvae, _, _ = load_frozen_tokenizer(trained_tokenizer["path"], torch.device("cpu"))
    NcmRepoModel(vqvae, config["model"]).load_state_dict(checkpoint["model"], strict=True)


def test_optimizer_has_three_groups_and_never_decays_the_context_embedding(trained_tokenizer, packed, tmp_path):
    trainer = RepoTrainer(repo_config(trained_tokenizer, packed, tmp_path / "run"))
    groups = trainer.optimizer.param_groups
    assert [g["name"] for g in groups] == ["decay", "no_decay", "context_embedding"]
    assert [g["weight_decay"] for g in groups] == [0.1, 0.0, 0.0]
    context = dict(trainer.model.named_parameters())[CONTEXT_EMBEDDING]
    assert any(p is context for p in groups[2]["params"])


# --- resume and phase switch -----------------------------------------------------------------------------------------


def test_resume_in_phase_one_crosses_the_switch_bit_identically(full_run, trained_tokenizer, packed, tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "checkpoints").mkdir(parents=True)
    shutil.copy(full_run / "checkpoints" / "step_00000001.pt", run_dir / "checkpoints")
    summary = RepoTrainer(repo_config(trained_tokenizer, packed, run_dir), resume=True).fit()
    assert summary["finished"]
    assert_same_state(final_state(full_run), final_state(run_dir))


def test_resume_at_the_phase_switch_with_another_micro_batch(full_run, trained_tokenizer, packed, tmp_path):
    """The items and their corruption are drawn per update: a resume with another per-process batch trains the same
    numbers (up to the order of the gradient sums)."""
    run_dir = tmp_path / "run"
    (run_dir / "checkpoints").mkdir(parents=True)
    shutil.copy(full_run / "checkpoints" / "step_00000003.pt", run_dir / "checkpoints")
    config = repo_config(trained_tokenizer, packed, run_dir, ["train.phases.1.batch_size=2"])
    RepoTrainer(config, resume=True).fit()
    a, b = final_state(full_run), final_state(run_dir)
    for name, tensor in a["model"].items():
        assert torch.allclose(tensor, b["model"][name], rtol=1e-5, atol=1e-6), name


def test_stop_at_phase_end_then_resume(full_run, trained_tokenizer, packed, tmp_path):
    run_dir = tmp_path / "run"
    config = repo_config(trained_tokenizer, packed, run_dir, ["train.stop_at_phase_end=true"])
    first = RepoTrainer(config).fit()
    assert first["step"] == 3 and not first["finished"] and "phase short done" in first["stopped"]
    assert (run_dir / "phases" / "short.pt").is_file()
    second = RepoTrainer(config, resume=True).fit()
    assert second["finished"] and second["step"] == 5
    assert_same_state(final_state(full_run), final_state(run_dir))
    assert [r["step"] for r in records(run_dir, "train")] == [1, 2, 3, 4, 5]


# --- data ------------------------------------------------------------------------------------------------------------


def test_loader_reads_every_item_once_per_epoch_shuffled_within_groups(packed):
    split = PackedSplit([packed / "train"], seed=11, buffer_parts=2)
    assert split.n_parts == 12 + 3 and split.n_sequences == 24 + 6
    for length in (32, 64):
        per = split.pieces_per_sequence(length)
        seen = []
        for group in range(len(split.groups(0))):
            items = [split.group_item(0, group, length, i) for i in range(split.group_items(0, group, length))]
            seen += [(int(s.prev), tuple(s.tokens.tolist())) for s in items]
            assert all(len(s.tokens) == length for s in items)
        assert len(seen) == split.n_sequences * per == len(set(seen))
        assert len(seen) == split.epoch_items(0, length)
    groups = split.groups(0)
    assert all(len(g) >= 2 for g in groups)
    assert [p for g in groups for p in g] == split.order(0)
    assert split.order(1) != split.order(0)  # the next epoch draws a new part order


def test_locate_continues_into_the_next_epoch(packed):
    split = PackedSplit([packed / "train"], seed=11, buffer_parts=2)
    total = split.epoch_items(0, 64)
    assert split.locate((0, 0), 64, total - 1)[0] == 0
    assert split.locate((0, 0), 64, total) == (1, 0, 0)
    epoch, group, offset = split.locate((0, 1), 64, 0)
    assert (epoch, group, offset) == (0, 1, 0)


def test_phase_two_starts_after_the_group_of_phase_ones_last_item(trained_tokenizer, packed, tmp_path):
    trainer = RepoTrainer(repo_config(trained_tokenizer, packed, tmp_path / "run"))
    starts = trainer.phase_starts()
    last = 3 * 4 - 1
    epoch, group, _ = trainer.train_data.locate((0, 0), 2 * WINDOW, last)
    assert starts == [(0, 0), trainer.train_data.next_group(epoch, group)]


def test_host_batch_does_not_depend_on_the_micro_batch(trained_tokenizer, packed, tmp_path):
    trainer = RepoTrainer(repo_config(trained_tokenizer, packed, tmp_path / "run"))
    whole = trainer.host_batch(1, 0, 4)
    halves = [trainer.host_batch(1, micro, 2) for micro in range(2)]
    for index, part in enumerate(whole):
        if part is None:
            assert all(h[index] is None for h in halves)
            continue
        assert torch.equal(part, torch.cat([h[index] for h in halves]))
    raw, raw_doc, windows, ctx_end, replacements = whole
    assert ctx_end is None and windows.shape == (4, 2, WINDOW) and raw.shape == (4, 2 * WINDOW)
    assert torch.equal(raw[:, 1:], windows.reshape(4, -1)[:, :-1])  # r_p = t_{p-1}
    assert replacements.shape == (4 * 2, sum(LEVELS[:-1]))


def test_validation_sample_is_fixed_stratified_and_spread(packed, tmp_path):
    root = tmp_path / "valid"
    write_packed(root, "validation", "code", passes=1, sequences=24, length=64, part_sequences=2, seed=4)
    write_packed(root, "validation", "english", passes=1, sequences=8, length=64, part_sequences=2, seed=5)
    split = PackedSplit([root / "validation"], seed=0, buffer_parts=2)
    sample = split.spread_sample(8, seed=3)
    again = PackedSplit([root / "validation"], seed=0, buffer_parts=2).spread_sample(8, seed=3)
    assert len(sample) == 8
    assert all(np.array_equal(a.tokens, b.tokens) for a, b in zip(sample, again, strict=True))
    code = {tuple(s.tokens.tolist()) for s in synthetic_split_sequences(root / "validation" / "code")}
    in_code = [tuple(s.tokens.tolist()) in code for s in sample]
    assert sum(in_code) == 6  # 24 of 32 sequences are code: 6 of 8 picks
    # spread: the code picks come from 6 different parts of its 12 (one pick per slice of 4 sequences = 2 parts)
    parts = [index // 2 for index, seq in enumerate(synthetic_split_sequences(root / "validation" / "code"))
             if any(np.array_equal(seq.tokens, s.tokens) for s in sample)]
    assert len(set(parts)) == 6
    assert len(split.spread_sample(100, seed=3)) == 32


def synthetic_split_sequences(directory: Path) -> list:
    from ncm_train.m3data.packed import PackedPass

    reader = PackedPass(directory / "pass-0")
    return [reader.sequence(i) for i in range(len(reader))]


def test_validation_items_are_the_same_text_at_both_lengths(trained_tokenizer, packed, tmp_path):
    trainer = RepoTrainer(repo_config(trained_tokenizer, packed, tmp_path / "run"))
    short, long = trainer.valid_items(0), trainer.valid_items(1)
    assert len(short) == 4 and len(long) == 2
    assert np.array_equal(np.concatenate([s.tokens for s in short]), np.concatenate([s.tokens for s in long]))


def test_format_v3_pieces_carry_r0_in_the_previous_doc(packed):
    """The synthetic data come from the real packer: some 2k pieces start at a true doc start (their first token the
    separator EOS, r_0 in the previous doc), which the layout must take as it is."""
    split = PackedSplit([packed / "train"], seed=11, buffer_parts=2)
    pieces_at_start = [p for g in range(len(split.groups(0)))
                       for p in (split.group_item(0, g, 32, i) for i in range(split.group_items(0, g, 32)))
                       if p.prev_doc is not None]
    assert pieces_at_start
    assert all(int(p.tokens[0]) == EOS and p.prev_doc != int(p.doc_ids[0]) for p in pieces_at_start)


def test_find_pass_dirs(packed):
    found = find_pass_dirs([packed / "train"])
    assert len(found) == 3 and all((d / "manifest.json").is_file() for d in found)
    assert find_pass_dirs([found[0]]) == [found[0]]
    with pytest.raises(FileNotFoundError):
        find_pass_dirs([packed / "nothing"])


# --- loss ------------------------------------------------------------------------------------------------------------


def test_loss_leaves_absent_windows_out_and_chunks_change_nothing(trained_tokenizer, packed, tmp_path):
    trainer = RepoTrainer(repo_config(trained_tokenizer, packed, tmp_path / "run"))
    torch.manual_seed(0)
    hidden = torch.randn(2, 3, sum(LEVELS), 32)
    targets = torch.randint(0, CODEBOOK, (2, 3, sum(LEVELS)))
    present = torch.tensor([[True, True, False], [True, False, True]])
    autocast = trainer.precision.autocast
    loss, per_position, count = repo_loss(trainer.model, hidden, targets, present, trainer.weights, 1, autocast)
    assert int(count) == 4
    other = targets.clone()
    other[0, 2] = (other[0, 2] + 1) % CODEBOOK  # an absent window's targets do not count
    again, _, _ = repo_loss(trainer.model, hidden, other, present, trainer.weights, 3, autocast)
    assert torch.allclose(loss, again, rtol=1e-6)
    logits = trainer.model.head_logits(hidden)
    reference = torch.nn.functional.cross_entropy(logits[present].reshape(-1, logits.shape[-1]),
                                                  targets[present].reshape(-1))
    assert torch.allclose(loss, reference, rtol=1e-5)  # loss alpha 0: the mean over every target code


# --- attention, checkpointing, compile in training --------------------------------------------------------------------


def one_update(config) -> tuple[float, dict]:
    trainer = RepoTrainer(config)
    batch_size, _ = trainer.batch_plan(0)
    loss, _ = trainer.micro_batch_loss(trainer.train_batch(0, 0, batch_size), 0, 0)
    loss.backward()
    return float(loss.detach()), {n: p.grad.clone() for n, p in trainer.model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("variant", [["train.attention=split", "train.split_chunk=7"],
                                     ["train.attention=split", "train.split_kernel=math"],
                                     ["train.phases.0.checkpointing=selective"],
                                     ["train.phases.0.checkpointing=full"]])
def test_split_attention_and_checkpointing_train_like_the_reference(trained_tokenizer, packed, tmp_path, variant):
    base_loss, base = one_update(repo_config(trained_tokenizer, packed, tmp_path / "a"))
    loss, grads = one_update(repo_config(trained_tokenizer, packed, tmp_path / "b", variant))
    assert loss == pytest.approx(base_loss, rel=1e-5)
    assert grads.keys() == base.keys()
    for name, grad in base.items():
        scale = float(grad.abs().max()) or 1e-12
        assert float((grads[name] - grad).abs().max()) <= 1e-4 * scale, name


def test_split_attention_run_end_to_end(trained_tokenizer, packed, tmp_path):
    config = repo_config(trained_tokenizer, packed, tmp_path / "run", ["train.attention=split"])
    summary = RepoTrainer(config).fit()
    assert summary["finished"] and np.isfinite(summary["last_logged_loss"])


def test_compile_path_smoke(trained_tokenizer, packed, tmp_path):
    """torch.compile of the ncm-repo forward on CPU (dense attention; FlexAttention's backward needs CUDA): two updates
    across the phase switch. Skipped when this machine cannot compile (no C++ compiler for inductor)."""
    config = repo_config(trained_tokenizer, packed, tmp_path / "run",
                         ["train.compile=true", "train.phases.0.steps=1", "train.phases.1.steps=1",
                          "eval.every_steps=0", "train.lr.warmup_steps=1"])
    try:
        summary = RepoTrainer(config).fit()
    except Exception as error:  # inductor needs a working compiler toolchain
        if "compile" in type(error).__module__ or "inductor" in str(error).lower() or "dynamo" in str(error).lower():
            pytest.skip(f"torch.compile does not work here: {type(error).__name__}")
        raise
    assert summary["finished"] and np.isfinite(summary["last_logged_loss"])


# --- build and config -------------------------------------------------------------------------------------------------


def test_flex_refuses_to_train_on_cpu(trained_tokenizer, packed, tmp_path):
    with pytest.raises(ValueError, match="needs CUDA"):
        RepoTrainer(repo_config(trained_tokenizer, packed, tmp_path / "run", ["train.attention=flex"]))


def test_pairs_v2_is_a_hook_until_chunk_3(trained_tokenizer, packed, tmp_path):
    with pytest.raises(NotImplementedError, match="pairs v2 loader"):
        RepoTrainer(repo_config(trained_tokenizer, packed, tmp_path / "run", ["data.source=pairs_v2"]))


def test_normal_init_keeps_the_context_embedding_from_the_compressor(trained_tokenizer, packed, tmp_path):
    trainer = RepoTrainer(repo_config(trained_tokenizer, packed, tmp_path / "run", ["train.init=normal"]))
    model = trainer.model
    expected = model.vqvae_local[0].encoder.wte.weight @ model.transformer.wte.weight.t() + model.transformer.wte.bias
    assert torch.allclose(model.ctx_wte.weight, expected, atol=1e-6)


def test_init_from_a_repo_run_takes_its_ema(full_run, trained_tokenizer, packed, tmp_path):
    config = repo_config(trained_tokenizer, packed, tmp_path / "run", [f"train.init_from={full_run}"])
    trainer = RepoTrainer(config)
    source = final_state(full_run)
    ema = source["extra"][EMA_STATE_KEY]["parameters"]
    state = trainer.model.state_dict()
    for name, tensor in ema.items():
        assert torch.equal(state[name], tensor), name
    assert trainer.init_record["weights"] == "ema"


def test_config_checks(trained_tokenizer, packed, tmp_path):
    good = dict(tokenizer=trained_tokenizer, packed=packed, run_dir=tmp_path)
    config = repo_config(**good)
    assert config.train.max_steps == 5 and config.model.positions == "baseline"
    assert config.train.phases[1].eval_batch_size == 1
    with pytest.raises(ValueError, match="must equal the phases"):
        repo_config(**good, overrides=["train.max_steps=7"])
    with pytest.raises(ValueError, match="multiple of"):
        repo_config(**good, overrides=["train.phases.0.batch_size=3"])
    with pytest.raises(ValueError, match="does not take"):
        repo_config(**good, overrides=["train.phases.0.typo=1"])
    with pytest.raises(ValueError, match="Unknown config keys"):
        repo_config(**good, overrides=["train.batch_size=4"])
    with pytest.raises(ValueError, match="cfg_scale"):
        repo_config(**good, overrides=["generation.cfg_scale=1.5"])
    with pytest.raises(ValueError, match="attention dropout"):
        repo_config(**good, overrides=["train.attention=split", "model.attention_dropout=0.1"])


def test_model_file_beside_the_config_and_model_overrides(tmp_path):
    (tmp_path / "model.yaml").write_text("model:\n  arch: ncm-repo\n  n_layer: 2\n  n_head: 2\n  n_embd: 32\n"
                                         "  vocab_size: [32, 32, 32]\n")
    (tmp_path / "train.yaml").write_text(
        "stage: generator\ntask: t\nrun_dir: r\nmodel_file: model.yaml\ntokenizer: {path: tok.pt}\n"
        "data: {train: [a], valid: [b]}\n"
        "train:\n  phases: [{seq_len: 32, steps: 1, global_batch_size: 1, batch_size: 1}]\n"
        "  lr: {peak: 1.0e-3, floor: 1.0e-4, warmup_steps: 1}\n  optimizer: {weight_decay: 0.1}\n")
    config = load_config(tmp_path / "train.yaml", ["model.positions=centres"])
    assert config.model.n_layer == 2 and config.model.positions == "centres" and config.model.arch == "ncm-repo"
    assert Path(config.model_file) == (tmp_path / "model.yaml").resolve()
    assert config.data.train == ["a"]


@pytest.mark.parametrize("name", ["train_m3a.yaml", "train_m3.yaml", "bench.yaml"])
def test_m3_training_configs_load(name):
    config = load_config(REPO_ROOT / "configs" / "m3" / name)
    assert config.model.arch == "ncm-repo" and config.stage == "generator"
    assert config.train.lr.shape == "wsd"
    copy.deepcopy(config)


def test_m3_config_phases_follow_the_design():
    m3 = load_config(REPO_ROOT / "configs" / "m3" / "train_m3.yaml")
    g1, g2 = m3.train.phases
    assert (g1.seq_len, g1.global_batch_size, g2.seq_len, g2.global_batch_size) == (2048, 256, 8192, 64)
    assert (g1.eval_sequences, g2.eval_sequences) == (1024, 256)
    assert m3.model.n_embd == 1536 and m3.train.lr.peak == pytest.approx(2.5e-4)
    assert m3.train.lr.floor == pytest.approx(2.5e-5) and m3.train.ema.enabled
    m3a = load_config(REPO_ROOT / "configs" / "m3" / "train_m3a.yaml")
    assert m3a.model.n_embd == 1024 and [p.seq_len for p in m3a.train.phases] == [2048, 8192]


def test_wsd_schedule():
    rates = [wsd_learning_rate(s, peak=1.0, floor=0.1, warmup_steps=2, max_steps=10, decay_steps=4) for s in range(10)]
    assert rates[:2] == pytest.approx([0.5, 1.0])
    assert rates[2:6] == pytest.approx([1.0] * 4)
    assert rates[6:] == pytest.approx([1.0, 0.7, 0.4, 0.1])
    assert wsd_learning_rate(9, peak=1.0, floor=0.1, warmup_steps=2, max_steps=10, decay_steps=0) == 1.0


# --- benchmark -------------------------------------------------------------------------------------------------------


def test_m3_bench_on_cpu(trained_tokenizer, packed, tmp_path):
    from ncm_train.repo_benchmark import SECTIONS, run_repo_benchmark

    config = OmegaConf.to_container(repo_config(trained_tokenizer, packed, tmp_path / "unused"), resolve=True)
    config["train"]["phases"] = config["train"]["phases"][:1]
    config["train"]["max_steps"] = None
    config["bench"] = {"warmup_steps": 1, "steps": 2, "variants": [
        {"name": "dense", "overrides": []},
        {"name": "split-full", "overrides": ["train.attention=split", "train.phases.0.checkpointing=full"]},
        {"name": "too-long", "overrides": ["train.phases.0.seq_len=48"]},  # 64-token sequences do not cut into 48
        {"name": "bad-override", "overrides": ["train.phases.0.checkpointing=bogus"]},
    ]}
    path = tmp_path / "bench.yaml"
    path.write_text(OmegaConf.to_yaml(OmegaConf.create(config)))
    out = tmp_path / "bench.jsonl"
    results = run_repo_benchmark(path, check_grads=True, out=out)  # each variant in its own process
    assert [r["variant"] for r in results] == ["dense", "split-full", "too-long", "bad-override"]
    for record in results[:2]:
        assert record["tokens_per_s"] > 0 and record["windows_per_s"] > 0 and record["updates_timed"] == 2
        assert all(f"{section}_ms" in record for section in SECTIONS)
        assert record["accumulation"] == 2 and record["seq_len"] == 2 * WINDOW
        assert record["grad_max_rel"] < 1e-4
        assert "peak_rss_gb" in record
    assert results[1]["attention"] == "split" and results[1]["checkpointing"] == "full"
    assert "error" in results[2] and "error" in results[3] and "checkpointing" in results[3]["error"]
    assert len(out.read_text().splitlines()) == 4


def test_cli_trains_and_evaluates_an_ncm_repo_config(trained_tokenizer, packed, tmp_path, capsys):
    from ncm_train.cli import main

    config = OmegaConf.to_container(repo_config(trained_tokenizer, packed, tmp_path / "run"), resolve=True)
    path = tmp_path / "train.yaml"
    path.write_text(OmegaConf.to_yaml(OmegaConf.create(config)))
    main(["generator", "--config", str(path), "train.phases.1.steps=1", "train.max_steps=null"])
    assert '"finished": true' in capsys.readouterr().out
    main(["evaluate", "--config", str(path), "--step", "1", "--eval-log", "evals-cli.jsonl", "train.phases.1.steps=1",
          "train.max_steps=null"])
    record = json.loads((tmp_path / "run" / "evals-cli.jsonl").read_text().splitlines()[-1])
    assert record["step"] == 1 and record["valid_phase"] == "short" and "valid_cross_entropy_ema" in record


def test_bench_in_process_records_a_failing_variant(trained_tokenizer, packed, tmp_path):
    from ncm_train.repo_benchmark import run_repo_benchmark

    config = OmegaConf.to_container(repo_config(trained_tokenizer, packed, tmp_path / "unused"), resolve=True)
    config["train"]["phases"], config["train"]["max_steps"] = config["train"]["phases"][:1], None
    config["bench"] = {"warmup_steps": 0, "steps": 1, "variants": [
        {"name": "bad", "overrides": ["train.phases.0.batch_size=3"]}, {"name": "ok", "overrides": []}]}
    path = tmp_path / "bench.yaml"
    path.write_text(OmegaConf.to_yaml(OmegaConf.create(config)))
    results = run_repo_benchmark(path, isolate=False)
    assert "error" in results[0] and results[1]["updates_timed"] == 1


# --- round 2: phases, data checks, disk ------------------------------------------------------------------------------


def test_checkpointing_off_in_yaml_is_off(trained_tokenizer, packed, tmp_path):
    config = OmegaConf.to_container(repo_config(trained_tokenizer, packed, tmp_path / "run"), resolve=True)
    path = tmp_path / "train.yaml"
    text = OmegaConf.to_yaml(OmegaConf.create(config)).replace("checkpointing: full", "checkpointing: off")
    path.write_text(text)
    assert load_config(path).train.phases[1].checkpointing == "off"


def test_data_splits_are_checked(trained_tokenizer, packed, tmp_path):
    with pytest.raises(ValueError, match="data.train must be packed passes of the train split"):
        RepoTrainer(repo_config(trained_tokenizer, packed, tmp_path / "a", [f"data.train=[{packed}/validation]"]))
    with pytest.raises(ValueError, match="data.valid must be a held-out split"):
        RepoTrainer(repo_config(trained_tokenizer, packed, tmp_path / "b", [f"data.valid=[{packed}/train]"]))


def test_phases_over_the_data_are_refused_or_warned(trained_tokenizer, packed, tmp_path, capsys):
    too_many = ["train.phases.1.steps=40"]
    with pytest.raises(ValueError, match="more than the packed training passes hold"):
        RepoTrainer(repo_config(trained_tokenizer, packed, tmp_path / "a", too_many))
    RepoTrainer(repo_config(trained_tokenizer, packed, tmp_path / "b", [*too_many, "data.allow_repeats=true"]))
    assert "WARNING" in capsys.readouterr().out


def test_auto_steps_take_what_the_data_hold(trained_tokenizer, packed, tmp_path):
    config = repo_config(trained_tokenizer, packed, tmp_path / "run", ["train.phases.1.steps=auto"])
    trainer = RepoTrainer(config)
    steps = int(config.train.phases[1].steps)
    assert config.train.max_steps == 3 + steps and steps >= 1
    from ncm_train.repo_data import phase_capacity

    assert steps == phase_capacity(trainer.train_data, config.train.phases) // 2
    with pytest.raises(ValueError, match="more than the packed training passes hold"):
        RepoTrainer(repo_config(trained_tokenizer, packed, tmp_path / "over", [f"train.phases.1.steps={steps + 1}"]))


def test_checkpoint_disk_estimate(trained_tokenizer, packed, tmp_path, capsys):
    trainer = RepoTrainer(repo_config(trained_tokenizer, packed, tmp_path / "run",
                                      ["checkpoint.keep=2", "checkpoint.every_steps=1"]))
    disk = trainer.checkpoint_disk()
    parameters = sum(p.numel() for p in trainer.model.parameters())
    assert disk["checkpoint_bytes"] >= 16 * parameters  # weights + two AdamW moments + EMA, FP32
    assert disk["checkpoints"] == 2 + 1 + 0 + 1  # keep, the one being written, no milestones, one phase-end copy
    milestones = RepoTrainer(repo_config(trained_tokenizer, packed, tmp_path / "m",
                                         ["checkpoint.keep=2", "checkpoint.every_steps=1",
                                          "checkpoint.keep_milestones=true"])).checkpoint_disk()
    assert milestones["checkpoints"] == 2 + 1 + 5 + 1
    trainer.fit()
    assert "checkpoints: ~" in capsys.readouterr().out


def test_eval_sequences_zero_skips_evaluation(trained_tokenizer, packed, tmp_path):
    config = repo_config(trained_tokenizer, packed, tmp_path / "run",
                         ["train.phases.0.eval_sequences=0", "train.phases.1.eval_sequences=0"])
    RepoTrainer(config).fit()
    evals = records(tmp_path / "run", "eval")
    assert evals and all(r["valid_windows"] == 0 and "valid_cross_entropy" not in r for r in evals)


def test_m3_configs_keep_no_milestones():
    for name in ("train_m3.yaml", "train_m3a.yaml"):
        config = load_config(REPO_ROOT / "configs" / "m3" / name)
        assert not config.checkpoint.keep_milestones and config.data.buffer_parts >= 16
