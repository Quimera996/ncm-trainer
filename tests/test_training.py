import json

import numpy as np
import pytest
import torch

from conftest import generator_config, tokenizer_config
from ncm_train.checkpoint import load_checkpoint
from ncm_train.evaluation import generator_metrics, tokenizer_metrics
from ncm_train.generator_trainer import GeneratorTrainer, level0_unigram
from ncm_train.tokenizer_trainer import TokenizerTrainer, kmeans_init_codebooks, micro_batch_ema_decay


def records(run_dir, event="train"):
    lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    return [r for r in map(json.loads, lines) if r["event"] == event]


def fix_batch(trainer, batch_size=8):
    """Make the trainer see one fixed batch on every update."""
    batch = trainer.train_windows.get(np.arange(batch_size))
    trainer.train_windows.sample = lambda *args, **kwargs: batch
    return batch


def test_tokenizer_updates_lower_the_loss_on_a_fixed_batch(dataset, tmp_path):
    config = tokenizer_config(dataset, tmp_path, max_steps=25, global_batch_size=8, batch_size=8)
    trainer = TokenizerTrainer(config)
    batch = fix_batch(trainer)
    before = tokenizer_metrics(trainer.model, [batch])["cross_entropy"]
    codebook_before = trainer.model.vq.embeddings[1].weight.clone()
    summary = trainer.fit()
    after = tokenizer_metrics(trainer.model, [batch])["cross_entropy"]
    assert summary["finished"] and summary["step"] == 25
    assert after < before - 0.1
    logged = records(tmp_path)
    assert logged[-1]["loss"] < logged[0]["loss"]
    assert logged[0]["loss"] == pytest.approx(logged[0]["cross_entropy"] + logged[0]["vq_loss"], rel=1e-4)
    for key in ("lr", "steps_per_s", "windows_per_s", "tokens_per_s", "grad_norm", "elapsed_s"):
        assert logged[-1][key] > 0
    assert logged[-1]["skipped_updates"] == 0
    # codebooks are moved by the EMA update only: no gradient, not in the optimizer
    codebooks = [e.weight for e in trainer.model.vq.embeddings]
    assert all(not w.requires_grad and w.grad is None for w in codebooks)
    optimized = {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
    assert all(id(w) not in optimized for w in codebooks)
    assert not torch.equal(trainer.model.vq.embeddings[1].weight, codebook_before)


def test_generator_updates_lower_the_loss_on_a_fixed_batch(dataset, trained_tokenizer, tmp_path):
    config = generator_config(dataset, tmp_path, trained_tokenizer["path"], max_steps=25,
                              global_batch_size=8, batch_size=8)
    trainer = GeneratorTrainer(config)
    batch = fix_batch(trainer)
    tokenizer_before = {k: v.clone() for k, v in trainer.vqvae.state_dict().items()}
    measure = lambda: generator_metrics(trainer.vqvae, trainer.model, [batch], 0, trainer.precision)  # noqa: E731
    before = measure()["cross_entropy"]
    trainer.fit()
    after = measure()["cross_entropy"]
    assert after < before - 0.05
    logged = records(tmp_path)
    assert len(logged[0]["cross_entropy_by_level"]) == 3 and logged[-1]["codes_per_s"] > 0
    # the tokenizer is frozen: same weights, same codebook statistics, not in the optimizer
    assert all(torch.equal(v, tokenizer_before[k]) for k, v in trainer.vqvae.state_dict().items())
    assert not trainer.vqvae.training and all(not p.requires_grad for p in trainer.vqvae.parameters())
    assert trainer.unigram.sum().item() == pytest.approx(1.0) and trainer.unigram.shape == (32,)


def test_accumulation_makes_one_update_out_of_several_micro_batches(dataset, tmp_path):
    config = tokenizer_config(dataset, tmp_path, max_steps=4, global_batch_size=32, batch_size=8)
    trainer = TokenizerTrainer(config)
    seen = []
    original = trainer.train_windows.sample
    trainer.train_windows.sample = lambda seed, step, micro, size, **kw: (
        seen.append((step, micro, size)) or original(seed, step, micro, size, **kw)
    )
    trainer.fit()
    assert seen == [(step, micro, 8) for step in range(4) for micro in range(4)]
    steps = {int(state["step"]) for state in trainer.optimizer.state_dict()["state"].values()}
    assert steps == {4}
    assert records(tmp_path)[-1]["windows_per_s"] == pytest.approx(records(tmp_path)[-1]["steps_per_s"] * 32)


def test_ema_decay_is_corrected_for_accumulation(dataset, tmp_path):
    assert micro_batch_ema_decay(0.95, 16, "power") ** 16 == pytest.approx(0.95)
    assert micro_batch_ema_decay(0.95, 16, "linear") == pytest.approx(1 - 0.05 / 16)
    assert micro_batch_ema_decay(0.95, 16, "none") == 0.95
    assert micro_batch_ema_decay(0.95, 1, "power") == pytest.approx(0.95)
    with pytest.raises(ValueError, match="ema_accumulation"):
        micro_batch_ema_decay(0.95, 16, "sqrt")
    accumulated = TokenizerTrainer(tokenizer_config(dataset, tmp_path / "a", global_batch_size=32, batch_size=8))
    assert accumulated.model.vq._get_ema_decay_level(0) == pytest.approx(0.95 ** 0.25)
    plain = TokenizerTrainer(tokenizer_config(dataset, tmp_path / "b", global_batch_size=8, batch_size=8))
    assert plain.model.vq._get_ema_decay_level(0) == pytest.approx(0.95)


def test_kmeans_init_puts_the_codebooks_on_the_data(dataset, tmp_path):
    def quantization_error(trainer, batch):
        tokens = torch.from_numpy(batch)
        z = trainer.model.encode_z(tokens)
        return float(((trainer.model.vq.idx_to_z_q(trainer.model.vq.z_to_idx(z)) - z) ** 2).mean())

    random_init = TokenizerTrainer(tokenizer_config(dataset, tmp_path / "random"))
    kmeans = TokenizerTrainer(tokenizer_config(
        dataset, tmp_path / "kmeans", kmeans_init={"enabled": True, "num_windows": 128, "iters": 5}))
    batch = kmeans.train_windows.get(np.arange(64))
    assert quantization_error(kmeans, batch) < 0.7 * quantization_error(random_init, batch)
    vq = kmeans.model.vq
    assert all(torch.isfinite(e.weight).all() for e in vq.embeddings)
    assert torch.equal(vq.ema_w_2, vq.embeddings[2].weight) and bool((vq.ema_cluster_size_2 == 1).all())
    kmeans.fit()  # training goes on from the initialised codebooks
    # the helper leaves the model in the mode it found it in
    kmeans.model.train()
    kmeans_init_codebooks(kmeans.model, torch.from_numpy(batch), iters=1)
    assert kmeans.model.training


def test_time_limit_stops_with_a_checkpoint_and_resume_finishes(dataset, tmp_path):
    config = tokenizer_config(dataset, tmp_path, time_limit_minutes=0)
    summary = TokenizerTrainer(config).fit()
    assert summary == {**summary, "step": 1, "finished": False, "stopped_by_time_limit": True}
    assert (tmp_path / "checkpoints" / "step_00000001.pt").is_file()
    with pytest.raises(FileExistsError, match="--resume"):
        TokenizerTrainer(config)
    config.train.time_limit_minutes = None
    summary = TokenizerTrainer(config, resume=True).fit()
    assert summary["finished"] and summary["step"] == 6
    assert [r["step"] for r in records(tmp_path, "resume")] == [1]


def test_a_deadline_stops_mid_run_with_a_checkpoint_and_the_due_evaluation_still_runs(dataset, tmp_path,
                                                                                       monkeypatch):
    import ncm_train.trainer as trainer_module

    config = tokenizer_config(dataset, tmp_path, deadline_unix=1000.0)
    config.eval.every_steps = 3
    config.checkpoint.every_steps = 0
    trainer = TokenizerTrainer(config)
    # the trainer's wall-clock hook passes the deadline once the third update is done
    monkeypatch.setattr(trainer_module, "wall_clock", lambda: 2000.0 if trainer.step >= 3 else 0.0)
    summary = trainer.fit()
    assert summary == {**summary, "step": 3, "finished": False, "stopped_by_time_limit": True}
    assert (tmp_path / "checkpoints" / "step_00000003.pt").is_file()
    evaluations = records(tmp_path, "eval")
    assert [r["step"] for r in evaluations] == [3] and evaluations[0]["seconds"] >= 0  # evaluations are not skipped

    monkeypatch.setattr(trainer_module, "wall_clock", lambda: 0.0)
    summary = TokenizerTrainer(config, resume=True).fit()
    assert summary["finished"] and summary["step"] == 6
    assert [r["step"] for r in records(tmp_path, "eval")] == [3, 6]


def test_evaluate_scores_a_saved_checkpoint_and_appends_one_record(dataset, tmp_path, capsys):
    from omegaconf import OmegaConf

    from ncm_train.cli import main

    config = tokenizer_config(dataset, tmp_path / "run")
    config.eval.every_steps = 0                     # as on Modal: no evaluation during training
    yaml = tmp_path / "tokenizer.yaml"
    OmegaConf.save(config, yaml)
    with pytest.raises(SystemExit, match="holds no checkpoint to evaluate"):
        main(["evaluate", "--config", str(yaml)])
    main(["tokenizer", "--config", str(yaml)])     # checkpoints at 3 and 6
    run = tmp_path / "run"
    before = (run / "metrics.jsonl").read_text()
    capsys.readouterr()

    main(["evaluate", "--config", str(yaml)])       # the newest checkpoint
    result = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert result["event"] == "evaluated" and result["step"] == 6 and 0.0 <= result["valid_accuracy"] <= 1.0
    main(["evaluate", "--config", str(yaml), "--step", "3"])
    text = (run / "metrics.jsonl").read_text()
    assert text.startswith(before)                  # appended; nothing else in the log changed
    added = [json.loads(line) for line in text[len(before):].splitlines()]
    assert [(r["event"], r["step"]) for r in added] == [("eval", 6), ("eval", 3)]
    assert added[0]["valid_windows"] == 32 and added[0]["seconds"] >= 0  # the config's eval.max_windows

    # the rule for a second evaluation of the same step: refused, nothing written
    with pytest.raises(SystemExit, match="already has an eval record for step 6; nothing was evaluated"):
        main(["evaluate", "--config", str(yaml), "--step", "6"])
    with pytest.raises(SystemExit, match="No checkpoint of step 4 .* there are: 3, 6"):
        main(["evaluate", "--config", str(yaml), "--step", "4"])
    assert (run / "metrics.jsonl").read_text() == text
    assert sorted(p.name for p in (run / "checkpoints").iterdir()) == ["step_00000003.pt", "step_00000006.pt"]

    # the weights evaluated are the checkpoint's: the same numbers as evaluating in the trainer
    trainer = TokenizerTrainer(config, evaluate_only=True)
    assert trainer.step == 0  # nothing restored by construction
    with pytest.raises(FileExistsError):
        trainer.evaluate_checkpoint(3)


def test_evaluation_runs_on_schedule_and_old_checkpoints_are_pruned(dataset, trained_tokenizer, tmp_path):
    config = generator_config(dataset, tmp_path, trained_tokenizer["path"])
    config.eval.every_steps = 3
    config.checkpoint.every_steps = 2
    config.checkpoint.keep = 2
    GeneratorTrainer(config).fit()
    evals = records(tmp_path, "eval")
    assert [r["step"] for r in evals] == [3, 6]
    assert evals[-1]["valid_cross_entropy"] > 0 and len(evals[-1]["valid_cross_entropy_by_level"]) == 3
    assert sorted(p.name for p in (tmp_path / "checkpoints").iterdir()) == ["step_00000004.pt", "step_00000006.pt"]


def poison(trainer, update, micro, change):
    """Apply `change` to the loss of one micro-batch of one update (updates count from 1)."""
    original = trainer.micro_batch_loss

    def micro_batch_loss(tokens, step, at_micro):
        loss, parts = original(tokens, step, at_micro)
        return (change(loss), parts) if (step + 1, at_micro) == (update, micro) else (loss, parts)

    trainer.micro_batch_loss = micro_batch_loss


def nan_gradient(trainer):
    """A loss term that is zero but whose gradient is NaN: sqrt(0) on something that depends on a weight."""
    weight = trainer.model.decoder.ln_f.weight
    return lambda loss: loss + torch.sqrt((weight * 0.0).sum())


def checkpoint_names(run_dir, flat=False):
    return sorted(p.name for p in (run_dir if flat else run_dir / "checkpoints").iterdir())


def assert_checkpoints_are_finite(run_dir):
    for path in (run_dir / "checkpoints").iterdir():
        state = load_checkpoint(path)["model"]
        assert all(torch.isfinite(t).all() for t in state.values() if t.is_floating_point()), path.name


def nan_run_config(dataset, run_dir):
    config = tokenizer_config(dataset, run_dir)  # 2 accumulated micro-batches per update
    config.log.every_steps = 4
    config.checkpoint.every_steps = 1
    config.checkpoint.keep = 2
    return config


def test_a_nan_loss_stops_the_run_before_the_optimizer_step(dataset, tmp_path):
    """NaN in the first micro-batch of update 3: the last micro-batch is fine, no log line is due,
    and a checkpoint is due right after the update."""
    trainer = TokenizerTrainer(nan_run_config(dataset, tmp_path))
    poison(trainer, update=3, micro=0, change=lambda loss: loss * float("nan"))
    expected = r"Update 3 of the tokenizer run .*loss of micro-batch 0 \(nan\)"
    with pytest.raises(FloatingPointError, match=expected) as error:
        trainer.fit()
    # an unchanged resume would replay update 3 and stop again: the message has to say so
    assert "replays the same updates" in str(error.value)
    assert "change a setting first (learning rate, precision or seed)" in str(error.value)
    assert trainer.step == 2, "the update must not be counted"
    assert checkpoint_names(tmp_path) == ["step_00000001.pt", "step_00000002.pt"]
    assert_checkpoints_are_finite(tmp_path)
    resumed = TokenizerTrainer(nan_run_config(dataset, tmp_path), resume=True)  # the newest one is good
    assert resumed.step == 2 and resumed.fit()["step"] == 6


def test_a_nan_gradient_stops_the_run_before_the_optimizer_step(dataset, tmp_path):
    trainer = TokenizerTrainer(nan_run_config(dataset, tmp_path))
    poison(trainer, update=3, micro=1, change=nan_gradient(trainer))
    with pytest.raises(FloatingPointError, match=r"Update 3 .*gradient norm \(nan\)") as error:
        trainer.fit()
    assert "micro-batch" not in str(error.value), "the losses were finite"
    assert checkpoint_names(tmp_path) == ["step_00000001.pt", "step_00000002.pt"]
    assert_checkpoints_are_finite(tmp_path)
    assert torch.isfinite(trainer.model.decoder.ln_f.weight).all(), "the optimizer step was not taken"


def test_non_finite_weights_are_never_written_and_never_push_a_good_checkpoint_out(dataset, tmp_path):
    trainer = TokenizerTrainer(nan_run_config(dataset, tmp_path))
    trainer.fit()
    assert checkpoint_names(tmp_path) == ["step_00000005.pt", "step_00000006.pt"]
    trainer.step = 7
    with torch.no_grad():
        trainer.model.decoder.ln_f.weight[0] = float("nan")
    with pytest.raises(FloatingPointError, match=r"update 7: non-finite values in decoder.ln_f.weight"):
        trainer.save_checkpoint()
    with torch.no_grad():
        trainer.model.decoder.ln_f.weight[0] = float("inf")
    with pytest.raises(FloatingPointError, match="decoder.ln_f.weight"):
        trainer.save_checkpoint()
    assert checkpoint_names(tmp_path) == ["step_00000005.pt", "step_00000006.pt"]
    assert_checkpoints_are_finite(tmp_path)


def test_the_fp16_gradient_scaler_keeps_its_own_way_of_handling_an_overflowing_gradient(dataset, tmp_path):
    """With the gradient scaler a non-finite gradient is skipped by the scaler, not fatal; a NaN loss still is."""
    trainer = TokenizerTrainer(nan_run_config(dataset, tmp_path))
    trainer.scaler = torch.amp.GradScaler("cpu", enabled=True)
    poison(trainer, update=3, micro=1, change=nan_gradient(trainer))
    weights = lambda: {k: v.detach().clone() for k, v in trainer.model.named_parameters() if v.requires_grad}  # noqa: E731
    seen = {}
    original = trainer._check_update_is_finite

    norms = {}

    def remember(step, losses, grad_norm):
        seen[step + 1] = weights()  # the weights each update starts from
        norms[step + 1] = float(grad_norm)
        return original(step, losses, grad_norm)

    trainer._check_update_is_finite = remember
    scale = trainer.scaler.get_scale()
    assert trainer.fit()["step"] == 6 and trainer.skipped_updates == 1
    logged = records(tmp_path)  # one record at update 1, one at 4, one at 6
    assert [r["skipped_updates"] for r in logged] == [0, 1, 1]
    # updates 2..4 are one log interval; update 3 has no gradient norm, so the mean is over 2 and 4
    assert logged[1]["step"] == 4 and logged[1]["grad_norm"] == pytest.approx((norms[2] + norms[4]) / 2, rel=1e-5)
    assert logged[2]["grad_norm"] == pytest.approx((norms[5] + norms[6]) / 2, rel=1e-5)
    assert trainer.scaler.get_scale() < scale, "the scaler backed off"
    assert all(torch.equal(seen[3][k], seen[4][k]) for k in seen[3]), "update 3 changed no weight"
    assert any(not torch.equal(seen[4][k], seen[5][k]) for k in seen[4]), "update 4 trained again"
    assert_checkpoints_are_finite(tmp_path)

    other = TokenizerTrainer(nan_run_config(dataset, tmp_path / "loss"))
    other.scaler = torch.amp.GradScaler("cpu", enabled=True)
    poison(other, update=2, micro=0, change=lambda loss: loss * float("nan"))
    with pytest.raises(FloatingPointError, match="Update 2 .*loss of micro-batch 0"):
        other.fit()


@pytest.mark.parametrize("option", ["contextual_prefix", "predict_level0"])
def test_model_options_we_do_not_train_are_refused(option, dataset, trained_tokenizer, tmp_path):
    config = generator_config(dataset, tmp_path, trained_tokenizer["path"])
    config.model[option] = True
    with pytest.raises(NotImplementedError, match=option):
        GeneratorTrainer(config)


def annealed_config(dataset, run_dir, **train):
    config = tokenizer_config(dataset, run_dir, max_steps=10, **train)
    config.vqvae.vector_quantizer_config.aux.fine_drop = {
        "prob": 0.5, "min_keep": 1, "prob_start": 0.0, "anneal_steps": 10}
    config.checkpoint.every_steps = 5
    return config


def test_nested_dropout_annealing_counts_updates_not_forward_passes(dataset, tmp_path):
    accumulated = TokenizerTrainer(annealed_config(dataset, tmp_path / "a", global_batch_size=32, batch_size=8))
    vq = accumulated.model.vq
    assert accumulated.accumulation == 4 and vq.fine_drop_anneal_steps == 40
    assert vq._current_fine_drop_prob() == 0.0
    accumulated.config.train.max_steps = 5
    accumulated.fit()
    assert int(vq._fd_step) == 20, "upstream counts forwards: 5 updates of 4 micro-batches"
    assert vq._current_fine_drop_prob() == pytest.approx(0.25), "halfway through 10 updates"

    resumed = TokenizerTrainer(annealed_config(dataset, tmp_path / "a", global_batch_size=32, batch_size=8),
                               resume=True)
    assert resumed.step == 5 and int(resumed.model.vq._fd_step) == 20
    assert resumed.model.vq._current_fine_drop_prob() == pytest.approx(0.25)
    resumed.fit()
    assert resumed.model.vq._current_fine_drop_prob() == pytest.approx(0.5), "fully annealed at update 10"

    plain = TokenizerTrainer(annealed_config(dataset, tmp_path / "b", global_batch_size=8, batch_size=8))
    assert plain.model.vq.fine_drop_anneal_steps == 10


def test_the_first_level_unigram_needs_at_least_one_window(dataset, trained_tokenizer, tmp_path):
    with pytest.raises(ValueError, match="level0_unigram_windows must be at least 1, got 0"):
        generator_config(dataset, tmp_path, trained_tokenizer["path"], level0_unigram_windows=0)
    trainer = GeneratorTrainer(generator_config(dataset, tmp_path, trained_tokenizer["path"]))
    with pytest.raises(ValueError, match="No window was counted"):
        level0_unigram(trainer.vqvae, trainer.train_windows, 0, seed=7)
    counted = level0_unigram(trainer.vqvae, trainer.train_windows, 1, seed=7)
    assert torch.isfinite(counted).all() and counted.sum().item() == pytest.approx(1.0)


def test_log_every_zero_turns_the_training_log_off(dataset, tmp_path):
    config = tokenizer_config(dataset, tmp_path)
    config.log.every_steps = 0
    summary = TokenizerTrainer(config).fit()
    assert summary["finished"] and summary["step"] == 6 and summary["last_logged_loss"] is None
    assert not (tmp_path / "metrics.jsonl").exists() or records(tmp_path) == []
    assert checkpoint_names(tmp_path) == ["step_00000003.pt", "step_00000006.pt"]


def test_the_checkpoint_is_saved_before_the_evaluation_that_is_due_on_the_same_update(dataset, tmp_path):
    config = tokenizer_config(dataset, tmp_path)
    config.eval.every_steps = 3
    trainer = TokenizerTrainer(config)

    def evaluate():
        raise MemoryError("out of memory in evaluation")

    trainer.evaluate = evaluate
    with pytest.raises(MemoryError):
        trainer.fit()
    assert trainer.step == 3 and checkpoint_names(tmp_path) == ["step_00000003.pt"]
    resumed = TokenizerTrainer(tokenizer_config(dataset, tmp_path), resume=True)  # evaluation off: finishes
    assert resumed.step == 3 and resumed.fit()["step"] == 6


def spread(tensor):
    return float(tensor.detach().float().std())


def test_tokenizer_initialisation_is_a_config_value(dataset, tmp_path):
    default = TokenizerTrainer(tokenizer_config(dataset, tmp_path / "default")).model
    assert spread(default.encoder.wte.weight) == pytest.approx(1.0, abs=0.1), "torch's embedding default"
    assert default.decoder.middle_block.mlp.c_fc.bias.abs().max() > 0, "torch's uniform bias default"
    normal = TokenizerTrainer(tokenizer_config(dataset, tmp_path / "normal", init="normal")).model
    assert spread(normal.encoder.wte.weight) == pytest.approx(0.02, abs=0.004)
    assert spread(normal.encoder.wpe.weight) == pytest.approx(0.02, abs=0.006)
    assert spread(normal.decoder.output_layer.weight) == pytest.approx(0.02, abs=0.004)
    assert normal.decoder.middle_block.mlp.c_fc.bias.abs().max() == 0
    # what belongs to the quantizer keeps upstream's own initialisation under either scheme
    for model in (default, normal):
        assert spread(model.vq.embeddings[1].weight) == pytest.approx(1.0, abs=0.15), "codebooks are N(0, 1)"
        down = model.vq.learned_down_l1[0].weight
        assert float(down.detach().sum()) == pytest.approx(down.shape[0]), "the sampler starts as an average pool"
    assert TokenizerTrainer(tokenizer_config(dataset, tmp_path / "trains", init="normal")).fit()["finished"]


def test_generator_initialisation_is_a_config_value(dataset, trained_tokenizer, tmp_path):
    def build(name, **train):
        return GeneratorTrainer(generator_config(dataset, tmp_path / name, trained_tokenizer["path"], **train))

    default = build("default").model
    assert spread(default.transformer.wle.weight) == pytest.approx(1.0, abs=0.2), "torch's embedding default"
    assert default.transformer.blocks[0].mlp.c_fc.bias.abs().max() > 0
    trainer = build("normal", init="normal")
    normal = trainer.model
    assert spread(normal.transformer.wle.weight) == pytest.approx(0.02, abs=0.006)
    assert spread(normal.transformer.wte.weight) == pytest.approx(0.02, abs=0.004)
    assert spread(normal.lm_heads[0].proj.weight) == pytest.approx(0.02, abs=0.004)
    biases = [p for name, p in normal.named_parameters() if name.endswith(".bias") and "ln_" not in name]
    assert biases and all(float(b.detach().abs().max()) == 0 for b in biases)
    # upstream's constructor scales the residual projections itself: both schemes keep that
    scaled = 0.02 / (2 * 2) ** 0.5
    for model in (default, normal):
        assert spread(model.transformer.blocks[0].mlp.c_proj.weight) == pytest.approx(scaled, rel=0.2)
        assert spread(model.transformer.blocks[1].attn.c_proj.weight) == pytest.approx(scaled, rel=0.2)
    # the codebook copies in the tied heads and the frozen tokenizer are not touched
    codebook = trainer.vqvae.vq.embeddings[1].weight
    assert torch.equal(normal.lm_heads[0].E, codebook)
    assert torch.equal(codebook, build("again", init="normal").vqvae.vq.embeddings[1].weight)
    assert trainer.fit()["finished"]


def padded_config(dataset, run_dir, **train):
    config = tokenizer_config(dataset, run_dir, **train)
    config.data.window.short_stories = "pad"
    return config


def test_the_tokenizer_trains_and_is_scored_on_text_positions_only(dataset, tmp_path):
    from conftest import PAD, WINDOW
    from ncm_train.losses import tokenizer_loss

    trainer = TokenizerTrainer(padded_config(dataset, tmp_path))
    assert trainer.ignore_token_id == PAD and trainer.config.train.ignore_pad_in_loss
    picks = np.arange(len(trainer.train_windows))[:48]
    batch = trainer.train_windows.get(picks)
    pads = int((batch == PAD).sum())
    assert 0 < pads < batch.size, "short stories are in the training windows, padded"

    # the loss: cross-entropy over the text positions, plus upstream's VQ loss
    tokens = torch.from_numpy(batch)
    seen = {}
    forward = trainer.forward_model

    def remember(x):
        seen["out"] = forward(x)
        return seen["out"]

    trainer.forward_model = remember
    loss, parts = trainer.micro_batch_loss(tokens, 0, 0)
    logits, vq_loss = seen["out"][0], seen["out"][1]
    text = tokens != PAD
    expected = torch.nn.functional.cross_entropy(logits[text], tokens[text]).detach()
    assert float(parts["cross_entropy"]) == pytest.approx(float(expected), rel=1e-5)
    assert float(loss.detach()) == pytest.approx(float(expected + vq_loss.detach()), rel=1e-5)
    everything, _ = tokenizer_loss(logits, tokens, vq_loss)
    assert float(everything.detach()) != pytest.approx(float(loss.detach()), rel=1e-4)

    # evaluation: accuracy and cross-entropy over the text positions, and it says how many
    scored = tokenizer_metrics(trainer.model, [batch], ignore_token_id=PAD)
    assert scored["positions"] == batch.size - pads and scored["ignored_positions"] == pads
    assert scored["windows"] == 48 and scored["positions"] < 48 * WINDOW
    trainer.model.eval()
    with torch.no_grad():
        prediction = trainer.model.decode(trainer.model.encode(tokens)).argmax(-1)
    trainer.model.train()
    assert scored["accuracy"] == pytest.approx(float((prediction == tokens)[text].float().mean()), abs=0.01)
    assert scored["accuracy"] * scored["positions"] == pytest.approx(round(scored["accuracy"] * scored["positions"]))
    unmasked = tokenizer_metrics(trainer.model, [batch])
    assert unmasked["positions"] == batch.size and unmasked["ignored_positions"] == 0
    trainer.forward_model = forward
    trainer.config.eval.every_steps = 3
    trainer.fit()
    evaluation = records(tmp_path, "eval")[-1]
    assert evaluation["valid_positions"] < evaluation["valid_windows"] * WINDOW

    counted = TokenizerTrainer(padded_config(dataset, tmp_path / "counted", ignore_pad_in_loss=False))
    assert counted.ignore_token_id is None, "switched off: pad positions are targets and are scored"


def test_the_generator_and_its_unigram_never_see_padded_windows_by_default(dataset, trained_tokenizer, tmp_path):
    from conftest import PAD

    config = generator_config(dataset, tmp_path, trained_tokenizer["path"])
    del config.data["window"]  # whatever the stage default is
    from ncm_train.config import finalize_config

    trainer = GeneratorTrainer(finalize_config(config))
    assert trainer.train_windows.spec.short_stories == "skip"
    everything = trainer.train_windows.get(np.arange(len(trainer.train_windows)))
    assert not (everything == PAD).any()
    seen = []
    sample = trainer.train_windows.sample
    trainer.train_windows.sample = lambda *a, **k: (seen.append(sample(*a, **k)) or seen[-1])
    trainer.on_fresh_start()  # counts the first-level unigram
    trainer.fit()
    assert seen and not any((batch == PAD).any() for batch in seen)


def strict_json(text):
    """Parse as strict JSON: the bare tokens NaN and Infinity are errors."""
    def refuse(token):
        raise ValueError(f"bare {token} in the metrics file")

    return json.loads(text, parse_constant=refuse)


def test_metrics_stay_strict_json_when_an_interval_has_no_gradient_norm(dataset, tmp_path, capsys):
    """Every update of a log interval skipped by the scaler: there is no gradient norm to average."""
    config = nan_run_config(dataset, tmp_path)
    config.log.every_steps = 1
    trainer = TokenizerTrainer(config)
    trainer.scaler = torch.amp.GradScaler("cpu", enabled=True)
    poison(trainer, update=3, micro=1, change=nan_gradient(trainer))
    capsys.readouterr()
    assert trainer.fit()["step"] == 6
    printed = capsys.readouterr().out
    line = next(text for text in printed.splitlines() if "step       3/6" in text)
    assert "grad n/a" in line, "the console line still prints, without a number"
    lines = (tmp_path / "metrics.jsonl").read_text().splitlines()
    logged = [strict_json(line) for line in lines]
    assert "NaN" not in "".join(lines) and "Infinity" not in "".join(lines)
    by_step = {r["step"]: r for r in logged if r["event"] == "train"}
    assert by_step[3]["grad_norm"] is None and by_step[3]["skipped_updates"] == 1
    assert isinstance(by_step[2]["grad_norm"], float) and isinstance(by_step[4]["grad_norm"], float)

    from ncm_train.trainer import MetricsLog

    log = MetricsLog(tmp_path / "other.jsonl")
    log.write({"event": "eval", "step": 1, "a": float("nan"), "b": [1.0, float("inf")], "c": {"d": float("-inf")}})
    assert strict_json((tmp_path / "other.jsonl").read_text()) == {
        "event": "eval", "step": 1, "a": None, "b": [1.0, None], "c": {"d": None}}


def test_resume_ignores_session_bounds_and_warns_when_the_physical_batch_changes(dataset, tmp_path, capsys):
    config = tokenizer_config(dataset, tmp_path, max_steps=2, time_limit_minutes=60, deadline_unix=4e9)
    TokenizerTrainer(config).fit()
    capsys.readouterr()
    config.train.max_steps = 4
    config.train.time_limit_minutes = 30
    config.train.deadline_unix = 5e9
    TokenizerTrainer(config, resume=True).fit()
    out = capsys.readouterr().out
    assert "train.max_steps: 2 -> 4" in out  # reported; the session bounds that changed are not
    assert "time_limit_minutes" not in out and "deadline_unix" not in out and "batch_size" not in out
    config.train.max_steps = 6
    config.train.batch_size = 4
    TokenizerTrainer(config, resume=True)
    out = capsys.readouterr().out
    assert "train.batch_size: 8 -> 4" not in out  # reported once, by its own warning
    assert out.count("train.batch_size") == 1
    assert "warning: train.batch_size 8 -> 4. The global batch and the schedule stay the same" in out
    assert "codebook EMA runs once per forward" in out and "will not be identical" in out


def test_evaluate_works_for_a_generator_run_too(dataset, trained_tokenizer, tmp_path):
    from ncm_train.generator_trainer import GeneratorTrainer

    config = generator_config(dataset, tmp_path, trained_tokenizer["path"])
    config.eval.every_steps = 0
    GeneratorTrainer(config).fit()
    result = GeneratorTrainer(config, evaluate_only=True).evaluate_checkpoint()
    assert result["step"] == 6 and result["valid_cross_entropy"] > 0
    assert [r["step"] for r in records(tmp_path, "eval")] == [6]


def test_milestone_checkpoints_survive_the_pruning_of_timed_saves(dataset, tmp_path):
    """Modal runs (checkpoint.keep_milestones): a save after every update by time, every_steps 2, keep 1."""
    def run(run_dir, milestones):
        config = tokenizer_config(dataset, run_dir, max_steps=7)
        config.checkpoint.every_steps = 2
        config.checkpoint.every_minutes = 1e-9  # a timed save after every update
        config.checkpoint.keep = 1
        config.checkpoint.keep_milestones = milestones
        TokenizerTrainer(config).fit()
        return checkpoint_names(run_dir)

    assert run(tmp_path / "modal", True) == ["step_00000002.pt", "step_00000004.pt", "step_00000006.pt",
                                             "step_00000007.pt"]
    assert run(tmp_path / "local", False) == ["step_00000007.pt"]  # the default: keep counts all of them


def test_prune_keeps_the_milestones_and_the_newest_others(tmp_path):
    from ncm_train.checkpoint import prune_checkpoints

    for step in (1000, 1500, 1800, 2000, 2100, 2200):
        (tmp_path / f"step_{step:08d}.pt").write_bytes(b"x")
    prune_checkpoints(tmp_path, keep=2, milestone_every=1000)
    assert checkpoint_names(tmp_path, flat=True) == [
        "step_00001000.pt", "step_00002000.pt", "step_00002100.pt", "step_00002200.pt"]
    prune_checkpoints(tmp_path, keep=1)
    assert checkpoint_names(tmp_path, flat=True) == ["step_00002200.pt"]


def test_an_evaluation_can_write_its_own_log_and_both_logs_are_checked(dataset, tmp_path):
    config = tokenizer_config(dataset, tmp_path, max_steps=6)  # checkpoints at 3 and 6
    TokenizerTrainer(config).fit()
    metrics = (tmp_path / "metrics.jsonl").read_text()
    TokenizerTrainer(config, evaluate_only=True).evaluate_checkpoint(6, "evals.jsonl")
    assert (tmp_path / "metrics.jsonl").read_text() == metrics  # a training session may be writing it
    evals = [json.loads(line) for line in (tmp_path / "evals.jsonl").read_text().splitlines()]
    assert [(r["event"], r["step"]) for r in evals] == [("eval", 6)]
    with pytest.raises(FileExistsError, match="evals.jsonl already has an eval record for step 6"):
        TokenizerTrainer(config, evaluate_only=True).evaluate_checkpoint(6)  # metrics.jsonl's turn: checks both
    TokenizerTrainer(config, evaluate_only=True).evaluate_checkpoint(3)  # into metrics.jsonl
    with pytest.raises(FileExistsError, match="metrics.jsonl already has an eval record for step 3"):
        TokenizerTrainer(config, evaluate_only=True).evaluate_checkpoint(3, "evals.jsonl")
    for bad in ("../evals.jsonl", "metrics.jsonl", "evals.txt"):
        with pytest.raises(ValueError, match="the eval log must be a .jsonl file name"):
            TokenizerTrainer(config, evaluate_only=True).evaluate_checkpoint(6, bad)


def test_evals_jsonl_is_moved_aside_on_a_fresh_start_and_trimmed_on_resume(dataset, tmp_path):
    config = tokenizer_config(dataset, tmp_path, max_steps=6)  # checkpoints at 3 and 6
    TokenizerTrainer(config).fit()
    (tmp_path / "evals.jsonl").write_text('{"event": "eval", "step": 3}\n{"event": "eval", "step": 6}\n')
    (tmp_path / "checkpoints" / "step_00000006.pt").unlink()   # resume from update 3
    TokenizerTrainer(config, resume=True)
    assert [json.loads(line)["step"] for line in (tmp_path / "evals.jsonl").read_text().splitlines()] == [3]
    for path in (tmp_path / "checkpoints").iterdir():
        path.unlink()
    TokenizerTrainer(config)                                     # a fresh start in the same run directory
    assert not (tmp_path / "evals.jsonl").exists()
    assert (tmp_path / "evals.jsonl.1").read_text() == '{"event": "eval", "step": 3}\n'
