import json

import pytest
import torch

from conftest import generator_config, tokenizer_config
from ncm_train.checkpoint import atomic_save, latest_checkpoint, load_checkpoint
from ncm_train.generator_trainer import GeneratorTrainer
from ncm_train.tokenizer_trainer import TokenizerTrainer
from ncm_train.upstream import commit_of, use_upstream


class Interrupted(Exception):
    pass


def train_records(run_dir):
    lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    return {r["step"]: r for r in map(json.loads, lines) if r["event"] == "train"}


def interrupt_after(trainer, step):
    """Kill the run in the middle of update `step` + 1, after the checkpoint at `step` was written."""
    original = trainer.micro_batch_loss

    def micro_batch_loss(tokens, at_step, micro):
        if at_step == step:
            raise Interrupted
        return original(tokens, at_step, micro)

    trainer.micro_batch_loss = micro_batch_loss


def assert_same_run(resumed, straight, resumed_dir, straight_dir):
    for name, tensor in straight.model.state_dict().items():
        assert torch.equal(tensor, resumed.model.state_dict()[name]), name
    theirs, ours = straight.optimizer.state_dict(), resumed.optimizer.state_dict()
    assert theirs["param_groups"] == ours["param_groups"]
    for index, state in theirs["state"].items():
        for key, value in state.items():
            assert torch.equal(value, ours["state"][index][key]), (index, key)
    a, b = train_records(straight_dir), train_records(resumed_dir)
    for step in (4, 5, 6):
        assert a[step]["loss"] == b[step]["loss"] and a[step]["lr"] == b[step]["lr"]


@pytest.mark.parametrize("stage", ["tokenizer", "generator"])
def test_a_resumed_run_reproduces_the_uninterrupted_run(stage, dataset, trained_tokenizer, tmp_path):
    def make(run_dir, resume=False):
        if stage == "tokenizer":
            return TokenizerTrainer(tokenizer_config(dataset, run_dir), resume=resume)
        return GeneratorTrainer(generator_config(dataset, run_dir, trained_tokenizer["path"]), resume=resume)

    straight = make(tmp_path / "straight")
    assert straight.fit()["step"] == 6

    first_half = make(tmp_path / "resumed")
    interrupt_after(first_half, 3)
    with pytest.raises(Interrupted):
        first_half.fit()
    assert latest_checkpoint(tmp_path / "resumed" / "checkpoints").name == "step_00000003.pt"

    resumed = make(tmp_path / "resumed", resume=True)
    assert resumed.step == 3
    assert resumed.fit()["step"] == 6
    assert_same_run(resumed, straight, tmp_path / "resumed", tmp_path / "straight")


def test_checkpoints_are_complete_and_written_atomically(dataset, tmp_path):
    trainer = TokenizerTrainer(tokenizer_config(dataset, tmp_path))
    trainer.fit()
    directory = tmp_path / "checkpoints"
    assert sorted(p.name for p in directory.iterdir()) == ["step_00000003.pt", "step_00000006.pt"]
    checkpoint = load_checkpoint(directory / "step_00000006.pt")  # weights_only=True
    assert set(checkpoint) == {"format", "stage", "step", "world_size", "model", "optimizer", "scaler", "config",
                               "elapsed_seconds", "upstream", "extra"}
    assert checkpoint["world_size"] == 1
    assert checkpoint["upstream"] == {"root": str(use_upstream()), "commit": commit_of(use_upstream())}
    assert checkpoint["step"] == 6 and checkpoint["stage"] == "tokenizer"
    assert checkpoint["config"]["train"]["max_steps"] == 6 and checkpoint["elapsed_seconds"] > 0

    class Unwritable:
        def __reduce__(self):
            raise RuntimeError("disk full")

    target = directory / "step_00000006.pt"
    size = target.stat().st_size
    with pytest.raises(RuntimeError, match="disk full"):
        atomic_save({"broken": Unwritable()}, target)
    assert target.stat().st_size == size, "a failed save must leave the previous file intact"
    assert load_checkpoint(target)["step"] == 6
    assert sorted(p.name for p in directory.iterdir()) == ["step_00000003.pt", "step_00000006.pt"], \
        "and no temporary file behind"

    stale = directory / "step_00000009.pt.tmp"  # what a killed process leaves
    stale.write_bytes(b"half a checkpoint")
    TokenizerTrainer(tokenizer_config(dataset, tmp_path), resume=True)
    assert not stale.exists(), "a starting run clears stale temporary files"


def test_resume_refuses_another_stage_or_another_tokenizer(dataset, trained_tokenizer, tmp_path):
    GeneratorTrainer(generator_config(dataset, tmp_path / "gen", trained_tokenizer["path"])).fit()
    with pytest.raises(ValueError, match="not a tokenizer checkpoint"):
        TokenizerTrainer(tokenizer_config(dataset, tmp_path / "gen"), resume=True)

    other = load_checkpoint(trained_tokenizer["path"])
    other["model"]["encoder.wte.weight"] = other["model"]["encoder.wte.weight"] + 1.0
    atomic_save(other, tmp_path / "other_tokenizer.pt")
    with pytest.raises(ValueError, match="not the tokenizer this run was trained on"):
        GeneratorTrainer(generator_config(dataset, tmp_path / "gen", tmp_path / "other_tokenizer.pt"), resume=True)


def test_on_resume_the_config_decides_weight_decay_betas_and_eps(dataset, tmp_path, capsys):
    first = TokenizerTrainer(tokenizer_config(dataset, tmp_path))
    interrupt_after(first, 3)
    with pytest.raises(Interrupted):
        first.fit()
    assert [g["weight_decay"] for g in first.optimizer.param_groups] == [0.01, 0.0]

    changed = tokenizer_config(dataset, tmp_path, optimizer={"betas": [0.8, 0.9], "weight_decay": 0.05, "eps": 1e-6})
    capsys.readouterr()
    resumed = TokenizerTrainer(changed, resume=True)
    warning = capsys.readouterr().out
    assert "train.optimizer.weight_decay: 0.01 -> 0.05" in warning
    assert "train.optimizer.betas: [0.9, 0.95] -> [0.8, 0.9]" in warning
    assert "train.optimizer.eps: 1e-08 -> 1e-06" in warning
    groups = resumed.optimizer.param_groups
    assert [g["weight_decay"] for g in groups] == [0.05, 0.0], "1-D parameters stay without decay"
    assert all(g["betas"] == (0.8, 0.9) and g["eps"] == 1e-6 for g in groups)
    assert all(int(state["step"]) == 3 for state in resumed.optimizer.state_dict()["state"].values())

    resumed.fit()
    saved = load_checkpoint(latest_checkpoint(tmp_path / "checkpoints"))
    assert saved["config"]["train"]["optimizer"]["weight_decay"] == 0.05
    assert [g["weight_decay"] for g in saved["optimizer"]["param_groups"]] == [0.05, 0.0]
    assert all(tuple(g["betas"]) == (0.8, 0.9) for g in saved["optimizer"]["param_groups"])

    capsys.readouterr()
    TokenizerTrainer(changed, resume=True)  # same config as the checkpoint now: nothing to warn about
    assert "differs" not in capsys.readouterr().out
    with pytest.raises(ValueError, match="decay_1d cannot change on resume"):
        TokenizerTrainer(tokenizer_config(dataset, tmp_path, optimizer={"weight_decay": 0.05, "decay_1d": True}),
                         resume=True)


def test_resume_takes_the_fused_setting_from_the_device_in_use(dataset, tmp_path):
    """A checkpoint from another device carries that device's choice in its optimizer state."""
    first = TokenizerTrainer(tokenizer_config(dataset, tmp_path))
    interrupt_after(first, 3)
    with pytest.raises(Interrupted):
        first.fit()
    path = latest_checkpoint(tmp_path / "checkpoints")
    checkpoint = load_checkpoint(path)
    for group in checkpoint["optimizer"]["param_groups"]:
        group["fused"] = True  # as written on CUDA
    atomic_save(checkpoint, path)
    resumed = TokenizerTrainer(tokenizer_config(dataset, tmp_path), resume=True)
    expected = resumed.device.type == "cuda"
    assert [group["fused"] for group in resumed.optimizer.param_groups] == [expected, expected]
    assert resumed.fit()["step"] == 6


def test_a_resumed_run_warns_when_upstream_is_at_another_commit(dataset, tmp_path, capsys):
    if commit_of(use_upstream()) is None:
        pytest.skip("the upstream checkout in use is not a git checkout")
    first = TokenizerTrainer(tokenizer_config(dataset, tmp_path))
    interrupt_after(first, 3)
    with pytest.raises(Interrupted):
        first.fit()
    capsys.readouterr()
    TokenizerTrainer(tokenizer_config(dataset, tmp_path), resume=True)
    assert "[upstream] warning" not in capsys.readouterr().out
    path = latest_checkpoint(tmp_path / "checkpoints")
    checkpoint = load_checkpoint(path)
    checkpoint["upstream"] = {"root": "/somewhere/else/ncm", "commit": "0" * 40}  # another machine, another commit
    atomic_save(checkpoint, path)
    TokenizerTrainer(tokenizer_config(dataset, tmp_path), resume=True)
    printed = capsys.readouterr().out
    assert "[upstream] warning: the checkpoint step_00000003.pt was trained with upstream at " + "0" * 40 in printed
    checkpoint["upstream"] = {"root": "/somewhere/else/ncm", "commit": commit_of(use_upstream())}
    atomic_save(checkpoint, path)
    TokenizerTrainer(tokenizer_config(dataset, tmp_path), resume=True)
    assert "[upstream] warning" not in capsys.readouterr().out, "another path alone is fine"


def test_the_metrics_file_holds_one_attempt_per_update(dataset, tmp_path):
    # an earlier attempt that never reached a checkpoint left a log behind
    (tmp_path / "metrics.jsonl").write_text(json.dumps({"event": "train", "step": 1, "loss": 99.0}) + "\n")
    first = TokenizerTrainer(tokenizer_config(dataset, tmp_path))
    assert json.loads((tmp_path / "metrics.jsonl.1").read_text())["loss"] == 99.0, "moved aside, not deleted"
    interrupt_after(first, 5)  # checkpoint at update 3, log records up to update 5
    with pytest.raises(Interrupted):
        first.fit()
    assert sorted(train_records(tmp_path)) == [1, 2, 3, 4, 5]

    resumed = TokenizerTrainer(tokenizer_config(dataset, tmp_path), resume=True)
    assert sorted(train_records(tmp_path)) == [1, 2, 3], "records after the checkpoint are dropped"
    resumed.fit()
    lines = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in lines if r["event"] == "train"] == [1, 2, 3, 4, 5, 6]
    assert [r["step"] for r in lines if r["event"] == "resume"] == [3]

    (tmp_path / "second").mkdir()
    (tmp_path / "second" / "metrics.jsonl").write_text("{}\n")
    (tmp_path / "second" / "metrics.jsonl.1").write_text("{}\n")
    TokenizerTrainer(tokenizer_config(dataset, tmp_path / "second"))
    assert (tmp_path / "second" / "metrics.jsonl.2").is_file(), "the first free number is used"


def step_counters(trainer):
    return [state["step"] for state in trainer.optimizer.state.values()]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a GPU device; MPS stands in for CUDA")
def test_resume_with_fused_adamw_from_a_checkpoint_written_without_it_and_back(dataset, tmp_path, monkeypatch):
    """A checkpoint written by the plain implementation keeps its step counters on the CPU; fused AdamW
    needs them on the parameters' device. Fused is used on CUDA; here it is switched on for MPS."""
    from ncm_train.trainer import Trainer

    def config(device):
        made = tokenizer_config(dataset, tmp_path)
        made.device = device
        return made

    plain = TokenizerTrainer(config("cpu"))  # written without fused, counters on the CPU
    interrupt_after(plain, 2)
    with pytest.raises(Interrupted):
        plain.fit()
    assert plain.step == 2 and not any(g["fused"] for g in plain.optimizer.param_groups)
    assert all(counter.device.type == "cpu" for counter in step_counters(plain))

    monkeypatch.setattr(Trainer, "_use_fused", lambda self: True)
    fused = TokenizerTrainer(config("mps"), resume=True)
    assert all(g["fused"] for g in fused.optimizer.param_groups)
    assert all(counter.device.type == "mps" and counter.dtype == torch.float32 for counter in step_counters(fused))
    interrupt_after(fused, 4)
    with pytest.raises(Interrupted):
        fused.fit()  # the first optimizer step is where the mismatch used to raise
    assert fused.step == 4 and all(float(counter) == 4 for counter in step_counters(fused))

    monkeypatch.undo()  # and back: a checkpoint written with fused, resumed without it
    back = TokenizerTrainer(config("cpu"), resume=True)
    assert back.step == 3 and not any(g["fused"] for g in back.optimizer.param_groups)
    assert all(counter.device.type == "cpu" and float(counter) == 3 for counter in step_counters(back))
    assert back.fit()["step"] == 6
    assert all(torch.isfinite(p).all() for p in back.model.parameters())


def test_fused_adamw_resumes_from_a_plain_checkpoint_on_any_device(dataset, tmp_path, monkeypatch):
    """The same on the CPU alone, where the fused implementation also exists: the saved groups say
    `fused: False`, the resumed optimizer is fused, and the state is consistent with that."""
    from ncm_train.trainer import Trainer

    plain = TokenizerTrainer(tokenizer_config(dataset, tmp_path))
    interrupt_after(plain, 3)
    with pytest.raises(Interrupted):
        plain.fit()
    saved = load_checkpoint(latest_checkpoint(tmp_path / "checkpoints"))["optimizer"]["param_groups"]
    assert [group["fused"] for group in saved] == [False, False]
    monkeypatch.setattr(Trainer, "_use_fused", lambda self: True)
    fused = TokenizerTrainer(tokenizer_config(dataset, tmp_path), resume=True)
    parameters = [p for group in fused.optimizer.param_groups for p in group["params"]]
    assert all(group["fused"] for group in fused.optimizer.param_groups)
    assert all(fused.optimizer.state[p]["step"].device == p.device for p in parameters)
    assert fused.fit()["step"] == 6


def test_a_torn_line_in_the_metrics_file_does_not_stop_a_resume(dataset, tmp_path, capsys):
    first = TokenizerTrainer(tokenizer_config(dataset, tmp_path))
    interrupt_after(first, 5)
    with pytest.raises(Interrupted):
        first.fit()
    with open(tmp_path / "metrics.jsonl", "a", encoding="utf-8") as stream:
        stream.write('{"event": "train", "step": 6, "loss": 4.1')  # the disk filled up mid-line
        stream.write("\nnot json at all\n[1, 2]\n")
    capsys.readouterr()
    resumed = TokenizerTrainer(tokenizer_config(dataset, tmp_path), resume=True)
    printed = capsys.readouterr().out
    assert "dropped 3 line(s) of metrics.jsonl that are not valid JSON" in printed
    assert "dropped 2 record(s) of metrics.jsonl written after update 3" in printed
    assert sorted(train_records(tmp_path)) == [1, 2, 3]
    assert resumed.fit()["step"] == 6
    lines = (tmp_path / "metrics.jsonl").read_text().splitlines()
    assert all(isinstance(json.loads(line), dict) for line in lines), "every line is a JSON object again"
