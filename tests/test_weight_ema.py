"""The generator's weight EMA (`train.ema`, ncm_train/weight_ema.py): off, nothing changes; on, training is
the same bit for bit, the average follows its formula once per update, survives a resume exactly, is
evaluated without touching the training state and can be exported in place of the raw weights."""

import json
import math

import pytest
import torch
from omegaconf import OmegaConf

from conftest import generator_config, tokenizer_config
from ncm_train.check import format_report, run_check
from ncm_train.checkpoint import latest_checkpoint, load_checkpoint
from ncm_train.cli import main
from ncm_train.export import export, export_generator
from ncm_train.generator_trainer import GeneratorTrainer
from ncm_train.weight_ema import WeightEma, averaged_parameters, averaged_state, decay_at

OLD_EVAL_KEYS = {"event", "step", "valid_cross_entropy", "valid_cross_entropy_by_level", "valid_windows", "seconds"}
EMA_EVAL_KEYS = {"valid_cross_entropy_ema", "valid_cross_entropy_ema_by_level"}


def ema_config(dataset, run_dir, tokenizer_path, enabled=True, eval_every=0, **ema):
    """The tiny generator: 6 updates of 2 micro-batches, dropout and corruption on, a checkpoint every 3."""
    config = generator_config(dataset, run_dir, tokenizer_path)
    config.train.ema.enabled = enabled
    for key, value in ema.items():
        config.train.ema[key] = value
    config.eval.every_steps = eval_every
    return config


def records(run_dir, event="train"):
    lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    return [r for r in map(json.loads, lines) if r["event"] == event]


def same_numbers(one: list[dict], two: list[dict], skip=("seconds", "steps_per_s", "windows_per_s", "codes_per_s",
                                                         "elapsed_s")) -> bool:
    """Whether two lists of log records hold the same numbers (timings aside)."""
    def strip(record):
        return {key: value for key, value in record.items() if key not in skip}

    return [strip(r) for r in one] == [strip(r) for r in two]


def assert_same_weights_and_optimizer(one, two):
    for name, tensor in one.model.state_dict().items():
        assert torch.equal(tensor, two.model.state_dict()[name]), name
    theirs, ours = one.optimizer.state_dict(), two.optimizer.state_dict()
    assert theirs["param_groups"] == ours["param_groups"]
    for index, state in theirs["state"].items():
        for key, value in state.items():
            assert torch.equal(value, ours["state"][index][key]), (index, key)


def assert_same_average(one: WeightEma, two: WeightEma):
    assert one.updates == two.updates and one.average.keys() == two.average.keys()
    for name, tensor in one.average.items():
        assert torch.equal(tensor, two.average[name]), name


# --- the average itself ----------------------------------------------------------------------------------


def test_the_decay_is_constant_or_warms_up_to_its_value():
    assert decay_at(1, 0.999, warmup=False) == 0.999 and decay_at(10_000, 0.999, warmup=False) == 0.999
    assert decay_at(1, 0.999, warmup=True) == pytest.approx(2 / 11)
    assert decay_at(90, 0.999, warmup=True) == pytest.approx(91 / 100)
    assert decay_at(8_989, 0.999, warmup=True) < 0.999  # the last warm-up update at 0.999
    assert decay_at(8_990, 0.999, warmup=True) == 0.999 and decay_at(50_000, 0.999, warmup=True) == 0.999
    assert decay_at(1, 0.0, warmup=True) == 0.0  # never above the configured decay


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 2)
        self.frozen = torch.nn.Parameter(torch.ones(2), requires_grad=False)
        self.count = torch.nn.Parameter(torch.tensor([3]), requires_grad=False)  # not floating point
        self.register_buffer("mask", torch.tensor([0.0, -torch.inf]))


def test_trainable_float_parameters_are_averaged_and_nothing_else():
    torch.manual_seed(0)
    model = Tiny()
    assert [name for name, _ in averaged_parameters(model)] == ["linear.weight", "linear.bias"]
    ema = WeightEma(model, decay=0.9, warmup=False)
    start = {name: tensor.clone() for name, tensor in ema.average.items()}
    assert set(ema.average) == {"linear.weight", "linear.bias"} and ema.updates == 0
    assert ema.average["linear.weight"] is not model.linear.weight
    with torch.no_grad():
        model.linear.weight.add_(1.0)
        model.linear.bias.mul_(3.0)
    ema.update(model)
    for name, parameter in averaged_parameters(model):
        expected = 0.9 * start[name].double() + 0.1 * parameter.detach().double()
        torch.testing.assert_close(ema.average[name].double(), expected, rtol=1e-6, atol=1e-7)
    ema.update(model)
    assert ema.updates == 2
    for name, parameter in averaged_parameters(model):
        expected = 0.81 * start[name].double() + 0.19 * parameter.detach().double()
        torch.testing.assert_close(ema.average[name].double(), expected, rtol=1e-6, atol=1e-7)


def test_with_the_warm_up_the_first_updates_follow_the_weights_closely():
    torch.manual_seed(0)
    model = Tiny()
    ema = WeightEma(model, decay=0.999, warmup=True)
    start = ema.average["linear.weight"].clone()
    with torch.no_grad():
        model.linear.weight.add_(1.0)
    for _ in range(30):
        ema.update(model)
    share = math.prod((1 + n) / (10 + n) for n in range(1, 31))  # what is left of the initial weights
    assert share < 1e-6
    torch.testing.assert_close(ema.average["linear.weight"], model.linear.weight.detach(), rtol=1e-5, atol=1e-5)
    plain = WeightEma(model, decay=0.999, warmup=False)
    plain.average["linear.weight"].copy_(start)
    for _ in range(30):
        plain.update(model)
    left = (plain.average["linear.weight"] - model.linear.weight.detach()).abs().mean()
    assert float(left) == pytest.approx(0.999 ** 30, rel=1e-3)  # a constant 0.999 keeps 97 % of the start


def test_swapping_the_average_in_puts_the_models_own_weights_back_bit_for_bit():
    torch.manual_seed(0)
    model = Tiny()
    ema = WeightEma(model, decay=0.5, warmup=False)
    with torch.no_grad():
        model.linear.weight.mul_(1.7)
        model.linear.bias.sub_(0.3)
    ema.update(model)
    own = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    parameters = dict(model.named_parameters())
    average = {name: tensor.clone() for name, tensor in ema.average.items()}
    with ema.swapped_into(model):
        assert torch.equal(model.linear.weight, ema.average["linear.weight"])
        assert torch.equal(model.linear.bias, ema.average["linear.bias"])
        assert not torch.equal(model.linear.weight, own["linear.weight"])
        assert torch.equal(model.mask, own["mask"]) and torch.equal(model.frozen, own["frozen"])
    with pytest.raises(RuntimeError, match="evaluation failed"), ema.swapped_into(model):
        raise RuntimeError("evaluation failed")
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, own[name]), name
    assert all(parameter is parameters[name] for name, parameter in model.named_parameters())  # the same objects
    assert all(parameter.requires_grad == parameters[name].requires_grad for name, parameter in
               model.named_parameters())
    assert all(torch.equal(tensor, average[name]) for name, tensor in ema.average.items()) and ema.updates == 1


def test_a_checkpoints_average_must_fit_the_model():
    torch.manual_seed(0)
    model = Tiny()
    ema = WeightEma(model, decay=0.9)
    state = ema.state_dict()
    assert set(state) == {"updates", "parameters"} and all(t.device.type == "cpu" for t in
                                                           state["parameters"].values())
    other = WeightEma(model, decay=0.9)
    other.load_state_dict({"updates": 4, "parameters": {k: v + 1 for k, v in state["parameters"].items()}}, model)
    assert other.updates == 4 and torch.equal(other.average["linear.bias"], state["parameters"]["linear.bias"] + 1)
    with pytest.raises(ValueError, match="missing linear.bias"):
        other.load_state_dict({"updates": 1, "parameters": {"linear.weight": state["parameters"]["linear.weight"]}},
                              model)
    with pytest.raises(ValueError, match="unexpected mask"):
        other.load_state_dict({"updates": 1, "parameters": {**state["parameters"], "mask": model.mask}}, model)
    with pytest.raises(ValueError, match=r"linear.bias is \(3,\)"):
        averaged_state(model, {"updates": 1, "parameters": {**state["parameters"], "linear.bias": torch.zeros(3)}})


# --- in training -----------------------------------------------------------------------------------------


def test_with_the_ema_off_nothing_is_added_and_with_it_on_training_is_bit_for_bit_the_same(
        dataset, trained_tokenizer, tmp_path):
    """6 updates of 2 micro-batches with dropout, corruption and an evaluation every 2 updates: the same
    losses, raw-weight evaluations, weights and optimizer state with and without the EMA."""
    runs = {}
    for enabled in (False, True):
        trainer = GeneratorTrainer(ema_config(dataset, tmp_path / str(enabled), trained_tokenizer["path"],
                                              enabled=enabled, eval_every=2))
        trainer.fit()
        runs[enabled] = trainer
    off, on = runs[False], runs[True]
    assert off.weight_ema is None and on.weight_ema is not None and on.weight_ema.updates == 6
    assert_same_weights_and_optimizer(off, on)
    assert same_numbers(records(tmp_path / "False"), records(tmp_path / "True"))
    off_evals, on_evals = records(tmp_path / "False", "eval"), records(tmp_path / "True", "eval")
    assert [r["step"] for r in off_evals] == [2, 4, 6]
    assert all(set(r) == OLD_EVAL_KEYS for r in off_evals), "no new key without the EMA"
    assert all(set(r) == OLD_EVAL_KEYS | EMA_EVAL_KEYS for r in on_evals)
    assert same_numbers(off_evals, [{k: v for k, v in r.items() if k not in EMA_EVAL_KEYS} for r in on_evals])
    for record in on_evals:
        assert record["valid_cross_entropy_ema"] != record["valid_cross_entropy"]
        assert len(record["valid_cross_entropy_ema_by_level"]) == len(record["valid_cross_entropy_by_level"])
    # the checkpoints: the same weights; the EMA is one more entry of `extra`, there only when it is on
    saved = {enabled: load_checkpoint(latest_checkpoint(tmp_path / str(enabled) / "checkpoints"))
             for enabled in (False, True)}
    assert saved[False].keys() == saved[True].keys()
    assert set(saved[True]["extra"]) - set(saved[False]["extra"]) == {"weight_ema"}
    assert "weight_ema" not in saved[False]["extra"]
    assert all(torch.equal(tensor, saved[True]["model"][name]) for name, tensor in saved[False]["model"].items())
    stored = saved[True]["extra"]["weight_ema"]
    assert stored["updates"] == 6 and set(stored["parameters"]) == {n for n, _ in averaged_parameters(on.model)}
    assert all(torch.equal(tensor, on.weight_ema.average[name]) for name, tensor in stored["parameters"].items())


def test_the_average_is_updated_once_per_update_after_the_optimizer_step(dataset, trained_tokenizer, tmp_path):
    """Two micro-batches per update: the average moves once per update, towards the weights after the step."""
    trainer = GeneratorTrainer(ema_config(dataset, tmp_path, trained_tokenizer["path"], decay=0.9, warmup=False))
    assert trainer.accumulation == 2
    expected = {name: tensor.double().clone() for name, tensor in trainer.weight_ema.average.items()}
    assert all(torch.equal(tensor, dict(trainer.model.named_parameters())[name])
               for name, tensor in trainer.weight_ema.average.items()), "it starts as the initial weights"
    steps, after_update, optimizer_step = [], trainer.after_update, trainer.optimizer.step

    def counted_step(*args, **kwargs):
        steps.append("optimizer")
        return optimizer_step(*args, **kwargs)

    def checked():
        steps.append("ema")
        after_update()
        for name, parameter in averaged_parameters(trainer.model):
            expected[name] = 0.9 * expected[name] + 0.1 * parameter.detach().double()
            torch.testing.assert_close(trainer.weight_ema.average[name].double(), expected[name], rtol=1e-5,
                                       atol=1e-6)

    trainer.optimizer.step = counted_step
    trainer.after_update = checked
    trainer.fit()
    assert steps == ["optimizer", "ema"] * 6 and trainer.weight_ema.updates == 6


def test_evaluating_the_average_leaves_training_untouched(dataset, trained_tokenizer, tmp_path):
    """With the EMA on, a run that evaluates (raw and averaged weights) every update and one that never
    evaluates train the same weights, optimizer state and average, bit for bit."""
    runs = {}
    for every in (0, 1):
        trainer = GeneratorTrainer(ema_config(dataset, tmp_path / str(every), trained_tokenizer["path"],
                                              eval_every=every))
        trainer.fit()
        runs[every] = trainer
        assert trainer.model.training
    assert len(records(tmp_path / "1", "eval")) == 6 and not records(tmp_path / "0", "eval")
    assert_same_weights_and_optimizer(runs[0], runs[1])
    assert_same_average(runs[0].weight_ema, runs[1].weight_ema)
    assert same_numbers(records(tmp_path / "0"), records(tmp_path / "1"))


def test_the_reported_ema_numbers_are_those_of_a_model_holding_the_average(dataset, trained_tokenizer, tmp_path):
    trainer = GeneratorTrainer(ema_config(dataset, tmp_path, trained_tokenizer["path"]))
    trainer.fit()
    metrics = trainer.evaluate()
    with torch.no_grad():
        for name, parameter in averaged_parameters(trainer.model):
            parameter.copy_(trainer.weight_ema.average[name])
    trainer.weight_ema = None
    averaged = trainer.evaluate()
    assert metrics["valid_cross_entropy_ema"] == averaged["valid_cross_entropy"]
    assert metrics["valid_cross_entropy_ema_by_level"] == averaged["valid_cross_entropy_by_level"]
    assert metrics["valid_cross_entropy"] != averaged["valid_cross_entropy"]


@pytest.mark.parametrize("cached", [False, True], ids=["encoded on the fly", "codes cache"])
def test_the_ema_evaluation_reads_the_validation_windows_again(dataset, trained_tokenizer, tmp_path, cached):
    """Both passes score the same windows (the codes cache's or the encoded ones): with the average equal
    to the weights the two numbers are equal."""
    from ncm_train.codes_cache import encode_for_config

    config = ema_config(dataset, tmp_path / "run", trained_tokenizer["path"])
    if cached:
        encode_for_config(config, ("train", "valid"), out=tmp_path / "codes", device="cpu")
        config.data.codes_dir = str(tmp_path / "codes")
    trainer = GeneratorTrainer(config)
    metrics = trainer.evaluate()  # before any update the average is the weights
    assert metrics["valid_cross_entropy_ema"] == metrics["valid_cross_entropy"]
    assert metrics["valid_cross_entropy_ema_by_level"] == metrics["valid_cross_entropy_by_level"]
    assert metrics["valid_windows"] == 32


def test_the_average_on_the_models_device_is_the_same_average(dataset, trained_tokenizer, tmp_path):
    runs = {}
    for device in ("cpu", "model"):
        trainer = GeneratorTrainer(ema_config(dataset, tmp_path / device, trained_tokenizer["path"], device=device,
                                              eval_every=3))
        trainer.fit()
        runs[device] = trainer
    assert runs["model"].weight_ema.device == runs["model"].device
    assert_same_average(runs["cpu"].weight_ema, runs["model"].weight_ema)
    assert same_numbers(records(tmp_path / "cpu", "eval"), records(tmp_path / "model", "eval"))


# --- checkpoints and resume --------------------------------------------------------------------------------


class Interrupted(Exception):
    pass


def interrupt_after(trainer, step):
    original = trainer.micro_batch_loss

    def micro_batch_loss(tokens, at_step, micro):
        if at_step == step:
            raise Interrupted
        return original(tokens, at_step, micro)

    trainer.micro_batch_loss = micro_batch_loss


@pytest.mark.parametrize("warmup", [True, False], ids=["warm-up", "constant decay"])
def test_a_resumed_run_gives_the_ema_of_the_uninterrupted_run(dataset, trained_tokenizer, tmp_path, warmup):
    def make(run_dir, resume=False):
        return GeneratorTrainer(ema_config(dataset, run_dir, trained_tokenizer["path"], warmup=warmup,
                                           eval_every=3), resume=resume)

    straight = make(tmp_path / "straight")
    assert straight.fit()["step"] == 6

    first_half = make(tmp_path / "resumed")
    interrupt_after(first_half, 4)  # one update after the checkpoint at 3: its EMA update must not survive
    with pytest.raises(Interrupted):
        first_half.fit()
    assert first_half.weight_ema.updates == 4
    assert latest_checkpoint(tmp_path / "resumed" / "checkpoints").name == "step_00000003.pt"

    resumed = make(tmp_path / "resumed", resume=True)
    assert resumed.step == 3 and resumed.weight_ema.updates == 3
    assert resumed.fit()["step"] == 6
    assert_same_weights_and_optimizer(straight, resumed)
    assert_same_average(straight.weight_ema, resumed.weight_ema)
    assert same_numbers(records(tmp_path / "straight", "eval"), records(tmp_path / "resumed", "eval"))
    assert all(not torch.equal(tensor, dict(resumed.model.named_parameters())[name])
               for name, tensor in resumed.weight_ema.average.items())


def test_the_ema_cannot_be_switched_on_or_off_on_resume(dataset, trained_tokenizer, tmp_path, capsys):
    path = trained_tokenizer["path"]
    for enabled in (False, True):
        config = ema_config(dataset, tmp_path / str(enabled), path, enabled=enabled)
        config.train.max_steps = 3
        GeneratorTrainer(config).fit()
    with pytest.raises(ValueError, match="holds no weight EMA.*cannot start in the middle of a run"):
        GeneratorTrainer(ema_config(dataset, tmp_path / "False", path, enabled=True), resume=True)
    with pytest.raises(ValueError, match="holds a weight EMA.*train.ema.enabled=true"):
        GeneratorTrainer(ema_config(dataset, tmp_path / "True", path, enabled=False), resume=True)
    # nothing was written by the refused resumes: both runs still resume with their own setting
    for enabled in (False, True):
        assert latest_checkpoint(tmp_path / str(enabled) / "checkpoints").name == "step_00000003.pt"
        assert GeneratorTrainer(ema_config(dataset, tmp_path / str(enabled), path, enabled=enabled),
                                resume=True).fit()["step"] == 6
    capsys.readouterr()
    # the decay may change: the config decides, and the resume names the change
    config = ema_config(dataset, tmp_path / "True", path, decay=0.99)
    config.train.max_steps = 7
    trainer = GeneratorTrainer(config, resume=True)
    assert "train.ema.decay: 0.999 -> 0.99" in capsys.readouterr().out and trainer.weight_ema.decay == 0.99
    # the command line says it without a traceback
    yaml = tmp_path / "generator.yaml"
    OmegaConf.save(ema_config(dataset, tmp_path / "False", path, enabled=False), yaml)
    with pytest.raises(SystemExit, match="ncm-train generator: .*holds no weight EMA"):
        main(["generator", "--config", str(yaml), "--resume", "train.ema.enabled=true", "train.max_steps=8"])


def test_a_checkpoint_from_before_the_option_resumes_without_naming_it(dataset, trained_tokenizer, tmp_path, capsys):
    """A checkpoint written by code that had no `train.ema` has no such block in its config: it resumes
    with the EMA off, and the resume reports no config change."""
    from ncm_train.checkpoint import atomic_save

    config = ema_config(dataset, tmp_path, trained_tokenizer["path"], enabled=False)
    config.train.max_steps = 3
    GeneratorTrainer(config).fit()
    path = latest_checkpoint(tmp_path / "checkpoints")
    checkpoint = load_checkpoint(path)
    del checkpoint["config"]["train"]["ema"]
    atomic_save(checkpoint, path)
    capsys.readouterr()
    config.train.max_steps = 4
    trainer = GeneratorTrainer(config, resume=True)
    out = capsys.readouterr().out
    assert "train.ema" not in out and "train.max_steps: 3 -> 4" in out
    assert trainer.fit()["step"] == 4 and trainer.weight_ema is None


def test_evaluate_scores_what_the_checkpoint_holds_whatever_the_config_says(dataset, trained_tokenizer, tmp_path,
                                                                             capsys):
    """`ncm-train evaluate` follows the checkpoint: both weights when it holds an EMA, the raw weights when it
    holds none, with train.ema.enabled true or false (the configs have it off; the run may have had it on)."""
    path = trained_tokenizer["path"]
    with_ema, without = tmp_path / "with", tmp_path / "without"
    trainer = GeneratorTrainer(ema_config(dataset, with_ema, path))
    trainer.fit()
    during = trainer.evaluate()
    plain = GeneratorTrainer(ema_config(dataset, without, path, enabled=False))
    plain.fit()
    raw_only = plain.evaluate()
    capsys.readouterr()

    # a checkpoint with an EMA: both numbers, the same ones, with the option on and off
    said = {}
    for enabled, step in ((True, 6), (False, 3)):
        evaluator = GeneratorTrainer(ema_config(dataset, with_ema, path, enabled=enabled), evaluate_only=True)
        result = evaluator.evaluate_checkpoint(step)
        said[enabled] = capsys.readouterr().out
        assert result["step"] == step and EMA_EVAL_KEYS <= set(result)
        assert evaluator.weight_ema is not None and evaluator.weight_ema.updates == step
        if step == 6:
            assert result["valid_cross_entropy"] == during["valid_cross_entropy"]
            assert result["valid_cross_entropy_ema"] == during["valid_cross_entropy_ema"]
    assert "train.ema.enabled" not in said[True]
    assert "train.ema.enabled is false, the checkpoint holds a weight EMA: scoring the raw and the averaged " \
        "weights" in said[False]
    logged = {r["step"]: r for r in records(with_ema, "eval")}
    assert set(logged) == {3, 6} and all(EMA_EVAL_KEYS <= set(r) for r in logged.values())

    # a checkpoint without one: the raw numbers alone, also with the option on (no refusal, no EMA made up)
    for enabled, step in ((False, 6), (True, 3)):
        evaluator = GeneratorTrainer(ema_config(dataset, without, path, enabled=enabled), evaluate_only=True)
        result = evaluator.evaluate_checkpoint(step)
        said[enabled] = capsys.readouterr().out
        assert set(result) == {"step", "valid_cross_entropy", "valid_cross_entropy_by_level", "valid_windows"}
        assert evaluator.weight_ema is None
        if step == 6:
            assert result["valid_cross_entropy"] == raw_only["valid_cross_entropy"]
    assert "train.ema.enabled" not in said[False]
    assert "train.ema.enabled is true, the checkpoint holds no weight EMA: scoring the raw weights only" in \
        said[True]
    assert all(set(r) == OLD_EVAL_KEYS for r in records(without, "eval"))

    # one evaluator, two checkpoints: the average is the one of the checkpoint being scored
    evaluator = GeneratorTrainer(ema_config(dataset, with_ema, path, enabled=False), evaluate_only=True)
    for step in (3, 6):
        (with_ema / "metrics.jsonl").unlink()
        evaluator.evaluate_checkpoint(step)
        assert evaluator.weight_ema.updates == step
    # resuming keeps its rule: the same mismatch is refused there
    with pytest.raises(ValueError, match="holds a weight EMA.*train.ema.enabled=true"):
        GeneratorTrainer(ema_config(dataset, with_ema, path, enabled=False), resume=True)
    with pytest.raises(ValueError, match="holds no weight EMA"):
        GeneratorTrainer(ema_config(dataset, without, path, enabled=True), resume=True)


# --- config ------------------------------------------------------------------------------------------------


def test_the_ema_block_is_checked_and_belongs_to_the_generator(dataset, trained_tokenizer, tmp_path):
    from ncm_train.config import LEGACY_VALUES, stage_defaults, with_defaults

    defaults = stage_defaults("generator").train.ema
    assert defaults == {"enabled": False, "decay": 0.999, "warmup": True, "device": "cpu"}
    path = trained_tokenizer["path"]
    for key, value, message in (("enabled", "yes", "train.ema.enabled must be true or false"),
                                ("warmup", 1, "train.ema.warmup must be true or false"),
                                ("decay", 1.0, "train.ema.decay must be below 1"),
                                ("decay", -0.1, "train.ema.decay must be at least 0"),
                                ("decay", "fast", "train.ema.decay must be a number"),
                                ("device", "cuda", "train.ema.device must be one of cpu, model")):
        with pytest.raises(ValueError, match=message):
            generator_config(dataset, tmp_path, path, ema={"enabled": True, key: value})
    with pytest.raises(ValueError, match="Unknown config keys for the generator stage: train.ema.momentum"):
        generator_config(dataset, tmp_path, path, ema={"momentum": 0.1})
    with pytest.raises(ValueError, match="Unknown config keys for the tokenizer stage: train.ema"):
        tokenizer_config(dataset, tmp_path, ema={"enabled": True})
    # a checkpoint from before the option counts as a run without an EMA
    assert with_defaults({"train": {"max_steps": 5}}, "generator")["train"]["ema"] == OmegaConf.to_container(defaults)
    assert "ema" not in with_defaults({"train": {"max_steps": 5}}, "tokenizer")["train"]
    assert LEGACY_VALUES["generator"]["train.ema.enabled"] is False


@pytest.mark.parametrize("name", ["generator.yaml", "generator_ablation.yaml"])
def test_the_paper_configs_hold_the_block_switched_off(name):
    from ncm_train.upstream import REPO_ROOT

    config = OmegaConf.load(REPO_ROOT / "configs" / "tinystories" / name)
    assert config.train.ema == {"enabled": False, "decay": 0.999, "warmup": True, "device": "cpu"}


# --- export and check ----------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ema_run(dataset, trained_tokenizer, tmp_path_factory):
    root = tmp_path_factory.mktemp("ema_run")
    trainer = GeneratorTrainer(ema_config(dataset, root / "run", trained_tokenizer["path"]))
    trainer.fit()
    return {"run_dir": root / "run", "root": root,
            "average": {name: tensor.clone() for name, tensor in trainer.weight_ema.average.items()}}


def test_the_export_takes_the_average_by_default_and_the_raw_weights_on_request(ema_run, trained_tokenizer, capsys):
    root, tokenizer = ema_run["root"], trained_tokenizer["path"]
    checkpoint = load_checkpoint(latest_checkpoint(ema_run["run_dir"] / "checkpoints"))
    export_generator(ema_run["run_dir"], root / "default", tokenizer=tokenizer)
    assert "[export] generator weights: ema (decay 0.999 with warm-up, 6 updates)" in capsys.readouterr().out
    export_generator(ema_run["run_dir"], root / "ema", tokenizer=tokenizer, weights="ema")
    export_generator(ema_run["run_dir"], root / "raw", tokenizer=tokenizer, weights="raw")
    assert "[export] generator weights: raw (--weights raw; the checkpoint also holds an EMA" in \
        capsys.readouterr().out
    files = {name: torch.load(root / name / "generator.pt", weights_only=True) for name in ("default", "ema", "raw")}
    raw, averaged = files["raw"], files["ema"]
    assert raw["inference"]["weights"] == "raw" and "weights_ema" not in raw["inference"]
    assert averaged["inference"]["weights"] == "ema"
    assert averaged["inference"]["weights_ema"] == {"decay": 0.999, "warmup": True, "updates": 6}
    assert files["default"]["inference"]["weights"] == "ema"
    assert all(torch.equal(tensor, files["default"]["model"][name]) for name, tensor in averaged["model"].items())
    # the raw export is the checkpoint's model; the EMA export has the same keys, types and buffers
    assert list(raw["model"]) == list(checkpoint["model"])
    assert all(torch.equal(tensor, checkpoint["model"][name]) for name, tensor in raw["model"].items())
    assert set(averaged["model"]) == set(raw["model"])
    different = {name for name, tensor in raw["model"].items() if not torch.equal(tensor, averaged["model"][name])}
    assert different == set(ema_run["average"]), "every averaged parameter differs, no buffer does"
    for name, tensor in averaged["model"].items():
        assert tensor.dtype == raw["model"][name].dtype and tensor.device.type == "cpu"
        if name in ema_run["average"]:
            assert torch.equal(tensor, ema_run["average"][name]), name
    for key in ("level0_unigram", "tokenizer_fingerprint", "config"):
        value, other = raw["inference"][key], averaged["inference"][key]
        assert torch.equal(value, other) if torch.is_tensor(value) else value == other
    for name in ("config.yaml", "tokenizer.pt"):
        assert (root / "raw" / name).read_bytes() == (root / "ema" / name).read_bytes()


def test_an_ema_export_loads_in_upstreams_runtime_and_check_names_the_weights(ema_run, trained_tokenizer, dataset,
                                                                              monkeypatch):
    import argparse

    out = ema_run["root"] / "upstream"
    export_generator(ema_run["run_dir"], out, tokenizer=trained_tokenizer["path"])
    monkeypatch.setenv("NCM_DEVICE", "cpu")
    from utils.generation import Generator

    options = argparse.Namespace(precision="fp32", kv_cache=False, resize_matmul=False, compile=False,
                                 cuda_graphs=False)
    runtime = Generator(OmegaConf.load(out / "config.yaml"), out, options)  # load_state_dict(strict=True) inside
    for name, tensor in ema_run["average"].items():
        assert torch.equal(dict(runtime.model.named_parameters())[name], tensor), name
    prefix = torch.full((2, 1), runtime.eos, dtype=torch.long)
    first = torch.multinomial(runtime.initial_probabilities, 2, replacement=True).view(2, 1)
    assert runtime.generate_tokens(prefix, first).shape[0] == 2

    data = OmegaConf.create(dataset["data"])
    result = run_check(out, data, device="cpu", max_windows=16, generator_windows=32)  # eval.max_windows is 32
    assert result["generator"]["weights"] == "ema"
    assert result["generator"]["weights_ema"] == {"decay": 0.999, "warmup": True, "updates": 6}
    assert "  weights in generator.pt                   ema (decay 0.999 with warm-up, 6 updates)" in \
        format_report(result)
    # the check scores the weights the file holds: the number the trainer reports for the average
    trainer = GeneratorTrainer(ema_config(dataset, ema_run["run_dir"], trained_tokenizer["path"]), evaluate_only=True)
    checkpoint = load_checkpoint(latest_checkpoint(ema_run["run_dir"] / "checkpoints"))
    trainer.model.load_state_dict(checkpoint["model"])
    trainer.load_extra_state(checkpoint["extra"])
    assert result["generator"]["cross_entropy"] == pytest.approx(trainer.evaluate()["valid_cross_entropy_ema"],
                                                                 rel=1e-6)


def test_a_run_without_an_ema_exports_raw_weights_and_refuses_ema(dataset, trained_tokenizer, tmp_path, capsys):
    config = ema_config(dataset, tmp_path / "run", trained_tokenizer["path"], enabled=False)
    GeneratorTrainer(config).fit()
    out = tmp_path / "export"
    with pytest.raises(ValueError, match="--weights ema: .* holds no weight EMA"):
        export_generator(tmp_path / "run", out, tokenizer=trained_tokenizer["path"], weights="ema")
    assert not out.exists(), "nothing was written"
    with pytest.raises(ValueError, match="weights must be raw or ema"):
        export_generator(tmp_path / "run", out, tokenizer=trained_tokenizer["path"], weights="best")
    with pytest.raises(ValueError, match="--weights chooses the weights of a generator run"):
        export(out, tokenizer_run=trained_tokenizer["run_dir"], weights="raw")
    capsys.readouterr()
    main(["export", "--out", str(out), "--generator-run", str(tmp_path / "run"),
          "--tokenizer", str(trained_tokenizer["path"])])
    assert "[export] generator weights: raw (the checkpoint holds no EMA)" in capsys.readouterr().out
    generator = torch.load(out / "generator.pt", weights_only=True)
    assert generator["inference"]["weights"] == "raw"
    assert set(generator["inference"]) == {"level0_unigram", "config", "tokenizer_fingerprint", "weights"}
    checkpoint = load_checkpoint(latest_checkpoint(tmp_path / "run" / "checkpoints"))
    assert all(torch.equal(tensor, checkpoint["model"][name]) for name, tensor in generator["model"].items())
    with pytest.raises(SystemExit, match="ncm-train export: --weights ema"):
        main(["export", "--out", str(out), "--generator-run", str(tmp_path / "run"), "--weights", "ema"])
    result = run_check(out, OmegaConf.create(dataset["data"]), device="cpu", max_windows=16)
    assert result["generator"]["weights"] == "raw"
    assert "  weights in generator.pt                   raw" in format_report(result)
    # a file that does not say (the official checkpoint, an export from before the option)
    del generator["inference"]["weights"]
    torch.save(generator, out / "generator.pt")
    result = run_check(out, OmegaConf.create(dataset["data"]), device="cpu", max_windows=16)
    assert result["generator"]["weights"] == "not recorded"
    assert "  weights in generator.pt                   not recorded" in format_report(result)


def test_the_benchmark_times_the_ema_update_as_a_part_of_its_own(dataset, trained_tokenizer, tmp_path):
    from ncm_train.benchmark import parse_variant, run_benchmark

    path = tmp_path / "generator.yaml"
    OmegaConf.save(generator_config(dataset, tmp_path / "run", trained_tokenizer["path"]), path)
    plain, averaged = run_benchmark(str(path), [parse_variant("plain"), parse_variant("ema: train.ema.enabled=true")],
                                    warmup=1, steps=1, profile_steps=2, run_dir=tmp_path)
    assert plain["error"] is None and averaged["error"] is None
    assert "weight ema" not in plain["parts_ms"] and averaged["parts_ms"]["weight ema"] > 0
