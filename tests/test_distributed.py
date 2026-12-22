"""Training on several processes (ncm_train/distributed.py): two CPU processes over gloo must train what one
process trains with the whole micro-batch, up to the order of floating-point sums.

The two-process runs start in fresh processes (`torch.multiprocessing.spawn`, and `torchrun` for the command
line); the one-process reference runs here, with train.batch_size twice the per-process batch. Dropout is
off in these models: with it on, the processes draw other masks than one process (on the CPU they even share
one random stream), and there is nothing to compare. Nested dropout stays on (one decision per forward,
shared by the processes) and dead-code restarts are on (rows drawn from the whole micro-batch)."""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp
from omegaconf import OmegaConf

from conftest import generator_config, tokenizer_config
from ncm_train import distributed
from ncm_train.checkpoint import cpu_state, latest_checkpoint, load_checkpoint
from ncm_train.codes_cache import encode_for_config
from ncm_train.corruption import corrupt_codes
from ncm_train.generator_trainer import GeneratorTrainer
from ncm_train.tokenizer_trainer import TokenizerTrainer, refuse_world_size_scaling
from ncm_train.upstream import REPO_ROOT

PER_PROCESS = 4  # windows per process per micro-batch; the one-process reference takes 8
# Float32 sums in another order, through six AdamW updates and the codebook EMA
RTOL, ATOL = 2e-4, 2e-5


# `torchrun`, with the host's name looked up as localhost: some Macs take seconds per lookup of their own
# name (socket.getfqdn), and torchrun's launcher looks it up several times. The workers are untouched.
TORCHRUN = ("import socket, sys; socket.getfqdn = lambda name='': 'localhost'; sys.argv[0] = 'torchrun'; "
            "from torch.distributed.run import main; main()")
LOOPBACK = "lo0" if sys.platform == "darwin" else "lo"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _train(config, resume=False, scaler=False):
    """Train `config` (in a worker process or here) and return what the comparison needs."""
    trainer = (TokenizerTrainer if config.stage == "tokenizer" else GeneratorTrainer)(config, resume=resume)
    if scaler:  # the FP16 path on the CPU: a scaled loss, scaled gradients, unscaled before clipping
        trainer.scaler = torch.amp.GradScaler("cpu", enabled=True, init_scale=1024.0)
    summary = trainer.fit()
    ema = getattr(trainer, "weight_ema", None)  # the generator's weight EMA (train.ema), kept by process 0
    return {"summary": summary, "model": cpu_state(trainer.model), "optimizer": trainer.optimizer.state_dict(),
            "scale": trainer.scaler.get_scale() if trainer.scaler.is_enabled() else None,
            "ema": None if ema is None else ema.state_dict()}


def _worker(rank, world_size, port, out_dir, config, resume, scaler):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), WORLD_SIZE=str(world_size),
                      RANK=str(rank), LOCAL_RANK=str(rank), GLOO_SOCKET_IFNAME=LOOPBACK)
    torch.set_num_threads(2)
    if config.train.compile:  # eager's random numbers (nested dropout) in compiled code, as test_compile.py
        import torch._inductor.config as inductor_config

        inductor_config.fallback_random = True
    try:
        torch.save(_train(config, resume, scaler), Path(out_dir) / f"rank{rank}.pt")
    finally:
        distributed.shutdown()


def train_in_processes(config, out_dir, world_size=2, resume=False, scaler=False) -> list[dict]:
    """Train `config` as `world_size` processes; the result of every process, by rank."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mp.spawn(_worker, args=(world_size, free_port(), str(out_dir), config, resume, scaler), nprocs=world_size,
             join=True)
    return [torch.load(out_dir / f"rank{rank}.pt", weights_only=False) for rank in range(world_size)]


def train_records(run_dir, event="train"):
    lines = (Path(run_dir) / "metrics.jsonl").read_text().splitlines()
    return [r for r in map(json.loads, lines) if r["event"] == event]


def assert_same_training(single: dict, split: dict, rtol=RTOL, atol=ATOL):
    assert single["summary"]["step"] == split["summary"]["step"]
    assert single["model"].keys() == split["model"].keys()
    for name, tensor in single["model"].items():
        if tensor.is_floating_point():
            torch.testing.assert_close(split["model"][name], tensor, rtol=rtol, atol=atol,
                                       msg=lambda m, name=name: f"{name}: {m}")
        else:
            assert torch.equal(split["model"][name], tensor), name
    for index, state in single["optimizer"]["state"].items():
        for key, value in state.items():
            torch.testing.assert_close(split["optimizer"]["state"][index][key], value, rtol=rtol, atol=atol,
                                       msg=lambda m, at=(index, key): f"optimizer {at}: {m}")
    assert split["scale"] == single["scale"]


def assert_same_processes(results: list[dict]):
    """Every process ends with the same weights, buffers (codebooks, EMA statistics, hit flags) and optimizer
    state, bit for bit."""
    first = results[0]
    for other in results[1:]:
        for name, tensor in first["model"].items():
            assert torch.equal(other["model"][name], tensor), name
        for index, state in first["optimizer"]["state"].items():
            for key, value in state.items():
                assert torch.equal(other["optimizer"]["state"][index][key], value), (index, key)


def assert_same_records(single_dir, split_dir, rtol=1e-5):
    single, split = train_records(single_dir), train_records(split_dir)
    assert [r["step"] for r in split] == [r["step"] for r in single]
    for one, two in zip(single, split, strict=True):
        for key in ("loss", "cross_entropy", "vq_loss", "grad_norm", "lr"):
            if key in one:
                assert two[key] == pytest.approx(one[key], rel=rtol), (one["step"], key)
        if "cross_entropy_by_level" in one:
            assert two["cross_entropy_by_level"] == pytest.approx(one["cross_entropy_by_level"], rel=rtol)
    single_evals, split_evals = train_records(single_dir, "eval"), train_records(split_dir, "eval")
    assert [r["step"] for r in split_evals] == [r["step"] for r in single_evals]
    for one, two in zip(single_evals, split_evals, strict=True):
        for key, value in one.items():
            if key != "seconds" and isinstance(value, float):
                assert two[key] == pytest.approx(value, rel=1e-4, abs=1e-6), (one["step"], key)


def tiny_tokenizer(dataset, run_dir, batch_size, **train):
    """The tiny tokenizer with dropout off, nested dropout and dead-code restarts on, padded windows (so the
    processes hold different numbers of counted positions) and an evaluation every 3 updates."""
    config = tokenizer_config(dataset, run_dir, batch_size=batch_size, **train)
    config.vqvae.dropout = 0.0
    config.vqvae.vector_quantizer_config.restart_threshold = 0.9  # dead codes from the 5th forward on
    config.data.window.short_stories = "pad"
    config.eval.every_steps = 3
    return config


def tiny_generator(dataset, run_dir, tokenizer_path, batch_size, **train):
    config = generator_config(dataset, run_dir, tokenizer_path, batch_size=batch_size, **train)
    config.model.dropout = 0.0
    config.eval.every_steps = 3
    return config


# --- what does not need several processes ----------------------------------------------------------------


def test_each_process_takes_its_consecutive_part_of_the_micro_batch():
    indices = np.arange(12)
    parts = [distributed.process_rows(indices, distributed.Processes(rank, 3, rank)) for rank in range(3)]
    assert [part.tolist() for part in parts] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    assert distributed.process_rows(indices, distributed.SINGLE) is indices


def test_the_global_batch_must_split_into_whole_micro_batches_of_every_process(dataset, tmp_path, monkeypatch):
    assert distributed.accumulation_steps(16, 4, 2) == 2 and distributed.accumulation_steps(16, 8, 1) == 2
    with pytest.raises(ValueError, match=r"multiple of train.batch_size \(8\) x 2 processes = 16"):
        distributed.accumulation_steps(8, 8, 2)
    # a training process stops before any process group starts: no process waits for another
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "1")
    config = tokenizer_config(dataset, tmp_path, global_batch_size=8, batch_size=8)
    with pytest.raises(ValueError, match="x 2 processes"):
        TokenizerTrainer(config)
    assert not torch.distributed.is_initialized()
    with pytest.raises(ValueError, match="evaluation runs in one process"):
        TokenizerTrainer(config, evaluate_only=True)


def test_upstreams_world_size_scaling_of_the_decay_is_refused_with_several_processes(dataset, tmp_path):
    vq = TokenizerTrainer(tokenizer_config(dataset, tmp_path)).model.vq
    vq.ema_scale_by_world_size = True
    refuse_world_size_scaling(vq, 1)  # one process: upstream scales by 1, nothing changes
    with pytest.raises(ValueError, match="ema_scale_by_world_size must be false"):
        refuse_world_size_scaling(vq, 2)


def test_a_process_corrupts_its_rows_as_one_process_corrupts_the_whole_micro_batch():
    lengths, sizes, rates = [1, 4, 8], [16, 16, 16], [0.7, 0.4]
    codes = torch.randint(0, 16, (6, sum(lengths)), generator=torch.Generator().manual_seed(0))
    whole = corrupt_codes(codes, lengths, sizes, rates, torch.Generator().manual_seed(5))
    parts = [corrupt_codes(codes[rows], lengths, sizes, rates, torch.Generator().manual_seed(5), (rows.start, 6))
             for rows in (slice(0, 3), slice(3, 6))]
    assert torch.equal(torch.cat(parts), whole)
    assert not torch.equal(whole, codes)
    with pytest.raises(ValueError, match="not inside"):
        corrupt_codes(codes[:3], lengths, sizes, rates, torch.Generator(), (4, 6))


def test_the_launch_environment(monkeypatch):
    assert distributed.launch_environment() == distributed.SINGLE  # pytest is no torchrun process
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "1")
    assert distributed.launch_environment() == distributed.Processes(rank=1, world_size=2, local_rank=1)
    monkeypatch.setenv("RANK", "2")
    with pytest.raises(ValueError, match="inconsistent launch environment"):
        distributed.launch_environment()
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")  # two machines of one process each
    with pytest.raises(ValueError, match="one machine only: LOCAL_WORLD_SIZE=1 processes here, WORLD_SIZE=2"):
        distributed.launch_environment()
    monkeypatch.delenv("WORLD_SIZE")  # without WORLD_SIZE a stray RANK means nothing
    monkeypatch.setenv("RANK", "3")
    assert distributed.launch_environment() == distributed.SINGLE


def test_the_cuda_graph_refusal_counts_the_micro_batches_of_one_process(dataset, tmp_path, monkeypatch):
    options = {"global_batch_size": 16, "batch_size": 8, "compile": True, "compile_mode": "reduce-overhead"}
    with pytest.raises(ValueError, match="with 2 micro-batches per update per process"):
        tokenizer_config(dataset, tmp_path, **options)
    monkeypatch.setenv("WORLD_SIZE", "2")  # 8 windows in each of 2 processes: one micro-batch per update
    tokenizer_config(dataset, tmp_path, **options)


def test_commands_other_than_training_ignore_a_stray_rank(dataset, tmp_path, monkeypatch, capsys):
    from ncm_train.cli import main

    config_path = tmp_path / "tokenizer.yaml"
    OmegaConf.save(tokenizer_config(dataset, tmp_path / "run"), config_path)
    monkeypatch.setenv("RANK", "3")
    with pytest.raises(SystemExit, match="holds no checkpoint to evaluate"):  # it went on to evaluate
        main(["evaluate", "--config", str(config_path)])
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(SystemExit, match="runs in one process"):
        main(["evaluate", "--config", str(config_path)])


# --- two processes against one ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["upstream", "lean", "fp16 scaler"])
def test_two_tokenizer_processes_train_what_one_process_trains(variant, dataset, tmp_path):
    options = {"lean_quantizer": True} if variant == "lean" else {}
    scaler = variant == "fp16 scaler"
    single = _train(tiny_tokenizer(dataset, tmp_path / "one", 2 * PER_PROCESS, **options), scaler=scaler)
    results = train_in_processes(tiny_tokenizer(dataset, tmp_path / "two", PER_PROCESS, **options),
                                 tmp_path / "results", scaler=scaler)
    assert_same_processes(results)
    assert_same_training(single, results[0])
    assert_same_records(tmp_path / "one", tmp_path / "two")
    # the hit flags are the union over the processes (each process alone saw only its windows' codes)
    assert int(single["model"]["vq.codebook_hit_3"].sum()) > 0
    checkpoint = load_checkpoint(latest_checkpoint(tmp_path / "two" / "checkpoints"))
    assert checkpoint["world_size"] == 2 and checkpoint["step"] == 6
    assert sorted(p.name for p in (tmp_path / "two").iterdir()) == ["checkpoints", "metrics.jsonl"]


@pytest.mark.parametrize("cached", [False, True], ids=["encoded", "codes cache"])
def test_two_generator_processes_train_what_one_process_trains(cached, dataset, trained_tokenizer, tmp_path):
    path = trained_tokenizer["path"]
    extra = {}
    if cached:
        codes_dir = tmp_path / "codes"
        encode_for_config(generator_config(dataset, tmp_path / "unused", path), ("train", "valid"), out=codes_dir,
                          device="cpu")
        extra = {"codes_dir": str(codes_dir)}

    def make(run_dir, batch_size):
        config = tiny_generator(dataset, run_dir, path, batch_size)
        config.data.codes_dir = extra.get("codes_dir")
        return config

    single = _train(make(tmp_path / "one", 2 * PER_PROCESS))
    results = train_in_processes(make(tmp_path / "two", PER_PROCESS), tmp_path / "results")
    assert_same_processes(results)
    assert_same_training(single, results[0])
    assert_same_records(tmp_path / "one", tmp_path / "two")
    assert sorted(p.name for p in (tmp_path / "two").iterdir()) == ["checkpoints", "metrics.jsonl"]


def test_two_generator_processes_keep_one_weight_ema_the_one_of_one_process(dataset, trained_tokenizer, tmp_path):
    """train.ema with two processes: process 0 alone keeps the average (the weights are the same in both
    after every update), it is one process's average up to the order of float sums, the checkpoint holds
    it, and one process resumes from it. An evaluation of both weights runs every 3 updates."""
    def make(run_dir, batch_size, **train):
        config = tiny_generator(dataset, run_dir, trained_tokenizer["path"], batch_size, **train)
        config.train.ema.enabled = True
        return config

    single = _train(make(tmp_path / "one", 2 * PER_PROCESS))
    results = train_in_processes(make(tmp_path / "two", PER_PROCESS), tmp_path / "results")
    assert_same_processes(results)
    assert_same_training(single, results[0])
    assert_same_records(tmp_path / "one", tmp_path / "two")
    assert results[1]["ema"] is None and results[0]["ema"]["updates"] == single["ema"]["updates"] == 6
    for name, tensor in single["ema"]["parameters"].items():
        torch.testing.assert_close(results[0]["ema"]["parameters"][name], tensor, rtol=RTOL, atol=ATOL)
    evals = train_records(tmp_path / "two", "eval")
    assert [r["step"] for r in evals] == [3, 6] and all("valid_cross_entropy_ema" in r for r in evals)
    saved = load_checkpoint(latest_checkpoint(tmp_path / "two" / "checkpoints"))["extra"]["weight_ema"]
    assert all(torch.equal(tensor, results[0]["ema"]["parameters"][name])
               for name, tensor in saved["parameters"].items())

    # two processes to update 3, then one: the average of the straight single-process run
    train_in_processes(make(tmp_path / "two-one", PER_PROCESS, max_steps=3), tmp_path / "r1")
    resumed = _train(make(tmp_path / "two-one", 2 * PER_PROCESS), resume=True)
    assert resumed["ema"]["updates"] == 6
    for name, tensor in single["ema"]["parameters"].items():
        torch.testing.assert_close(resumed["ema"]["parameters"][name], tensor, rtol=RTOL, atol=ATOL)
    # one process to update 3, then two: every process accepts the checkpoint, process 0 loads the average
    _train(make(tmp_path / "one-two", 2 * PER_PROCESS, max_steps=3))
    one_then_two = train_in_processes(make(tmp_path / "one-two", PER_PROCESS), tmp_path / "r2", resume=True)
    assert one_then_two[1]["ema"] is None and one_then_two[0]["ema"]["updates"] == 6
    for name, tensor in single["ema"]["parameters"].items():
        torch.testing.assert_close(one_then_two[0]["ema"]["parameters"][name], tensor, rtol=RTOL, atol=ATOL)


def test_a_run_resumes_across_process_counts(dataset, tmp_path, capsys):
    """Two processes to update 3, one to 6; and one to 3, two to 6: both end where one process ends."""
    straight = _train(tiny_tokenizer(dataset, tmp_path / "straight", 2 * PER_PROCESS))

    train_in_processes(tiny_tokenizer(dataset, tmp_path / "two-one", PER_PROCESS, max_steps=3), tmp_path / "r1")
    capsys.readouterr()
    two_then_one = _train(tiny_tokenizer(dataset, tmp_path / "two-one", 2 * PER_PROCESS), resume=True)
    out = capsys.readouterr().out
    assert "2 process(es) -> 1, the same micro-batch of 8 windows" in out
    assert "dropout masks and dead-code restart draws differ" in out and "as it would have" not in out
    assert_same_training(straight, two_then_one)

    _train(tiny_tokenizer(dataset, tmp_path / "one-two", 2 * PER_PROCESS, max_steps=3))
    one_then_two = train_in_processes(tiny_tokenizer(dataset, tmp_path / "one-two", PER_PROCESS), tmp_path / "r2",
                                      resume=True)
    assert_same_processes(one_then_two)
    assert_same_training(straight, one_then_two[0])
    for run in ("two-one", "one-two"):
        steps = [r["step"] for r in train_records(tmp_path / run)]
        assert steps == [1, 2, 3, 4, 5, 6], run  # one record per update, from one process


def test_a_compiled_lean_tokenizer_on_two_processes(dataset, tmp_path):
    """torch.compile with the summed statistics inside the compiled quantizer: the losses of one eager process."""
    single = _train(tiny_tokenizer(dataset, tmp_path / "one", 2 * PER_PROCESS, lean_quantizer=True, max_steps=4))
    config = tiny_tokenizer(dataset, tmp_path / "two", PER_PROCESS, lean_quantizer=True, max_steps=4, compile=True)
    results = train_in_processes(config, tmp_path / "results")
    assert_same_processes(results)
    assert_same_training(single, results[0])
    assert_same_records(tmp_path / "one", tmp_path / "two")


def test_the_command_line_under_torchrun_writes_and_prints_from_one_process(dataset, tmp_path):
    config = tiny_tokenizer(dataset, tmp_path / "run", PER_PROCESS)
    config_path = tmp_path / "tokenizer.yaml"
    OmegaConf.save(config, config_path)
    command = [sys.executable, "-c", TORCHRUN, "--standalone", "--nproc_per_node=2",
               "-m", "ncm_train.cli", "tokenizer", "--config", str(config_path)]
    environment = {**os.environ, "OMP_NUM_THREADS": "2", "GLOO_SOCKET_IFNAME": LOOPBACK}
    done = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, env=environment, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    lines = done.stdout.splitlines()
    assert sum(line.startswith("[tokenizer] device cpu") for line in lines) == 1, done.stdout
    assert "batch 4 x 2 processes x 2 = 16" in done.stdout
    assert sum(line.startswith("{") for line in lines) == 1  # the summary, once
    assert sum("eval @ 3" in line for line in lines) == 1
    assert [r["step"] for r in train_records(tmp_path / "run")] == [1, 2, 3, 4, 5, 6]
    assert [r["step"] for r in train_records(tmp_path / "run", "eval")] == [3, 6]
    assert sorted(p.name for p in (tmp_path / "run" / "checkpoints").iterdir()) == \
        ["step_00000003.pt", "step_00000006.pt"]

    # a global batch the processes cannot split: every process stops with the error, none waits
    bad = [*command, "train.global_batch_size=8", "train.batch_size=8", f"run_dir={tmp_path / 'bad'}"]
    done = subprocess.run(bad, cwd=REPO_ROOT, capture_output=True, text=True, env=environment, timeout=300)
    assert done.returncode != 0 and "x 2 processes = 16" in done.stderr
    # only training runs as several processes
    evaluate = [*command[:-3], "evaluate", "--config", str(config_path)]
    done = subprocess.run(evaluate, cwd=REPO_ROOT, capture_output=True, text=True, env=environment, timeout=300)
    assert done.returncode != 0 and "runs in one process" in done.stderr
