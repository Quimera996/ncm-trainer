"""The pure parts of the Kaggle training kernel (scripts/kaggle/train/train_kernel.py): finding the earlier
session's run, the deadline and the command. Importing the kernel runs nothing."""

import importlib.util
import json

import pytest

from ncm_train.cli import build_parser
from ncm_train.upstream import REPO_ROOT

FOLDER = REPO_ROOT / "scripts" / "kaggle" / "train"


@pytest.fixture(scope="module")
def kernel():
    spec = importlib.util.spec_from_file_location("train_kernel", FOLDER / "train_kernel.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checkpoints(run_dir, *steps):
    (run_dir / "checkpoints").mkdir(parents=True)
    for step in steps:
        (run_dir / "checkpoints" / f"step_{step:08d}.pt").write_bytes(b"")
    return run_dir


def test_the_earlier_run_with_the_newest_checkpoint_is_continued(kernel, tmp_path):
    assert kernel.find_previous_run(tmp_path, "tok") is None
    checkpoints(tmp_path / "ncm-train-t4x2" / "runs" / "tok", 1000, 2000)
    newer = checkpoints(tmp_path / "ncm-train-state" / "runs" / "tok", 3000)
    checkpoints(tmp_path / "ncm-train-t4x2" / "runs" / "other", 9000)  # another run's name
    (tmp_path / "empty" / "runs" / "tok").mkdir(parents=True)  # a run directory without a checkpoint
    assert kernel.find_previous_run(tmp_path, "tok") == newer
    assert kernel.newest_step(newer) == 3000 and kernel.newest_step(tmp_path / "empty" / "runs" / "tok") is None


def test_the_deadline_leaves_the_margin_before_the_session_ends(kernel):
    assert kernel.session_deadline(1000.0, 12.0, 45) == 1000.0 + 12 * 3600 - 45 * 60


def test_the_command_is_torchrun_over_every_gpu_resuming_the_run(kernel, tmp_path):
    command = kernel.train_command("python", 2, "generator", "configs/tinystories/generator.yaml", "t4",
                                   tmp_path / "runs" / "gen", ["tokenizer.path=x.pt"], 1234.6)
    assert command[:5] == ["python", "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2"]
    assert command[5:7] == ["-m", "ncm_train.cli"]
    assert command[-2:] == [f"run_dir={tmp_path / 'runs' / 'gen'}", "train.deadline_unix=1235"]
    args = build_parser().parse_args(command[7:])  # what ncm_train.cli makes of it
    assert args.command == "generator" and args.resume and args.machine == "t4"
    assert args.overrides == ["tokenizer.path=x.pt", f"run_dir={tmp_path / 'runs' / 'gen'}",
                              "train.deadline_unix=1235"]


def test_the_kernel_metadata(kernel):
    metadata = json.loads((FOLDER / "kernel-metadata.json").read_text())
    assert metadata["id"] == "<your-kaggle-user>/ncm-train-t4x2"
    assert metadata["code_file"] == "train_kernel.py" and metadata["machine_shape"] == "NvidiaTeslaT4"
    assert metadata["enable_gpu"] == "true" and metadata["enable_internet"] == "true"
    assert metadata["dataset_sources"] == ["<your-kaggle-user>/ncm-tinystories",
                                           "<your-kaggle-user>/ncm-trainer-code"]
    assert (REPO_ROOT / kernel.CONFIG).is_file() and kernel.STAGE in ("tokenizer", "generator")


@pytest.mark.parametrize("config", ["configs/tinystories/tokenizer.yaml", "configs/tinystories/generator.yaml",
                                    "configs/tinystories/generator_ablation.yaml"])
def test_the_tinystories_configs_split_over_two_t4s(config, kernel):
    from ncm_train.config import accumulation_steps, load_config

    loaded = load_config(REPO_ROOT / config, ["train.deadline_unix=1734000000"], machine=kernel.MACHINE)
    per_micro_batch = int(loaded.train.batch_size) * 2
    assert accumulation_steps(loaded, 2) == int(loaded.train.global_batch_size) // per_micro_batch
