"""The pure parts of the Kaggle benchmark kernel (scripts/kaggle/benchmark/benchmark_kernel.py): the plan after
the probe encode, the training subset and the agreement check. Importing the kernel runs nothing."""

import importlib.util
import json
import subprocess
import sys

import numpy as np
import pytest

from conftest import WINDOW, generator_config
from ncm_train.codes_cache import encode_for_config
from ncm_train.data import TokenWindows, WindowSpec
from ncm_train.upstream import REPO_ROOT

KERNEL = REPO_ROOT / "scripts" / "kaggle" / "benchmark" / "benchmark_kernel.py"


@pytest.fixture(scope="module")
def kernel():
    spec = importlib.util.spec_from_file_location("benchmark_kernel", KERNEL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def probe(status, windows=20_000, seconds=20.0, count=2_592_784):
    return {"split": "train", "count": count, "window_length": 128, "status": status, "windows": windows,
            "seconds": seconds}


def test_the_plan_after_the_probe(kernel):
    fast = kernel.encode_plan(probe("stopped at limit", seconds=10.0), 45)  # 2,000 windows/s: 21.6 min
    assert fast["action"] == "continue" and fast["rate"] == 2000
    assert fast["projected_minutes"] == pytest.approx(21.6, rel=0.01)
    assert kernel.encode_plan(probe("stopped at limit", seconds=60.0), 45)["action"] == "subset"
    # a split no larger than the probe is finished by the probe: nothing to continue, no partial record
    assert kernel.encode_plan(probe("done", windows=5_000, seconds=5.0, count=5_000), 45)["action"] == "done"
    already = kernel.encode_plan(probe("already done", windows=5_000, seconds=0.0, count=5_000), 45)
    assert already == {"action": "done", "rate": None, "projected_minutes": None}


def test_the_larger_batch_is_the_largest_whose_projected_peak_fits(kernel):
    # tokenizer: 3 GB at batch 64 on a 15 GB T4 projects to 12 GB at 256, 18 GB at 384
    assert kernel.largest_fitting_batch(3.0, 64, 15.0, kernel.TOKENIZER_LARGER_BATCHES) == 256
    assert kernel.largest_fitting_batch(1.0, 64, 15.0, kernel.TOKENIZER_LARGER_BATCHES) == 512
    assert kernel.largest_fitting_batch(14.0, 64, 15.0, kernel.TOKENIZER_LARGER_BATCHES) == 128, "none fits: the last"
    assert kernel.largest_fitting_batch(4.0, 16, 15.0, kernel.LARGER_BATCHES) == 48


def test_the_subset_holds_the_first_windows_of_the_full_stream(kernel, dataset, tmp_path):
    root = dataset["root"]
    train_bin, offsets = kernel.write_subset(root / "train_offsets.npy", root / "train.bin", tmp_path, 40, WINDOW)
    spec = WindowSpec(length=WINDOW)
    full = TokenWindows(dataset["train_tokens"], spec, dataset["train_offsets"])
    subset = TokenWindows(np.fromfile(train_bin, dtype=np.uint16), spec, np.load(offsets))
    assert len(subset) == 40 and np.array_equal(subset.get(np.arange(40)), full.get(np.arange(40)))
    # more windows asked than there are: all of them (the stream ends after the last window's story)
    train_bin, offsets = kernel.write_subset(root / "train_offsets.npy", root / "train.bin", tmp_path / "all", 10**6,
                                             WINDOW)
    everything = TokenWindows(np.fromfile(train_bin, dtype=np.uint16), spec, np.load(offsets))
    assert np.array_equal(everything.get(np.arange(len(full))), full.get(np.arange(len(full))))


def test_the_agreement_check_runs_and_finds_the_cache_equal(kernel, dataset, trained_tokenizer, tmp_path):
    config = generator_config(dataset, tmp_path / "run", trained_tokenizer["path"])
    encode_for_config(config, ("train",), out=tmp_path / "codes", device="cpu")
    overrides = [f"tokenizer.path={trained_tokenizer['path']}", f"data.train_bin={dataset['data']['train_bin']}",
                 f"data.train_offsets={dataset['data']['train_offsets']}", "data.eos_token_id=0"]
    code = kernel.agreement_code(overrides, str(tmp_path / "codes")).replace('"cuda"', '"cpu"')
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["windows"] == kernel.AGREEMENT_WINDOWS and result["mismatching_codes"] == 0
