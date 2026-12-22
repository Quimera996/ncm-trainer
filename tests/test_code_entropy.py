"""The tokenizer metrics of `ncm-train check` that say how predictable a level's codes are: the entropy of
its codes and of a code given the code to its left (ncm_train/evaluation.py)."""

import math

import numpy as np
import pytest
from omegaconf import OmegaConf

from conftest import CODEBOOK, LEVELS
from ncm_train.check import format_report, run_check
from ncm_train.evaluation import LeftNeighbourCounts, entropy_given_left, entropy_of_counts


def test_the_entropy_of_counts_is_in_nats():
    assert entropy_of_counts([5, 5, 5, 5]) == pytest.approx(math.log(4))
    assert entropy_of_counts([7, 0, 0]) == 0.0
    assert entropy_of_counts([3, 1]) == pytest.approx(-(0.75 * math.log(0.75) + 0.25 * math.log(0.25)))
    with pytest.raises(ValueError, match="No counts"):
        entropy_of_counts([0, 0])


def test_a_level_where_each_code_determines_the_next_has_no_entropy_given_the_left_code():
    start = np.arange(8).repeat(5)[:, None]  # 40 windows, every start code equally often
    cycle = (start + np.arange(6)[None, :]) % 8  # the code to the right is always the code plus one
    assert entropy_given_left(cycle, 8) == pytest.approx(0.0, abs=1e-12)
    assert entropy_given_left(np.full((10, 4), 3), 8) == pytest.approx(0.0, abs=1e-12)  # one code only
    # the codes themselves are spread evenly: their own entropy is log 8, the pairs add nothing to it
    assert entropy_of_counts(np.bincount(cycle.reshape(-1), minlength=8)) == pytest.approx(math.log(8))


def test_independent_uniform_codes_have_about_the_entropy_of_one_code():
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 8, size=(4000, 6))  # 20,000 pairs for 64 possible ones
    assert entropy_given_left(codes, 8) == pytest.approx(math.log(8), abs=5e-3)
    assert entropy_given_left(codes, 8) <= math.log(8)


def test_a_hand_made_level():
    # pairs: (0,0) x2, (0,1) x2, (1,0) x4 -> H(pairs) = 1.5 ln 2; left codes: 0 x4, 1 x4 -> ln 2
    codes = np.array([[0, 0], [0, 0], [0, 1], [0, 1], [1, 0], [1, 0], [1, 0], [1, 0]])
    assert entropy_given_left(codes, 2) == pytest.approx(0.5 * math.log(2))
    # the left codes are those of the pairs: the last position of a window is nobody's left neighbour,
    # and pairs do not cross windows (window 1 ends in 1, window 2 starts with 0: no (1, 0) pair)
    codes = np.array([[0, 0, 1], [0, 0, 1]])  # pairs (0,0) x2, (0,1) x2; left codes 0 x4
    assert entropy_given_left(codes, 2) == pytest.approx(math.log(2))


def test_a_level_of_one_code_has_no_left_neighbour_and_bad_codes_are_refused():
    assert entropy_given_left(np.array([[3], [1], [2]]), 4) is None
    assert entropy_given_left(np.empty((0, 5), dtype=np.int64), 4) is None
    with pytest.raises(ValueError, match="codes must be in 0..3"):
        entropy_given_left(np.array([[0, 4]]), 4)
    with pytest.raises(ValueError, match=r"\[windows, level length\]"):
        entropy_given_left(np.array([0, 1, 2]), 4)


def test_few_windows_bias_the_estimate_low():
    """With far fewer pairs than possible pairs the estimate cannot reach the true value: it is bounded
    by log(pairs counted) - H(left codes)."""
    rng = np.random.default_rng(1)
    few = rng.integers(0, 64, size=(50, 5))  # 200 pairs for 4,096 possible ones; the true value is log 64
    estimate = entropy_given_left(few, 64)
    assert estimate < math.log(64) - 1.0
    left = entropy_of_counts(np.bincount(few[:, :-1].reshape(-1), minlength=64))
    assert estimate <= math.log(200) - left + 1e-12


def test_counts_added_batch_by_batch_are_the_counts_of_all_windows(monkeypatch):
    rng = np.random.default_rng(2)
    codes = rng.integers(0, 16, size=(300, 9))
    codes[:, 1::2] = (codes[:, 0::2][:, :4] * 3 + 1) % 16  # every second code follows from its left neighbour
    whole = entropy_given_left(codes, 16)
    assert 0.5 < whole < math.log(16) - 0.5
    monkeypatch.setattr(LeftNeighbourCounts, "COMPACT_AT", 100)  # merge the stored pairs several times
    parts = LeftNeighbourCounts(16)
    for start in range(0, 300, 7):
        parts.add(codes[start : start + 7])
    assert parts.pairs == 300 * 8
    assert parts.conditional_entropy() == pytest.approx(whole, rel=1e-12)


def test_check_reports_both_entropies_per_level(dataset, trained_tokenizer):
    from ncm_train.data import open_windows
    from ncm_train.generator_trainer import load_frozen_tokenizer
    from ncm_train.upstream import encode_codes

    data = OmegaConf.create(dataset["data"])
    result = run_check(trained_tokenizer["export_dir"], data, device="cpu", max_windows=40)
    tokenizer = result["tokenizer"]
    entropy, given_left = tokenizer["code_entropy_by_level"], tokenizer["code_entropy_given_left_by_level"]
    assert len(entropy) == len(given_left) == len(LEVELS)
    assert given_left[0] is None and LEVELS[0] == 1, "the first level has one code: no left neighbour"
    # both are entropies of one code: between 0 and log(codebook size). The conditional one is not bounded by
    # the plain one here: it covers positions 2..L of a window, the plain one all positions
    assert all(0.0 <= value <= math.log(CODEBOOK) + 1e-9 for value in (*entropy, *given_left[1:]))
    # the plain entropy is the one behind the perplexity row
    for plain, perplexity in zip(entropy, tokenizer["perplexity_by_level"], strict=True):
        assert math.exp(plain) / CODEBOOK == pytest.approx(perplexity, rel=1e-9)
    # the same numbers from the codes of the same windows, counted directly
    import torch

    vqvae, _, _ = load_frozen_tokenizer(trained_tokenizer["path"], torch.device("cpu"))
    windows = np.concatenate(list(open_windows(data, "valid", 16).in_order(16, 40)))
    codes = encode_codes(vqvae, torch.from_numpy(windows)).numpy()
    offset = 0
    for level, length in enumerate(LEVELS):
        part = codes[:, offset : offset + length]
        assert entropy_of_counts(np.bincount(part.reshape(-1), minlength=CODEBOOK)) == pytest.approx(entropy[level])
        direct = entropy_given_left(part, CODEBOOK)
        assert direct == given_left[level] if direct is None else direct == pytest.approx(given_left[level])
        offset += length

    report = format_report(result).splitlines()
    rows = {line[:44].strip(): line[44:] for line in report if line.startswith("  ")}
    assert rows["code entropy (nats)"].split() == [f"{value:.3f}" for value in entropy]
    assert rows["code entropy given left neighbour (nats)"].split() == \
        ["-", *(f"{value:.3f}" for value in given_left[1:])]
    assert "accuracy, levels 1..k decoded (%)" in rows, "the existing row stays"
    assert any("biased low on few windows" in line for line in report)


def test_the_trainers_evaluation_does_not_count_pairs(dataset, trained_tokenizer):
    """The tokenizer trainer's evaluation is as it was: no entropy keys unless a caller asks for them."""
    import torch

    from ncm_train.data import open_windows
    from ncm_train.evaluation import tokenizer_metrics
    from ncm_train.generator_trainer import load_frozen_tokenizer

    vqvae, _, _ = load_frozen_tokenizer(trained_tokenizer["path"], torch.device("cpu"))
    windows = open_windows(OmegaConf.create(dataset["data"]), "valid", 16)
    plain = tokenizer_metrics(vqvae, windows.in_order(16, 32))
    asked = tokenizer_metrics(vqvae, windows.in_order(16, 32), code_entropy=True)
    assert set(asked) - set(plain) == {"code_entropy_by_level", "code_entropy_given_left_by_level"}
    assert all(asked[key] == value for key, value in plain.items())
