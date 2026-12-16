import pytest
import torch

from ncm_train.corruption import corrupt_codes, corruption_rates

LEVELS = [1, 4, 8, 16]
SIZES = [16, 32, 64, 128]


def test_rates_are_a_line_with_the_default_mean_of_one_half():
    rates = corruption_rates(11, 0.8, 0.2)
    assert len(rates) == 11
    assert rates[0] == pytest.approx(0.8) and rates[-1] == pytest.approx(0.2)
    assert sum(rates) / len(rates) == pytest.approx(0.5)
    steps = [a - b for a, b in zip(rates, rates[1:], strict=False)]
    assert all(step == pytest.approx(0.06) for step in steps)
    assert corruption_rates(1, 0.8, 0.2) == [0.8]
    with pytest.raises(ValueError, match="corruption.start"):
        corruption_rates(3, 1.2, 0.2)


def test_each_level_is_replaced_at_its_own_rate_and_targets_stay_untouched():
    batch = 4000
    codes = torch.full((batch, sum(LEVELS)), 5)
    original = codes.clone()
    rates = [0.8, 0.5, 0.2]
    corrupted = corrupt_codes(codes, LEVELS, SIZES, rates, torch.Generator().manual_seed(0))
    assert torch.equal(codes, original), "the clean codes are the labels and must not change"
    offset = 0
    for length, size, rate in zip(LEVELS[:-1], SIZES[:-1], rates, strict=True):
        block = corrupted[:, offset : offset + length]
        assert int(block.min()) >= 0 and int(block.max()) < size
        changed = (block != 5).float().mean().item()
        # a replacement is drawn from the whole codebook, so it equals the old code once in `size`
        assert changed == pytest.approx(rate * (1 - 1 / size), abs=0.03)
        offset += length
    assert torch.equal(corrupted[:, offset:], original[:, offset:]), "the finest level is never an input"


def test_replacements_cover_the_codebook_uniformly():
    codes = torch.zeros((20000, sum(LEVELS)), dtype=torch.long)
    corrupted = corrupt_codes(codes, LEVELS, SIZES, [1.0, 1.0, 1.0], torch.Generator().manual_seed(1))
    first = torch.bincount(corrupted[:, 0], minlength=SIZES[0]).float() / 20000
    assert first.min() > 0.5 / SIZES[0] and first.max() < 1.5 / SIZES[0]


def test_zero_rates_change_nothing_and_the_generator_decides_the_result():
    codes = torch.randint(0, 16, (64, sum(LEVELS)))
    same = corrupt_codes(codes, LEVELS, SIZES, [0.0, 0.0, 0.0], torch.Generator().manual_seed(0))
    assert torch.equal(same, codes)
    one = corrupt_codes(codes, LEVELS, SIZES, [0.8, 0.5, 0.2], torch.Generator().manual_seed(3))
    two = corrupt_codes(codes, LEVELS, SIZES, [0.8, 0.5, 0.2], torch.Generator().manual_seed(3))
    other = corrupt_codes(codes, LEVELS, SIZES, [0.8, 0.5, 0.2], torch.Generator().manual_seed(4))
    assert torch.equal(one, two) and not torch.equal(one, other)
    with pytest.raises(ValueError, match="one per conditioning level"):
        corrupt_codes(codes, LEVELS, SIZES, [0.5, 0.5], torch.Generator())
