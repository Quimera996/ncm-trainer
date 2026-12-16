import math

import pytest

from ncm_train.schedule import learning_rate

PAPER = dict(peak=5e-4, floor=5e-5, warmup_steps=1000, max_steps=30000)


def test_warmup_rises_linearly_to_the_peak():
    assert learning_rate(0, **PAPER) == pytest.approx(5e-4 / 1000)
    assert learning_rate(499, **PAPER) == pytest.approx(5e-4 * 0.5)
    assert learning_rate(999, **PAPER) == pytest.approx(5e-4)


def test_cosine_falls_from_the_peak_to_the_floor():
    assert learning_rate(1000, **PAPER) == pytest.approx(5e-4)
    halfway = 1000 + (30000 - 1 - 1000) // 2
    assert learning_rate(halfway, **PAPER) == pytest.approx((5e-4 + 5e-5) / 2, rel=1e-3)
    assert learning_rate(29999, **PAPER) == pytest.approx(5e-5)
    rates = [learning_rate(step, **PAPER) for step in range(1000, 30000)]
    assert all(a >= b for a, b in zip(rates, rates[1:], strict=False))
    quarter = 1000 + (30000 - 1 - 1000) / 4
    expected = 5e-5 + 0.5 * (5e-4 - 5e-5) * (1 + math.cos(math.pi / 4))
    assert learning_rate(round(quarter), **PAPER) == pytest.approx(expected, rel=1e-3)


def test_other_shapes():
    assert learning_rate(20000, shape="constant", **PAPER) == pytest.approx(5e-4)
    halfway = 1000 + (30000 - 1 - 1000) // 2
    assert learning_rate(halfway, shape="linear", **PAPER) == pytest.approx((5e-4 + 5e-5) / 2, rel=1e-3)
    assert learning_rate(29999, shape="linear", **PAPER) == pytest.approx(5e-5)
    with pytest.raises(ValueError, match="lr.shape"):
        learning_rate(0, shape="step", **PAPER)


def test_the_tokenizer_default_holds_the_peak_after_warmup():
    constant = dict(PAPER, shape="constant")
    assert learning_rate(999, **constant) == pytest.approx(5e-4)
    assert all(learning_rate(step, **constant) == pytest.approx(5e-4) for step in (1000, 15000, 29999))
    total = sum(learning_rate(step, **constant) for step in range(30000))
    assert total == pytest.approx(14.75, abs=0.01)  # the sum the released tokenizer's untouched rows point to
    assert sum(learning_rate(step, **PAPER) for step in range(30000)) == pytest.approx(8.23, abs=0.01)
