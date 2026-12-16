import pytest
import torch
import torch.nn.functional as F

from ncm_train.losses import generator_loss, level_weights, per_level_mean, position_weights, tokenizer_loss

PREDICTED = [8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128]


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0, 1.5])
def test_weights_of_all_positions_sum_to_one(alpha):
    weights = level_weights(PREDICTED, alpha)
    assert sum(w * n for w, n in zip(weights, PREDICTED, strict=True)) == pytest.approx(1.0)
    assert position_weights(PREDICTED, alpha).sum().item() == pytest.approx(1.0, abs=1e-5)
    assert position_weights(PREDICTED, alpha).shape == (sum(PREDICTED),)


def test_alpha_zero_weights_positions_equally_and_alpha_one_weights_levels_equally():
    assert level_weights(PREDICTED, 0.0) == pytest.approx([1 / sum(PREDICTED)] * len(PREDICTED))
    per_level = [w * n for w, n in zip(level_weights(PREDICTED, 1.0), PREDICTED, strict=True)]
    assert per_level == pytest.approx([1 / len(PREDICTED)] * len(PREDICTED))
    coarse_share = [level_weights(PREDICTED, a)[0] * PREDICTED[0] for a in (0.0, 1.0, 1.5)]
    assert coarse_share[0] < coarse_share[1] < coarse_share[2]


def test_generator_loss_matches_the_formula():
    torch.manual_seed(0)
    lengths = [2, 3, 5]
    logits = torch.randn(4, sum(lengths), 7)
    targets = torch.randint(0, 7, (4, sum(lengths)))
    plain, per_position = generator_loss(logits, targets, position_weights(lengths, 0.0))
    assert plain.item() == pytest.approx(F.cross_entropy(logits.reshape(-1, 7), targets.reshape(-1)).item(), rel=1e-5)
    level_means = per_level_mean(per_position, lengths)
    by_level, _ = generator_loss(logits, targets, position_weights(lengths, 1.0))
    assert by_level.item() == pytest.approx(sum(level_means) / 3, rel=1e-5)
    assert per_position.shape == (sum(lengths),) and not per_position.requires_grad


def test_tokenizer_loss_is_cross_entropy_plus_the_quantizer_loss():
    torch.manual_seed(0)
    logits = torch.randn(3, 5, 11, requires_grad=True)
    tokens = torch.randint(0, 11, (3, 5))
    total, cross_entropy = tokenizer_loss(logits, tokens, torch.tensor(0.25))
    expected = F.cross_entropy(logits.reshape(-1, 11), tokens.reshape(-1)).item()
    assert cross_entropy.item() == pytest.approx(expected, rel=1e-6)
    assert total.item() == pytest.approx(expected + 0.25, rel=1e-6)
    assert total.requires_grad


def test_pad_positions_are_no_reconstruction_targets():
    torch.manual_seed(0)
    logits = torch.randn(3, 5, 11, requires_grad=True)
    tokens = torch.randint(2, 11, (3, 5))
    tokens[0, 3:] = 1  # the pad token
    tokens[2, 1:] = 1
    text = tokens != 1
    total, cross_entropy = tokenizer_loss(logits, tokens, torch.tensor(0.25), ignore_token_id=1)
    expected = F.cross_entropy(logits[text], tokens[text]).item()  # mean over the text positions only
    assert cross_entropy.item() == pytest.approx(expected, rel=1e-6)
    assert total.item() == pytest.approx(expected + 0.25, rel=1e-6)
    total.backward()
    assert float(logits.grad[~text].abs().max()) == 0, "no gradient reaches the predictions at pad positions"
    assert float(logits.grad[text].abs().max()) > 0
    counted_all, _ = tokenizer_loss(logits, tokens, torch.tensor(0.25))
    assert counted_all.item() != pytest.approx(total.item(), rel=1e-3), "without the id every position counts"
