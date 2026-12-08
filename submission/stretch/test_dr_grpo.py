import pytest

from rlvr.objectives import aggregate_loss
from submission.stretch.dr_grpo import dr_grpo_loss


def test_fixed_denominator_matches_manual_example():
    losses = [[-1], [1, 1, 1, 9]]
    mask = [[1], [1, 1, 1, 0]]
    assert aggregate_loss(losses, mask, "grpo") == 0.0
    assert aggregate_loss(losses, mask, "dapo") == 0.5
    assert dr_grpo_loss(losses, mask, max_len=4) == 0.25
    assert dr_grpo_loss(losses, mask, max_len=8) == 0.125


def test_empty_and_masked_batches():
    assert dr_grpo_loss([], [], 4) == 0.0
    assert dr_grpo_loss([[10], []], [[0], []], 4) == 0.0


def test_rejects_width_above_declared_cap():
    with pytest.raises(ValueError):
        dr_grpo_loss([[1, 2]], [[1, 0]], 1)
