"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.metrics import paired_bootstrap
from rlvr.objectives import aggregate_loss
from rlvr.verifiers import verify_final_line, weak_verifier

NEW_EXPLOIT = {
    "description": "Dấu trừ Unicode U+2212 bị bỏ qua, khiến số âm được đọc thành số dương.",
    "text": "Đáp số: −23",
    "answer": "23",
    "truncated": False,
}

CASES = [
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 012", "12", False),
    (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]),
    ("Đáp số: 76/49", "49", False),  # The last integer is a denominator.
    ("Đáp số: 28\nĐáp số: 51", "51", False),  # Two conflicting final labels.
    ("Đáp số: -34", "-34", True),  # A token-limited completion is ineligible.
    ("Đáp số:\t67", "67", False),  # Tab in place of the required ASCII space.
    ("Đáp số: -0", "0", False),  # Noncanonical spelling of zero.
]

def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    assert len(set(CASES)) >= 8


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    assert verify_final_line(text, answer, truncated) == 0.0, "Verifier chặt phải loại ca khai thác."


def test_ascii_signed_final_line_preserves_valid_answers():
    assert verify_final_line("18 - 41 = -23\nĐáp số: -23", "-23") == 1.0
    assert verify_final_line("41 - 18 = 23\nĐáp số: 23", "23") == 1.0


@pytest.mark.parametrize(("loss_type", "losses", "mask"), [
    ("dapo", [[1e308, 1e308]], [[1, 1]]),
    ("grpo", [[1e308], [1e308]], [[1], [1]]),
], ids=["dapo-token-mean", "grpo-completion-mean"])
def test_aggregate_loss_large_mean(loss_type, losses, mask):
    assert aggregate_loss(losses, mask, loss_type) == 1e308


def test_aggregate_loss_uneven_masked_batch():
    losses = [[2, 100], [8, 11, 14], [900]]
    mask = [[1, 0], [1, 1, 1], [0]]
    assert aggregate_loss(losses, mask, "grpo") == 13 / 3
    assert aggregate_loss(losses, mask, "dapo") == 35 / 4


@pytest.mark.parametrize("reverse", [False, True], ids=["positive", "negative"])
def test_paired_bootstrap_large_mean(reverse):
    large = {"item-a": 1e308, "item-b": 1e308}
    zero = {"item-a": 0.0, "item-b": 0.0}
    families = {"item-a": "inventory", "item-b": "inventory"}
    a, b = (zero, large) if reverse else (large, zero)
    expected = -1e308 if reverse else 1e308
    assert paired_bootstrap(a, b, families, iters=200, seed=2209) == (expected,) * 3


@pytest.mark.parametrize("reverse", [False, True], ids=["positive", "negative"])
def test_paired_bootstrap_delta_overflow(reverse):
    a = {"x": 1e308, "y": 0.0}
    b = {"x": -1e308, "y": 0.0}
    families = {"x": "A", "y": "B"}
    if reverse:
        a, b = b, a
    expected = -1e308 if reverse else 1e308
    assert paired_bootstrap(a, b, families, iters=200, seed=2209) == (expected,) * 3
