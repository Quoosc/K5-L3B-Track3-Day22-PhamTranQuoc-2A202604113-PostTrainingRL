import pytest

from submission.stretch.json_verifier import verify_net_quantity


@pytest.mark.parametrize(("text", "answer"), [
    ('{"net_quantity": -23}', "-23"),
    ('{"net_quantity": 0, "note": "kiểm kho"}', "0"),
])
def test_accepts_exact_integer(text, answer):
    assert verify_net_quantity(text, answer) == 1.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 2, "net_quantity": 1}',
    '{"net_quantity": 1, "data": {"x": 1, "x": 2}}',
    '{"net_quantity": true}',
    '{"net_quantity": 2}',
    '{"net_quantity": "1"}',
    '{"net_quantity": 1.0}',
    '{"net_quantity": 1,}',
    '{"net_quantity": 1, "data": NaN}',
    '[{"net_quantity": 1}]',
])
def test_rejects_invalid_completion(text):
    assert verify_net_quantity(text, "1") == 0.0


def test_rejects_truncated_completion():
    assert verify_net_quantity('{"net_quantity": 1}', "1", truncated=True) == 0.0
