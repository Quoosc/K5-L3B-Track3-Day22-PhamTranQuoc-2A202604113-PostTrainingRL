"""Fixed-denominator aggregation for the Dr. GRPO loss."""

from rlvr.objectives import aggregate_loss


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Divide the sum of unmasked token losses by batch size times max_len."""
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len must be a positive integer")
    token_mean = aggregate_loss(per_token, mask, "dapo")
    if any(len(row) > max_len for row in per_token):
        raise ValueError("Completion is wider than max_len")
    if not per_token:
        return 0.0
    active_tokens = sum(sum(row) for row in mask)
    return token_mean * active_tokens / (len(per_token) * max_len)
