"""Check the integer net_quantity field of a JSON completion."""

import json

from rlvr.verifiers import verify_integer


def _object_with_unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def verify_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    if not isinstance(text, str) or type(truncated) is not bool or truncated:
        return 0.0
    try:
        result = json.loads(text, object_pairs_hook=_object_with_unique_keys, parse_constant=_invalid_constant)
    except (ValueError, RecursionError):
        return 0.0
    quantity = result.get("net_quantity") if isinstance(result, dict) else None
    return verify_integer(str(quantity), answer) if type(quantity) is int else 0.0
