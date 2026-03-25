from __future__ import annotations

import math


def final_position_logit_diff(logits, positive_token_id: int, negative_token_id: int) -> float:
    """Logit difference on the final position."""
    last_logits = logits[0, -1]
    return (last_logits[positive_token_id] - last_logits[negative_token_id]).item()


def normalized_recovery(clean_score: float, corrupt_score: float, patched_score: float) -> float:
    """
    Returns how much of the clean behaviour was recovered by the intervention.

    0.0  -> no recovery
    1.0  -> full recovery to clean behaviour
    >1.0 -> over-recovery
    <0.0 -> intervention made things worse than the corrupted baseline
    """
    denom = clean_score - corrupt_score
    if math.isclose(denom, 0.0, abs_tol=1e-8):
        return float("nan")
    return (patched_score - corrupt_score) / denom
