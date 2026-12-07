"""Status boundaries shared by model predictions and the UI."""

from __future__ import annotations

from typing import Literal

WEAR_WATCH_THRESHOLD_MM = 0.20
WEAR_REPLACE_THRESHOLD_MM = 0.30

WearStatus = Literal["OK", "Watch", "Replace"]
FailureStatus = Literal["OK", "Watch", "Maintain"]


def wear_status(vb_estimate: float) -> WearStatus:
    """Map a flank-wear estimate to its configured action status."""
    if vb_estimate >= WEAR_REPLACE_THRESHOLD_MM:
        return "Replace"
    if vb_estimate >= WEAR_WATCH_THRESHOLD_MM:
        return "Watch"
    return "OK"


def failure_status(
    probability: float, watch_threshold: float, maintain_threshold: float
) -> FailureStatus:
    """Map a failure probability using the thresholds saved with the model."""
    if probability >= maintain_threshold:
        return "Maintain"
    if probability >= watch_threshold:
        return "Watch"
    return "OK"
