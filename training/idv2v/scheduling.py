"""Pure epoch/gradient-accumulation arithmetic shared by trainer and CPU checks."""

from __future__ import annotations
import math


def epoch_steps(per_rank_windows, accumulation):
    if min(per_rank_windows, accumulation) < 1:
        raise ValueError("Window count and accumulation must be positive")
    return math.ceil(per_rank_windows / accumulation)


def accumulation_plan(processed, remaining_windows, accumulation):
    if accumulation < 1 or not 0 <= processed < remaining_windows:
        raise ValueError("Invalid accumulation position")
    size = min(
        accumulation, remaining_windows - (processed // accumulation) * accumulation
    )
    synchronizing = (
        processed + 1
    ) % accumulation == 0 or processed + 1 == remaining_windows
    return size, synchronizing
