"""Timing is kept outside the geometry model.

Within a stroke, one predicted point = one 10 ms step (speed is implied by geometry, as learned from
the resampled data). Pen-up durations cannot be learned from BRUSH (not recorded), so they come from
the reference writer's observed gaps when available. Replace this class to plug in a learned model.
"""
import numpy as np


class GapModel:
    def __init__(self, references=(), default_ms=150.0):
        gaps = [float(g) for r in references for g in r["gap_ms"] if np.isfinite(g)]
        self.gap_ms = float(np.median(gaps)) if gaps else float(default_ms)
        self.provenance = (f"median of {len(gaps)} observed reference gaps" if gaps
                           else "fixed default (no observed gaps)")

    def __call__(self, jump_xy):
        return self.gap_ms
