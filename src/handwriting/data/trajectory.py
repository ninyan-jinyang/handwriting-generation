"""Trajectory files (JSON): what hw_generate writes and hw_render / hw_animate read.

strokes[i] = {"points": [[x, y, t_ms], ...], "pressure": [...]|null, "line": k}
x,y: cap-height units, y down. t_ms: absolute replay time. `timing` records where times came from.
"""
import json

import numpy as np

from .preprocessing import stroke_slices

FORMAT = "hw-trajectory-1"


def from_record(r, default_gap_ms=150.0):
    strokes, now, observed = [], 0.0, True
    for i, s in enumerate(stroke_slices(r["stroke_end"])):
        gap = 0.0
        if i:
            gap = float(r["gap_ms"][i])
            if not np.isfinite(gap):
                gap, observed = default_gap_ms, False
        t = now + gap + r["t_ms"][s]
        now = float(t[-1])
        p = r["pressure"][s]
        strokes.append({"points": np.column_stack([r["points"][s], t]).round(5).tolist(),
                        "pressure": None if not np.isfinite(p).all() else p.round(5).tolist(), "line": 0})
    return {"format": FORMAT, "text": r["text"], "strokes": strokes,
            "timing": {"within_stroke": r["meta"]["time"], "pen_up": "observed" if observed else
                       f"default {default_gap_ms} ms (not recorded)"}}


def save(path, traj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(traj, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def load(path):
    if not path.is_file():
        raise SystemExit(f"Trajectory file not found: {path}")
    traj = json.loads(path.read_text(encoding="utf-8"))
    if traj.get("format") != FORMAT:
        raise SystemExit(f"{path} is not a {FORMAT} file")
    return traj
