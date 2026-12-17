"""Tiny fake data in the real formats (squiggles, not handwriting). Used only by tests."""
import json
import pickle

import numpy as np

TEXTS = ["ab cd", "hello", "dig it", "Ab 12"]


def brush_sample(text, seed):
    rng = np.random.default_rng(seed)
    pts, rows, x = [], [], 10.0
    for i, c in enumerate(text):
        if c == " ":
            x += 20
            continue
        n = 8
        a = np.linspace(0, 2 * np.pi, n)
        h = 40 if c.isupper() or c in "bdhlt12" else 25
        stroke = np.column_stack([x + 7 * (1 + np.cos(a)), 100 - h / 2 * (1 + np.sin(a)) + rng.normal(0, .5, n),
                                  np.zeros(n)])
        stroke[-1, 2] = 1
        pts.append(stroke)
        rows += [i] * n
        x += 18
    return [text, np.concatenate(pts), np.eye(len(text))[rows]]


def write_brush(root, writers=4, per_writer=4):
    for w in range(writers):
        d = root / str(w)
        d.mkdir(parents=True, exist_ok=True)
        for k in range(per_writer):
            with open(d / f"d{k}", "wb") as f:
                pickle.dump(brush_sample(TEXTS[k % len(TEXTS)], 10 * w + k), f, protocol=4)
        (d / "d0_resample20").write_bytes(b"must be ignored")


def point(x, y, t, pressure=0.5):
    return {"x": x, "y": y, "t_ms": t, "pressure": pressure, "tilt_x": None, "tilt_y": None, "twist": 0,
            "altitude": None, "azimuth": None}


def personal_doc(chars="Aabc1i"):
    samples = []
    for i, c in enumerate(chars):
        first = [point(-0.02, 0.8, 0, None), point(0.4, 0.3, 24), point(0.6, 0.8, 55)]
        second = [point(0.45, 0.15, 255)]       # a dot: single-point stroke
        samples.append({"sample_index": i, "sample_number": i + 1, "writer_id": "Test", "language": "English",
                        "character": c, "unicode": f"U+{ord(c):04X}", "recorded_at": "2026-01-01T00:00:00Z",
                        "duration_ms": 255, "user_agent": "test",
                        "canvas": {"width_css_px": 296, "height_css_px": 300, "device_pixel_ratio": 2},
                        "strokes": [{"stroke_id": 0, "pointer_type": "pen", "points": first},
                                    {"stroke_id": 1, "pointer_type": "pen", "points": second}]})
    return {"format_version": "1.0", "exported_at": "2026-01-01T00:00:00Z", "coordinate_system": "test",
            "sample_count": len(samples), "samples": samples}


def write_personal(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(personal_doc()), encoding="utf-8")


def replayed_stroke(groups=6, per_group=4, tail_dup=True):
    """The artefact seen in real exports: each group of coalesced events is written twice in a row."""
    pts, t = [point(0.3, 0.8, 0, 0.1)], 0.0
    for g in range(groups):
        block = []
        for k in range(per_group):
            t += 4.17
            block.append(point(0.3 + 0.01 * len(block) + 0.05 * g, 0.8 - 0.02 * g - 0.003 * k, round(t),
                               0.1 + 0.05 * g))
        pts += block + [dict(b) for b in block]       # exact copy, bit for bit
    if tail_dup:
        pts.append(dict(pts[-1]))                      # pointerup repeating the last move event
    return pts
