"""Drawing-app style brush engine: smoothed path, spaced dabs, per-stroke opacity, pressure dynamics.

Pure NumPy/Pillow. Caps and joins are round (they come from the circular dab). New tools are added by
adding a Brush preset. Canvas draws incrementally, which is what the animation uses.
"""
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Brush:
    width: float = 0.07          # fraction of the cap height
    hardness: float = 0.9        # 1 = crisp edge
    flow: float = 1.0            # ink per dab
    opacity: float = 1.0         # cap for a whole stroke
    spacing: float = 0.12        # dab spacing as a fraction of width
    pressure_size: float = 0.3   # 0 = width ignores pressure
    pressure_opacity: float = 0.0
    grain: float = 0.0           # paper tooth seen by the tool (pencil)


BRUSHES = {
    "pen": Brush(),
    "pencil": Brush(width=0.06, hardness=0.55, flow=0.45, opacity=0.85, spacing=0.15, grain=0.5,
                    pressure_opacity=0.6),
    "marker": Brush(width=0.16, hardness=0.8, opacity=0.75, pressure_size=0.0),
    "brush": Brush(width=0.15, hardness=0.7, pressure_size=0.85, spacing=0.06),
}


def make_brush(tool, width=None, opacity=None, pressure_size=None, pressure_opacity=None):
    if tool not in BRUSHES:
        raise SystemExit(f"Unknown tool {tool!r}; choose from {sorted(BRUSHES)}")
    over = dict(width=width, opacity=opacity, pressure_size=pressure_size, pressure_opacity=pressure_opacity)
    return replace(BRUSHES[tool], **{k: v for k, v in over.items() if v is not None})


def smooth(values, steps=6):
    """Catmull-Rom through the rows of values (n,K): passes through every original point."""
    v = np.asarray(values, np.float64)
    if len(v) < 3:
        return v
    p = np.vstack([2 * v[0] - v[1], v, 2 * v[-1] - v[-2]])
    u = (np.arange(steps) / steps)[:, None]
    out = [0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u ** 2 + (3 * b - 3 * c + d - a) * u ** 3)
           for a, b, c, d in zip(p, p[1:], p[2:], p[3:])]
    return np.vstack(out + [v[-1:]])


def paper_noise(h, w, seed=0):
    return np.random.default_rng(seed).random((h, w)).astype(np.float32)


class Canvas:
    def __init__(self, width, height, brush, color=(20, 20, 30), background=(255, 255, 255), texture=0.0):
        self.brush, self.color = brush, np.array(color, np.float32)
        noise = paper_noise(height, width)
        self.base = np.array(background, np.float32) * (1 - texture * 0.15 * noise[..., None])
        self.grain = 1 - brush.grain * paper_noise(height, width, 1)
        self.stroke = np.zeros((height, width), np.float32)

    def dab(self, x, y, radius, flow):
        r = int(np.ceil(radius + 1))
        x0, x1 = max(0, int(x) - r), min(self.stroke.shape[1], int(x) + r + 1)
        y0, y1 = max(0, int(y) - r), min(self.stroke.shape[0], int(y) + r + 1)
        if x0 >= x1 or y0 >= y1:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(xx + 0.5 - x, yy + 0.5 - y)
        soft = max((1 - self.brush.hardness) * radius, 1.0)      # at least 1 px of antialiasing
        a = np.clip((radius + 0.5 - d) / soft, 0, 1) * flow * self.grain[y0:y1, x0:x1]
        m = self.stroke[y0:y1, x0:x1]
        np.maximum(m, m + (1 - m) * a if self.brush.flow < 1 else a, out=m)

    def commit(self):
        a = (self.stroke * self.brush.opacity)[..., None]
        self.base = self.base * (1 - a) + self.color * a
        self.stroke[:] = 0

    def image(self):
        a = (self.stroke * self.brush.opacity)[..., None]
        return Image.fromarray(np.clip(self.base * (1 - a) + self.color * a + 0.5, 0, 255).astype(np.uint8))


def layout(traj, px=80, margin=24):
    """Map trajectory units to pixels. -> (width, height, strokes of [x_px, y_px, t_ms, pressure])."""
    pts = [np.asarray(s["points"], np.float64) for s in traj["strokes"]]
    every = np.concatenate(pts)
    lo, hi = every[:, :2].min(0), every[:, :2].max(0)
    size = np.ceil((hi - lo) * px + 2 * margin).astype(int)
    if size[0] * size[1] > 60_000_000:
        raise SystemExit(f"Image would be {size[0]}x{size[1]}; lower --px")
    out = []
    for p, s in zip(pts, traj["strokes"]):
        pr = s.get("pressure")
        pr = np.full(len(p), 0.5) if pr is None else np.clip(np.asarray(pr, np.float64), 0, 1)
        out.append(np.column_stack([(p[:, :2] - lo) * px + margin, p[:, 2], pr]))
    return int(size[0]), int(size[1]), out


def dabs(stroke, brush, px):
    """Evenly spaced dabs along the smoothed stroke: rows (x, y, t, radius, flow)."""
    s = smooth(stroke)
    step = max(brush.width * px * brush.spacing, 0.4)
    dist = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(s[:, :2], axis=0).T))])
    at = np.append(np.arange(0, dist[-1], step), dist[-1])
    x, y, t, p = (np.interp(at, dist, s[:, k]) for k in range(4))
    p = np.clip(p, 0, 1)
    radius = 0.5 * brush.width * px * (1 + brush.pressure_size * (2 * p - 1))
    flow = brush.flow * (1 - brush.pressure_opacity * (1 - p))
    return np.column_stack([x, y, t, np.maximum(radius, 0.5), flow])


def render(traj, brush, px=80, **canvas_args):
    w, h, strokes = layout(traj, px)
    canvas = Canvas(w, h, brush, **canvas_args)
    for stroke in strokes:
        for x, y, _, r, f in dabs(stroke, brush, px):
            canvas.dab(x, y, r, f)
        canvas.commit()
    return canvas.image()
