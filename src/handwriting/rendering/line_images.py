"""Fixed-frame line images (baseline row and unit fixed) for the offline branch."""
import numpy as np
from PIL import Image

from ..data.preprocessing import stroke_slices
from .conventional_renderer import BRUSHES, Canvas, dabs

MARGIN = 8


def rasterize_record(r, oc):
    """-> uint8 (H,W), 255 = ink, or None when the line is wider than max_width."""
    px, H = oc["unit_px"], oc["height"]
    xs = (r["points"][:, 0] - r["points"][:, 0].min()) * px + MARGIN
    width = (int(np.ceil(xs.max())) + MARGIN + 3) // 4 * 4
    if width > oc["max_width"]:
        return None
    brush = BRUSHES[oc["tool"]]
    canvas = Canvas(width, H, brush, color=(0, 0, 0))
    ys = r["points"][:, 1] * px + oc["baseline_row"]
    for s in stroke_slices(r["stroke_end"]):
        p = np.nan_to_num(r["pressure"][s], nan=0.5)
        for x, y, _, rad, flow in dabs(np.column_stack([xs[s], ys[s], r["t_ms"][s], p]), brush, px):
            canvas.dab(x, y, rad, flow)
        canvas.commit()
    return 255 - np.asarray(canvas.image().convert("L"))


def char_widths(r, oc, image_width):
    """Pixel span per character from the alignment (spaces get the gap to the next character)."""
    n = len(r["text"])
    start = np.full(n, np.nan)
    xs = (r["points"][:, 0] - r["points"][:, 0].min()) * oc["unit_px"] + MARGIN
    for i in range(n):
        m = r["char"] == i
        if m.any():
            start[i] = xs[m].min()
    known = np.flatnonzero(np.isfinite(start))
    start = np.interp(np.arange(n), known, start[known])
    start = np.maximum.accumulate(start)
    start[0] = 0
    edges = np.append(start, image_width)
    return np.maximum(np.diff(edges), 1).astype(np.float32)


def load_reference_image(path, height):
    """A photo/scan of dark ink on light paper -> uint8 (H,W), 255 = ink."""
    im = Image.open(path).convert("L")
    w = max(4, round(im.width * height / im.height))
    a = 255 - np.asarray(im.resize((w, height), Image.LANCZOS), np.float32)
    a = np.clip(a - np.median(a), 0, None)
    return (a * (255 / max(a.max(), 1))).astype(np.uint8)
