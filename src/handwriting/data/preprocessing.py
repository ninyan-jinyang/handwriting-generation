"""Common internal representation, writer normalisation and resampling.

A *record* is one handwriting sample:
  writer, sample_id, text, meta
  points     (N,2) float32  normalised: baseline y=0, y down, 1 unit = writer's cap height
  stroke_end (N,)  uint8    1 = last point of a stroke (NOT end of the text)
  char       (N,)  int32    index into `text`
  t_ms       (N,)  float32  time since the start of the point's own stroke
  pressure   (N,)  float32  NaN = not recorded
  gap_ms     (S,)  float32  pen-up time before each stroke; NaN = unknown
  raw        (R,K) float64  untouched source values (column names in meta["raw_columns"])
"""
import numpy as np

DESCENDERS = set("gjpqyQJ,;")
TALL = set("ABCDEFGHIKLMNOPRSTUVWXYZ0123456789bdfhklt")   # reach cap height, no descender
SITS = TALL | set("acemnorsuvwxz.!?:")                     # bottom rests on the baseline


def stroke_slices(stroke_end):
    ends = np.flatnonzero(stroke_end) + 1
    starts = np.concatenate([[0], ends[:-1]])
    return [slice(int(a), int(b)) for a, b in zip(starts, ends)]


def glyph_boxes(xy, char, text):
    """Yield (character, ymin, ymax) for every character that owns points."""
    for i, c in enumerate(text):
        m = char == i
        if m.any():
            yield c, float(xy[m, 1].min()), float(xy[m, 1].max())


def writer_stats(items):
    """items: list of (xy_in_source_units, char, text) for ONE writer -> (unit, median_baseline)."""
    heights, bottoms, all_h = [], [], []
    for xy, char, text in items:
        all_h.append(float(np.ptp(xy[:, 1])))
        for c, top, bot in glyph_boxes(xy, char, text):
            if c in TALL:
                heights.append(bot - top)
            if c in SITS:
                bottoms.append(bot)
    unit = float(np.median(heights)) if heights else float(np.median(all_h))
    base = float(np.median(bottoms)) if bottoms else float(np.median([x[0][:, 1].max() for x in items]))
    return max(unit, 1e-6), base


def sample_baseline(xy, char, text, fallback):
    b = [bot for c, _, bot in glyph_boxes(xy, char, text) if c in SITS]
    return float(np.median(b)) if b else fallback


def resample_stroke(t, cols, step_ms):
    """Linear interpolation of one stroke onto a uniform grid, ending exactly at its last sample.
    cols (n,K); NaN stays NaN."""
    t = np.asarray(t, np.float64) - t[0]
    keep = np.concatenate([[True], np.diff(t) > 0])
    t, cols = t[keep], cols[keep]
    # Uniform grid, plus the stroke's true final sample, so no motion at the end of a stroke is cut off.
    # The last step is therefore between 0 and step_ms long (BRUSH-style exact spacing otherwise).
    grid = np.append(np.arange(0.0, t[-1], step_ms), t[-1])
    out = np.stack([np.interp(grid, t, cols[:, k]) for k in range(cols.shape[1])], 1)
    return grid, out
