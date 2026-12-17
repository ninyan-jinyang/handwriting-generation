"""Importer for the iPad / Apple Pencil JSON export (format_version 1.0).

Coordinates are never clipped; null sensor values stay NaN (never 0); stroke order is preserved.

Timestamps (verified on Nina_all.json): t_ms is ONE timeline per sample (relative to its first pen-down),
so it must not decrease across strokes either. The real exports contain a recording artefact: groups of
~4 coalesced pen events appear twice in a row, bit-identical in every field, so time jumps back ~13 ms.
`raw` keeps every original row untouched. `raw_keep` marks the rows used for training. A row is dropped only
if it is an exact replay of the block immediately before it, or an exact duplicate of the previous row.
Any other decrease rejects the sample, with the reason logged.
"""
import collections
import json

import numpy as np

from . import preprocessing as pp

SENSORS = ("pressure", "tilt_x", "tilt_y", "twist", "altitude", "azimuth")
RAW_COLUMNS = ["stroke_index", "x", "y", "t_ms", *SENSORS]
IMPORTER_VERSION = 3
WINDOW = 80          # how far back a replayed block may start


def same_row(a, b):
    return np.array_equal(a[1:], b[1:], equal_nan=True)    # every field except the stroke index


def clean_stroke(a, policy):
    """a: (n, K) raw rows of one stroke. Returns (keep mask, info). Never modifies a."""
    n, keep, info = len(a), [], {"replayed_points": 0, "replay_blocks": 0, "equal_t_dropped": 0,
                                 "equal_t_ambiguous": 0}
    i = 0
    while i < n:
        if keep and a[i, 3] < a[keep[-1], 3]:
            if policy == "strict":
                raise ValueError("timestamps go backwards")
            start = next((j for j in range(max(0, len(keep) - WINDOW), len(keep))
                          if same_row(a[keep[j]], a[i])), None)
            m = 0
            if start is not None:
                while start + m < len(keep) and i + m < n and same_row(a[keep[start + m]], a[i + m]):
                    m += 1
            if start is None or not (start + m == len(keep) or i + m == n):
                raise ValueError(f"timestamps go backwards ({a[keep[-1], 3]:.0f} -> {a[i, 3]:.0f} ms) "
                                 "and the points are not an exact replay of earlier points")
            info["replayed_points"] += m
            info["replay_blocks"] += 1
            i += m
            continue
        keep.append(i)
        i += 1
    kept, out = [], []
    for k in keep:                      # equal timestamps: allowed, but training needs distinct times
        if kept and a[k, 3] == a[kept[-1], 3]:
            info["equal_t_dropped"] += 1
            info["equal_t_ambiguous"] += not same_row(a[k], a[kept[-1]])
            continue
        kept.append(k)
    mask = np.zeros(n, bool)
    mask[kept] = True
    if (np.diff(a[mask, 3]) <= 0).any():
        raise ValueError("timestamps are not increasing after duplicate handling")
    return mask, info


def parse_sample(s, policy="replay_dedup"):
    for key in ("sample_index", "writer_id", "character", "strokes", "canvas"):
        if key not in s:
            raise ValueError(f"missing field {key!r}")
    text = s["character"]
    if not isinstance(text, str) or len(text) != 1:
        raise ValueError(f"'character' must be a single character, got {text!r}")
    if not s["strokes"]:
        raise ValueError("no strokes")
    w, h = float(s["canvas"]["width_css_px"]), float(s["canvas"]["height_css_px"])
    if not (w > 0 and h > 0):
        raise ValueError("canvas size must be positive")
    strokes, keeps, total, last_t = [], [], collections.Counter(), -np.inf
    for i, st in enumerate(s["strokes"]):
        pts = st.get("points") or []
        if not pts:
            raise ValueError(f"stroke {i} has no points")
        a = np.full((len(pts), len(RAW_COLUMNS)), np.nan)
        a[:, 0] = i
        for j, p in enumerate(pts):
            for k, name in enumerate(RAW_COLUMNS[1:], 1):
                v = p.get(name)
                if v is not None:
                    a[j, k] = float(v)
        if not np.isfinite(a[:, 1:4]).all():
            raise ValueError(f"stroke {i}: x, y and t_ms must be finite numbers")
        try:
            keep, info = clean_stroke(a, policy)
        except ValueError as e:
            raise ValueError(f"stroke {i}: {e}") from None
        total.update(info)
        if a[keep][0, 3] < last_t:
            raise ValueError(f"stroke {i} starts before the previous stroke ended (t_ms is one timeline per sample)")
        last_t = a[keep][-1, 3]
        strokes.append(a)
        keeps.append(keep)
    first, dur = strokes[0][keeps[0]][0, 3], s.get("duration_ms")
    total["first_t_nonzero"] = int(first != 0)
    total["duration_mismatch"] = int(dur is not None and abs(float(dur) - last_t) > 1)
    return text, strokes, (w, h), keeps, dict(total)


def load_file(path, rejected, warnings, policy="replay_dedup"):
    """Returns parsed (sample_dict, text, strokes, canvas) tuples."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        samples = doc["samples"]
    except (ValueError, KeyError, TypeError) as e:
        rejected.append({"file": path.name, "reason": f"unreadable export: {e!r}"})
        return []
    if doc.get("format_version") != "1.0":
        warnings.append(f"{path.name}: format_version {doc.get('format_version')!r} (expected '1.0')")
    if doc.get("sample_count") != len(samples):
        warnings.append(f"{path.name}: sample_count={doc.get('sample_count')} but {len(samples)} samples present")
    out = []
    for n, s in enumerate(samples):
        try:
            out.append((s, *parse_sample(s, policy)))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            rejected.append({"file": f"{path.name}#{n}", "reason": str(e)})
    return out


def build_records(parsed, cfg, source_name):
    """parsed: output of load_file (may mix writers). Normalisation is per writer."""
    by_writer = {}
    for item in parsed:
        by_writer.setdefault(item[0]["writer_id"], []).append(item)
    records = []
    for writer, items in by_writer.items():
        # canvas CSS pixels restore the aspect ratio of the normalised coordinates
        px = [[s[:, 1:3] * np.array(canvas) for s in strokes] for _, _, strokes, canvas, _, _ in items]
        stats = [(np.concatenate(p), np.zeros(sum(map(len, p)), int), it[1]) for p, it in zip(px, items)]
        unit, writer_base = pp.writer_stats(stats)
        for strokes_px, (s, text, strokes, canvas, keeps, anomalies), (xy_all, char_all, _) in zip(px, items, stats):
            base = writer_base
            if cfg["personal_baseline"] == "per_sample":
                base = pp.sample_baseline(xy_all, char_all, text, writer_base)
            x0 = float(xy_all[:, 0].min())
            pts, ts, prs, ends, gaps = [], [], [], [], []
            prev_end = None
            for xy, raw, keep in zip(strokes_px, strokes, keeps):
                # training view = kept rows only; `raw` below still holds every original row
                cols = np.column_stack([(xy[keep] - [x0, base]) / unit, raw[keep, 4]])
                grid, res = pp.resample_stroke(raw[keep, 3], cols, cfg["step_ms"])
                pts.append(res[:, :2])
                prs.append(res[:, 2])
                ts.append(grid)
                end = np.zeros(len(grid), np.uint8)
                end[-1] = 1
                ends.append(end)
                gaps.append(np.nan if prev_end is None else raw[keep][0, 3] - prev_end)
                prev_end = raw[keep][-1, 3]
            meta = {k: v for k, v in s.items() if k != "strokes"}
            meta.update(source="personal", raw_columns=RAW_COLUMNS, unit=unit, x0=x0, baseline=base,
                        pointer_types=[st.get("pointer_type") for st in s["strokes"]],
                        time="observed t_ms (exact replayed records removed from the training view), "
                             "linearly resampled", gaps="observed", file=source_name,
                        timestamp_policy=cfg["personal_timestamps"],
                        timestamp_anomalies={k: int(v) for k, v in anomalies.items()})
            n = sum(map(len, ts))
            records.append(dict(
                writer=f"personal:{writer}", sample_id=f"{source_name}#{s['sample_index']}", text=text, meta=meta,
                points=np.concatenate(pts).astype(np.float32), stroke_end=np.concatenate(ends),
                char=np.zeros(n, np.int32), t_ms=np.concatenate(ts).astype(np.float32),
                pressure=np.concatenate(prs).astype(np.float32), gap_ms=np.array(gaps, np.float32),
                raw=np.concatenate(strokes), raw_keep=np.concatenate(keeps).astype(np.uint8)))
    return records


def import_files(paths, cfg):
    """-> (records, rejected, warnings). Rejections are per sample and carry the reason."""
    records, rejected, warnings = [], [], []
    for p in paths:
        parsed = load_file(p, rejected, warnings, cfg["personal_timestamps"])
        records += build_records(parsed, cfg, p.name)
    return records, rejected, warnings


def anomaly_summary(records):
    """Counts for logging. A sample has a timestamp anomaly if any original row was not used for training
    or its timeline disagrees with the file's own metadata."""
    c = collections.Counter()
    for r in records:
        a = r["meta"]["timestamp_anomalies"]
        c["samples"] += 1
        c["replayed_samples"] += a["replay_blocks"] > 0
        c["replay_blocks"] += a["replay_blocks"]
        c["replayed_points"] += a["replayed_points"]
        c["equal_t_samples"] += a["equal_t_dropped"] > 0
        c["equal_t_dropped"] += a["equal_t_dropped"]
        c["equal_t_ambiguous"] += a["equal_t_ambiguous"]
        c["duration_mismatch"] += a["duration_mismatch"]
        c["first_t_nonzero"] += a["first_t_nonzero"]
        c["with_anomaly"] += any(a[k] for k in ("replay_blocks", "equal_t_dropped", "duration_mismatch",
                                                "first_t_nonzero"))
        c["raw_points"] += len(r["raw"])
        c["training_points_before_resampling"] += int(r["raw_keep"].sum())
        c["missing_pressure_samples"] += bool(np.isnan(r["raw"][:, RAW_COLUMNS.index("pressure")]).any())
        c["no_pressure_samples"] += bool(np.isnan(r["raw"][:, RAW_COLUMNS.index("pressure")]).all())
    return dict(c)


def verify_preserved(records, paths):
    """Independent check against the JSON on disk: every original x, y, t_ms, sensor value (null = NaN)
    and the stroke/point order in `raw` must equal the file, and the training view must start and end
    where the original stroke does. Returns a list of problems (empty = preserved)."""
    problems, by_id = [], {(r["meta"]["file"], r["meta"]["sample_index"]): r for r in records}
    for path in paths:
        for s in json.loads(path.read_text(encoding="utf-8")).get("samples", []):
            r = by_id.get((path.name, s.get("sample_index")))
            if r is None:
                continue
            rows = [[i, *[np.nan if p.get(k) is None else p[k] for k in RAW_COLUMNS[1:]]]
                    for i, st in enumerate(s["strokes"]) for p in st["points"]]
            if not np.array_equal(np.array(rows, float), r["raw"], equal_nan=True):
                problems.append(f"{path.name}#{s['sample_index']}: raw differs from the JSON")
                continue
            w, h = s["canvas"]["width_css_px"], s["canvas"]["height_css_px"]
            raw, keep, end = r["raw"], r["raw_keep"].astype(bool), r["stroke_end"]
            starts = np.concatenate([[0], np.flatnonzero(end)[:-1] + 1])
            for si, st0 in enumerate(starts):
                rows_k = raw[keep & (raw[:, 0] == si)]
                first = (r["points"][st0] * r["meta"]["unit"] + [r["meta"]["x0"], r["meta"]["baseline"]])
                last = (r["points"][np.flatnonzero(end)[si]] * r["meta"]["unit"]
                        + [r["meta"]["x0"], r["meta"]["baseline"]])
                if not (np.allclose(first, rows_k[0, 1:3] * [w, h], atol=1e-3)
                        and np.allclose(last, rows_k[-1, 1:3] * [w, h], atol=1e-3)):
                    problems.append(f"{path.name}#{s['sample_index']} stroke {si}: training view endpoints moved")
    return problems
