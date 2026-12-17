"""BRUSH importer: data/BRUSH/{writer_id}/{drawing_id} -> [sentence, drawing (N,3), label (N,M)].

Pickle can run code. Files are read with an allow-list unpickler that only rebuilds NumPy arrays,
but you should still point this only at the official download.
"""
import io
import pickle
import re

import numpy as np

from . import preprocessing as pp
from . import store

ALLOWED = {("numpy", "ndarray"), ("numpy", "dtype"), ("_codecs", "encode")}
for mod in ("numpy.core", "numpy._core"):
    ALLOWED |= {(f"{mod}.multiarray", "_reconstruct"), (f"{mod}.multiarray", "scalar"),
                (f"{mod}.numeric", "_frombuffer")}


class _NumpyOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused global {module}.{name}")


def load_pickle(path):
    return _NumpyOnly(io.BytesIO(path.read_bytes())).load()


def validate(obj, allow_unlabelled=False):
    if not isinstance(obj, (list, tuple)) or len(obj) != 3:
        raise ValueError("expected a 3-element [sentence, drawing, label]")
    text, drawing, label = obj
    if not isinstance(text, str) or not text:
        raise ValueError("sentence is not a non-empty string")
    d, lab = np.asarray(drawing, np.float64), np.asarray(label, np.float64)
    if d.ndim != 2 or d.shape[1] != 3 or len(d) < 2:
        raise ValueError(f"drawing shape {d.shape}, expected (N>=2, 3)")
    if lab.ndim != 2 or lab.shape != (len(d), len(text)):
        raise ValueError(f"label shape {lab.shape}, expected {(len(d), len(text))}")
    if not np.isfinite(d).all():
        raise ValueError("non-finite coordinates")
    if not np.isin(d[:, 2], (0, 1)).all():
        raise ValueError("eos flags are not binary")
    rows = lab.sum(1)
    ok = np.isin(lab, (0, 1)).all() and np.isin(rows, (0, 1) if allow_unlabelled else (1,)).all()
    if not ok:
        raise ValueError("label rows are not one-hot")
    char = lab.argmax(1)
    if allow_unlabelled and (rows == 0).any():
        labelled = np.flatnonzero(rows == 1)
        if not len(labelled):
            raise ValueError("no labelled points")
        nearest = np.abs(np.arange(len(d))[:, None] - labelled[None]).argmin(1)
        char = char[labelled[nearest]]
    return text, d, char.astype(np.int32)


def writer_dirs(root):
    if not root.is_dir():
        return []
    dirs = [d for d in root.iterdir() if d.is_dir() and not d.name.startswith((".", "__"))]
    return sorted(dirs, key=lambda d: (len(d.name), d.name))


def drawing_files(writer_dir):
    """Original drawings only: _resample20/_resample25 variants drop timing and are excluded."""
    return sorted(f for f in writer_dir.iterdir()
                  if f.is_file() and not f.name.startswith(".") and not re.search(r"_resample\d+$", f.name))


def import_writer(files, writer, cfg, rejected):
    parsed = []
    for f in files:
        try:
            parsed.append((f.name, *validate(load_pickle(f), cfg["brush_allow_unlabelled"])))
        except Exception as e:  # every rejection is reported, never silent
            rejected.append({"file": f"{writer}/{f.name}", "reason": f"{type(e).__name__}: {e}"})
    if not parsed:
        return []
    unit, _ = pp.writer_stats([(d[:, :2], c, t) for _, t, d, c in parsed])
    records = []
    for name, text, d, char in parsed:
        xy, end = d[:, :2], d[:, 2].astype(np.uint8).copy()
        unterminated = not end[-1]
        end[-1] = 1
        base = pp.sample_baseline(xy, char, text, float(xy[:, 1].max()))
        x0 = float(xy[:, 0].min())
        pts = (xy - [x0, base]) / unit
        t = np.zeros(len(d), np.float32)
        for s in pp.stroke_slices(end):
            t[s] = np.arange(s.stop - s.start) * cfg["step_ms"]
        n_strokes = int(end.sum())
        records.append(dict(
            writer=f"brush:{writer}", sample_id=name, text=text,
            meta={"source": "brush", "raw_columns": ["x", "y", "eos"], "unit": unit, "x0": x0,
                  "baseline": base, "last_eos_added": unterminated,
                  "time": "10 ms grid interpolated by the dataset authors", "gaps": "not recorded"},
            points=pts.astype(np.float32), stroke_end=end, char=char, t_ms=t,
            pressure=np.full(len(d), np.nan, np.float32),
            gap_ms=np.full(n_strokes, np.nan, np.float32), raw=d))
    return records


def prepare(brush_dir, out_dir, cfg, force, log):
    writers = writer_dirs(brush_dir)
    if not writers:
        raise SystemExit(f"No writer folders in {brush_dir}. See 'Getting BRUSH' in README.md.")
    rejected_all, counts = [], {"writers": 0, "samples": 0, "reused": 0, "built": 0}
    for wd in writers:
        files = drawing_files(wd)
        out = out_dir / "writers" / f"{wd.name}.npz"
        fp = store.fingerprint(files, brush_dir, {k: cfg[k] for k in ("step_ms", "brush_allow_unlabelled")})
        if not force and store.is_valid(out, fp):
            info = __import__("json").loads(out.with_suffix(".json").read_text(encoding="utf-8"))
            counts["reused"] += 1
            n, rejected = len(info["records"]), info["rejected"]
        else:
            rejected = []
            records = import_writer(files, wd.name, cfg, rejected)
            store.save_records(out, records, {"fingerprint": fp, "rejected": rejected})
            counts["built"] += 1
            n = len(records)
        for r in rejected:
            log.warning("rejected %s: %s", r["file"], r["reason"])
        rejected_all += rejected
        counts["writers"] += n > 0
        counts["samples"] += n
    return counts, rejected_all
