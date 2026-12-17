"""Writer-disjoint splits, reference crops and training episodes."""
import json

import numpy as np
import torch

from . import charset, store
from .preprocessing import stroke_slices


def make_splits(writers, val_fraction, test_fraction, seed):
    order = sorted(writers)
    np.random.default_rng(seed).shuffle(order)
    n = len(order)
    if n < 3:
        raise SystemExit("Need at least 3 writers for train/val/test splits")
    n_val, n_test = max(1, round(n * val_fraction)), max(1, round(n * test_fraction))
    return {"val": sorted(order[:n_val]), "test": sorted(order[n_val:n_val + n_test]),
            "train": sorted(order[n_val + n_test:])}


def load_brush(work):
    files = sorted((work / "brush" / "writers").glob("*.npz"))
    files = [f for f in files if not f.name.endswith(".tmp.npz")]
    if not files:
        raise SystemExit("No prepared BRUSH data. Run: uv run scripts/hw_prepare_brush.py")
    return [r for f in files for r in store.load_records(f)]


def brush_splits(work):
    path = work / "brush" / "splits.json"
    if not path.is_file():
        raise SystemExit("No splits.json. Run: uv run scripts/hw_prepare_brush.py")
    return json.loads(path.read_text(encoding="utf-8"))


def by_writer(records):
    out = {}
    for r in records:
        out.setdefault(r["writer"], []).append(r)
    return out


def crop(record, mask):
    """Cut the points selected by mask into a reference fragment that starts at x=0."""
    idx = np.flatnonzero(mask)
    pts = record["points"][idx].copy()
    pts[:, 0] -= pts[:, 0].min()
    end = record["stroke_end"][idx].copy()
    end[np.flatnonzero(np.diff(idx) > 1)] = 1
    end[-1] = 1
    return pts, end


def random_reference(record, rng, word_probability=0.3):
    """A single character (like the iPad samples) or a whole word, chosen via the alignment."""
    present = np.unique(record["char"])
    present = [int(i) for i in present if record["text"][i] != " "] or [int(present[0])]
    i = present[rng.integers(len(present))]
    if rng.random() < word_probability:
        t = record["text"]
        a = t.rfind(" ", 0, i) + 1
        b = t.find(" ", i)
        return crop(record, (record["char"] >= a) & (record["char"] < (len(t) if b < 0 else b)))
    return crop(record, record["char"] == i)


def reference_batch(groups, max_points=300):
    """groups: list (episodes) of lists of (points, stroke_end) -> padded crop tensors."""
    crops = [(e, p[:max_points], s[:max_points]) for e, g in enumerate(groups) for p, s in g]
    n, m = len(crops), max(len(c[1]) for c in crops)
    feat, stroke, mask = torch.zeros(n, m, 4), torch.zeros(n, m, dtype=torch.long), torch.zeros(n, m, dtype=torch.bool)
    episode = torch.tensor([c[0] for c in crops])
    for i, (_, p, s) in enumerate(crops):
        k = len(p)
        d = np.diff(p, axis=0, prepend=p[:1])
        feat[i, :k] = torch.from_numpy(np.column_stack([d * 10, p[:, 1], s]).astype(np.float32))
        stroke[i, :k] = torch.from_numpy(np.concatenate([[0], np.cumsum(s[:-1])]).astype(np.int64))
        mask[i, :k] = True
    return {"ref_feat": feat, "ref_stroke": stroke, "ref_mask": mask, "ref_episode": episode}


def offsets(points):
    return np.diff(points, axis=0, prepend=np.zeros((1, 2), np.float32)).astype(np.float32)


def target_batch(records, scale):
    B, T = len(records), max(len(r["points"]) for r in records)
    L = max(len(r["text"]) for r in records)
    off, y = torch.zeros(B, T, 2), torch.zeros(B, T)
    pen, char = torch.zeros(B, T, dtype=torch.long), torch.zeros(B, T, dtype=torch.long)
    mask, pmask = torch.zeros(B, T, dtype=torch.bool), torch.zeros(B, T, dtype=torch.bool)
    pres = torch.zeros(B, T)
    text, tlen = torch.zeros(B, L, dtype=torch.long), torch.zeros(B, dtype=torch.long)
    for i, r in enumerate(records):
        n = len(r["points"])
        off[i, :n] = torch.from_numpy(offsets(r["points"]) / scale)
        y[i, :n] = torch.from_numpy(r["points"][:, 1].copy())
        state = r["stroke_end"].astype(np.int64)     # 0 pen down, 1 stroke end
        state[-1] = 2                                # 2 end of the whole sequence
        pen[i, :n] = torch.from_numpy(state)
        char[i, :n] = torch.from_numpy(r["char"].astype(np.int64))
        mask[i, :n] = True
        p = r["pressure"]
        pmask[i, :n] = torch.from_numpy(np.isfinite(p))
        pres[i, :n] = torch.from_numpy(np.nan_to_num(p).astype(np.float32))
        ids = charset.encode(r["text"])
        text[i, :len(ids)] = torch.tensor(ids)
        tlen[i] = len(ids)
    return {"off": off, "y": y, "pen": pen, "char": char, "mask": mask, "pressure": pres,
            "pressure_mask": pmask, "text": text, "text_len": tlen}


class Episodes:
    """Random (target, references from the SAME writer but OTHER samples) batches."""

    def __init__(self, records, scale, n_refs, max_points, seed, log=None):
        keep = [r for r in records if len(r["points"]) <= max_points and not charset.unsupported(r["text"])]
        if log and len(keep) < len(records):
            log.warning("skipping %d samples (too long or unsupported characters)", len(records) - len(keep))
        self.groups = {w: v for w, v in by_writer(keep).items() if len(v) >= 2}
        if not self.groups:
            raise SystemExit("No writer has two usable samples")
        self.writers = sorted(self.groups)
        self.scale, self.n_refs, self.rng = scale, n_refs, np.random.default_rng(seed)

    def batch(self, size):
        rng, targets, refs, ids = self.rng, [], [], []
        for _ in range(size):
            w = int(rng.integers(len(self.writers)))
            items = self.groups[self.writers[w]]
            t = int(rng.integers(len(items)))
            k = int(rng.integers(self.n_refs[0], self.n_refs[1] + 1))
            others = rng.integers(len(items) - 1, size=k)
            others = others + (others >= t)
            targets.append(items[t])
            refs.append([random_reference(items[j], rng) for j in others])
            ids.append(w)
        return {**target_batch(targets, self.scale), **reference_batch(refs), "writer": torch.tensor(ids)}
