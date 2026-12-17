"""Caches are npz + JSON (never pickle). Each cache records a fingerprint of its inputs."""
import hashlib
import json
import os

import numpy as np

CACHE_VERSION = 1
ARRAYS = ("points", "stroke_end", "char", "t_ms", "pressure", "gap_ms", "raw")
OPTIONAL = ("raw_keep",)      # personal samples only: 1 = original row used for training


def fingerprint(files, root, settings):
    h = hashlib.sha256(json.dumps({"v": CACHE_VERSION, "s": settings}, sort_keys=True).encode())
    for f in sorted(files):
        st = f.stat()
        h.update(f"{f.relative_to(root) if f.is_relative_to(root) else f}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def is_valid(path, fp):
    meta = path.with_suffix(".json")
    if not (path.is_file() and meta.is_file()):
        return False
    try:
        return json.loads(meta.read_text(encoding="utf-8"))["fingerprint"] == fp
    except (ValueError, KeyError):
        return False


def save_records(path, records, info):
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"{i}/{k}": r[k] for i, r in enumerate(records) for k in ARRAYS + OPTIONAL if k in r}
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    heads = [{k: r[k] for k in ("writer", "sample_id", "text", "meta")} for r in records]
    path.with_suffix(".json").write_text(json.dumps({**info, "records": heads}, ensure_ascii=False), encoding="utf-8")


def load_records(path):
    if not path.is_file():
        raise SystemExit(f"Missing cache {path}. Run the matching hw_prepare_*.py script first.")
    info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(path, allow_pickle=False) as z:
        out = []
        for i, head in enumerate(info["records"]):
            r = {**head, **{k: z[f"{i}/{k}"] for k in ARRAYS}}
            r.update({k: z[f"{i}/{k}"] for k in OPTIONAL if f"{i}/{k}" in z})
            out.append(r)
        return out
