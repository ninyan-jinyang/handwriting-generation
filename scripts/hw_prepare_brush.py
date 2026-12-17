#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "pyyaml>=6"]
# ///
"""Import BRUSH into work/brush/ and create writer-disjoint splits.

Input:  paths.brush_dir/{writer}/{drawing}   (only the official download: files are pickles)
Output: work/brush/writers/<writer>.npz+.json, work/brush/splits.json
Cache:  per writer; reused when its source files and preprocessing settings are unchanged.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json

from handwriting.data import brush, datasets
from handwriting.utils import config, logging
from handwriting.utils.paths import resolve


def main():
    p = config.base_parser(__doc__, force_help="rebuild every writer cache and the splits")
    p.add_argument("--brush-dir", help="override paths.brush_dir")
    args = p.parse_args()
    cfg = config.load_config(args)
    log = logging.setup("prepare_brush", cfg["paths"]["logs"])
    out = resolve(cfg["paths"]["work"]) / "brush"
    counts, rejected = brush.prepare(resolve(args.brush_dir or cfg["paths"]["brush_dir"]), out,
                                     cfg["preprocess"], args.force, log)
    log.info("writers=%d samples=%d rejected=%d (caches built=%d, reused=%d)", counts["writers"],
             counts["samples"], len(rejected), counts["built"], counts["reused"])
    (out / "rejected.json").write_text(json.dumps(rejected, indent=1), encoding="utf-8")

    # writers with usable records only
    ids = [f"brush:{f.stem}" for f in sorted((out / "writers").glob("*.npz"))
           if json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))["records"]]
    settings = {**cfg["split"], "seed": cfg["seed"], "writers": sorted(ids)}
    path = out / "splits.json"
    if path.is_file() and not args.force:
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["settings"] == settings:
            log.info("reusing %s", path)
            return
        log.warning("writers or split settings changed: rebuilding splits (old checkpoints used other splits)")
    splits = datasets.make_splits(ids, cfg["split"]["val_fraction"], cfg["split"]["test_fraction"], cfg["seed"])
    path.write_text(json.dumps({**splits, "settings": settings}, indent=1), encoding="utf-8")
    log.info("splits train=%d val=%d test=%d writers", *(len(splits[k]) for k in ("train", "val", "test")))


if __name__ == "__main__":
    main()
