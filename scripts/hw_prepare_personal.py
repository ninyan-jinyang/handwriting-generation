#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "pyyaml>=6"]
# ///
"""Import iPad JSON exports into work/personal/records.npz. Source files are not modified.

Input:  paths.personal_glob (default data/personal/*.json) or --input
Output: work/personal/records.npz + records.json
Cache:  reused when the input files and preprocessing settings are unchanged.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import glob

from handwriting.data import personal_json, store
from handwriting.utils import config, logging
from handwriting.utils.paths import ROOT, resolve


def main():
    p = config.base_parser(__doc__, force_help="rebuild even if the cache is valid")
    p.add_argument("--input", nargs="+", help="JSON file(s)")
    args = p.parse_args()
    cfg = config.load_config(args)
    log = logging.setup("prepare_personal", cfg["paths"]["logs"])
    files = [resolve(f) for f in args.input] if args.input else \
        [Path(f) for f in sorted(glob.glob(str(resolve(cfg["paths"]["personal_glob"]))))]
    missing = [str(f) for f in files if not f.is_file()]
    if not files or missing:
        raise SystemExit(f"No input JSON files {missing or ''}. Copy your exports to data/personal/")
    out = resolve(cfg["paths"]["work"]) / "personal" / "records.npz"
    fp = store.fingerprint(files, ROOT, {**cfg["preprocess"], "importer": personal_json.IMPORTER_VERSION})
    if not args.force and store.is_valid(out, fp):
        log.info("cache is up to date: %s", out)
        return
    records, rejected, warns = personal_json.import_files(files, cfg["preprocess"])
    for w in warns:
        log.warning(w)
    for r in rejected:
        log.warning("rejected %s: %s", r["file"], r["reason"])
    if not records:
        raise SystemExit("No valid samples")
    summary = personal_json.anomaly_summary(records)
    log.info("timestamp anomalies: %d of %d samples (policy %s)", summary["with_anomaly"], len(records),
             cfg["preprocess"]["personal_timestamps"])
    log.info("  exact replayed blocks: %d blocks / %d points in %d samples -> removed from the training view only",
             summary["replay_blocks"], summary["replayed_points"], summary["replayed_samples"])
    log.info("  equal consecutive timestamps: %d points in %d samples collapsed (%d differed in some field)",
             summary["equal_t_dropped"], summary["equal_t_samples"], summary["equal_t_ambiguous"])
    log.info("  originals: all %d raw points stay in the cache (`raw`); %d used for training before resampling",
             summary["raw_points"], summary["training_points_before_resampling"])
    writers = sorted({r["writer"] for r in records})
    if len(writers) > 1:
        log.warning("several writers %s: adaptation treats each separately", writers)
    store.save_records(out, records, {"fingerprint": fp, "rejected": rejected})
    log.info("saved %d samples (%d rejected) to %s", len(records), len(rejected), out)


if __name__ == "__main__":
    main()
