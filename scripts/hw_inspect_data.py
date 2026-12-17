#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "pyyaml>=6"]
# ///
"""Inspect and validate BRUSH and the iPad JSON exports. Read-only: writes nothing but a log.

Inputs: paths.brush_dir, paths.personal_glob.  Exit code 1 with --strict if anything is rejected.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import collections
import glob

from handwriting.data import brush, charset, personal_json
from handwriting.utils import config, logging
from handwriting.utils.paths import resolve


def main():
    p = config.base_parser(__doc__)
    p.add_argument("--brush-dir", help="override paths.brush_dir")
    p.add_argument("--personal", nargs="+", help="JSON file(s); default paths.personal_glob")
    p.add_argument("--max-writers", type=int, default=0, help="inspect only the first N BRUSH writers")
    p.add_argument("--strict", action="store_true")
    args = p.parse_args()
    cfg = config.load_config(args)
    log = logging.setup("inspect", cfg["paths"]["logs"])
    bad, found = 0, False

    root = resolve(args.brush_dir or cfg["paths"]["brush_dir"])
    writers = brush.writer_dirs(root)
    if not writers:
        log.warning("BRUSH: no writer folders in %s", root)
    else:
        found = True
        n, chars, lengths, rejected = 0, collections.Counter(), [], []
        for wd in writers[:args.max_writers or None]:
            for r in brush.import_writer(brush.drawing_files(wd), wd.name, cfg["preprocess"], rejected):
                n += 1
                chars.update(r["text"])
                lengths.append(len(r["points"]))
        for r in rejected:
            log.warning("BRUSH rejected %s: %s", r["file"], r["reason"])
        bad += len(rejected)
        log.info("BRUSH: %d writers, %d valid samples, %d rejected", len(writers[:args.max_writers or None]), n, len(rejected))
        if lengths:
            lengths.sort()
            log.info("BRUSH points per sample: median %d, max %d, longer than train.max_points: %d",
                     lengths[len(lengths) // 2], lengths[-1], sum(x > cfg["train"]["max_points"] for x in lengths))
            log.info("BRUSH characters outside vocabulary: %s", charset.unsupported("".join(chars)) or "none")
            log.info("BRUSH vocabulary characters never seen: %s", [c for c in charset.CHARS if not chars[c]] or "none")

    files = [resolve(f) for f in args.personal] if args.personal else \
        [Path(f) for f in sorted(glob.glob(str(resolve(cfg["paths"]["personal_glob"]))))]
    if not files:
        log.warning("Personal: no files match")
    else:
        found = True
        records, rejected, warns = personal_json.import_files(files, cfg["preprocess"])
        for w in warns:
            log.warning(w)
        for r in rejected:
            log.warning("personal rejected %s: %s", r["file"], r["reason"])
        bad += len(rejected)
        sm = personal_json.anomaly_summary(records)
        log.info("Personal: files=%d total samples=%d valid=%d rejected=%d writers=%s", len(files),
                 len(records) + len(rejected), len(records), len(rejected), sorted({r["writer"] for r in records}))
        if rejected:
            log.info("Personal rejection reasons: %s", dict(collections.Counter(
                r["reason"].split(":")[-1].strip()[:70] for r in rejected)))
        if records:
            log.info("Personal timestamp policy: %s", cfg["preprocess"]["personal_timestamps"])
            log.info("Personal samples with timestamp anomalies: %d (exact replayed blocks in %d samples: "
                     "%d blocks, %d points; equal-timestamp duplicates in %d samples: %d points, %d ambiguous; "
                     "duration_ms mismatches: %d; first t_ms != 0: %d)", sm["with_anomaly"], sm["replayed_samples"],
                     sm["replay_blocks"], sm["replayed_points"], sm["equal_t_samples"], sm["equal_t_dropped"],
                     sm["equal_t_ambiguous"], sm["duration_mismatch"], sm["first_t_nonzero"])
            log.info("Personal points: %d original (all kept in `raw`), %d used for training before resampling",
                     sm["raw_points"], sm["training_points_before_resampling"])
            log.info("Personal samples with missing pressure values: %d (all values missing in %d)",
                     sm["missing_pressure_samples"], sm["no_pressure_samples"])
            problems = personal_json.verify_preserved(records, files)
            for pr in problems[:10]:
                log.error("preservation: %s", pr)
            bad += len(problems)
            log.info("Personal preservation check against the JSON on disk: %s",
                     "PASSED (original x, y, t_ms, sensors and stroke/point order identical)" if not problems
                     else f"FAILED ({len(problems)} problems)")
            log.info("Personal distinct characters: %s", "".join(sorted({r["text"] for r in records})))
            log.info("Personal characters outside vocabulary: %s",
                     charset.unsupported("".join(r["text"] for r in records)) or "none")
    if not found:
        raise SystemExit("Nothing to inspect. See 'Getting the data' in README.md.")
    if args.strict and bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
