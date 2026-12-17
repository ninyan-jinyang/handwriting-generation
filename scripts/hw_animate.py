#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "pyyaml>=6", "pillow>=10", "imageio-ffmpeg>=0.5"]
# ///
"""Animate a trajectory stroke by stroke (GIF or MP4) and save the final image beside it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from handwriting import inputs
from handwriting.animation import trajectory_animation as anim
from handwriting.rendering import conventional_renderer as cr
from handwriting.utils import config, logging
from handwriting.utils.paths import resolve


def main():
    p = config.base_parser(__doc__, force_help="overwrite the output files")
    inputs.add_input_args(p)
    p.add_argument("--output", required=True, help="*.gif or *.mp4")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--speed", type=float, default=1.0, help="2 = twice as fast")
    p.add_argument("--hold-ms", type=float, default=800)
    args = p.parse_args()
    cfg = config.load_config(args)
    log = logging.setup("animate", cfg["paths"]["logs"])
    out = resolve(args.output)
    if out.suffix.lower() not in (".gif", ".mp4"):
        raise SystemExit("--output must end in .gif or .mp4")
    final = out.with_name(out.stem + "_final.png")
    if (out.exists() or final.exists()) and not args.force:
        raise SystemExit(f"{out} or {final.name} exists; pass --force")
    traj = inputs.load_trajectory(args, cfg)
    brush = cr.make_brush(args.tool, args.width, args.opacity, args.pressure_size, args.pressure_opacity)
    look = dict(color=inputs.rgb(args.color), background=inputs.rgb(args.background), texture=args.texture)
    anim.save(out, anim.frames(traj, brush, args.px, args.fps, args.speed, args.hold_ms, **look), args.fps)
    cr.render(traj, brush, args.px, **look).save(final)
    log.info("wrote %s and %s (pen-up timing: %s)", out, final, traj["timing"]["pen_up"])


if __name__ == "__main__":
    main()
