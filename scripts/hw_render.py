#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "pyyaml>=6", "pillow>=10", "torch>=2.6"]
# ///
"""Render a trajectory to an image with the conventional or the differentiable renderer.

--fit-target IMG (differentiable only): recover brush parameters by gradient descent so that the
trajectory matches IMG, which must have the same size as the rendering (see the log).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PIL import Image

from handwriting import inputs
from handwriting.utils import config, logging
from handwriting.utils.paths import resolve


def main():
    p = config.base_parser(__doc__, force_help="overwrite the output file")
    inputs.add_input_args(p)
    p.add_argument("--renderer", choices=["conventional", "differentiable"], default="conventional")
    p.add_argument("--fit-target")
    p.add_argument("--output", required=True, help="e.g. results/demo/render.png")
    args = p.parse_args()
    cfg = config.load_config(args)
    log = logging.setup("render", cfg["paths"]["logs"])
    out = resolve(args.output)
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; pass --force")
    traj = inputs.load_trajectory(args, cfg)
    color, bg = inputs.rgb(args.color), inputs.rgb(args.background)
    from handwriting.rendering import conventional_renderer as cr

    if args.renderer == "conventional":
        if args.fit_target:
            raise SystemExit("--fit-target needs --renderer differentiable")
        brush = cr.make_brush(args.tool, args.width, args.opacity, args.pressure_size, args.pressure_opacity)
        img = cr.render(traj, brush, args.px, color=color, background=bg, texture=args.texture)
    else:
        from handwriting.rendering import differentiable_renderer as dr

        tool = "rollerball" if args.tool == "pen" else args.tool
        if tool not in dr.TOOLS:
            raise SystemExit(f"Differentiable tools: {sorted(dr.TOOLS)}")
        if any(v is not None for v in (args.width, args.opacity, args.pressure_size, args.pressure_opacity)) or args.texture:
            log.warning("width/opacity/pressure/texture options apply to the conventional renderer only")
        w, h, strokes = cr.layout(traj, args.px)
        points, pen = dr.flatten(strokes)
        theta = dr.from_physical(dr.TOOLS[tool])
        if args.fit_target:
            target = Image.open(resolve(args.fit_target)).convert("L")
            if target.size != (w, h):
                raise SystemExit(f"--fit-target is {target.size}, rendering is {(w, h)}")
            cover = 1 - __import__("torch").from_numpy(np.asarray(target, np.float32) / 255)
            theta = dr.fit_theta(points, pen, cover, log=log, width_scale=args.px / 24)
            log.info("fitted parameters: %s", {k: round(float(v), 3) for k, v in dr.to_physical(theta).items()})
        A = dr.render(points, pen, theta, (h, w), width_scale=args.px / 24).numpy()[..., None]
        img = Image.fromarray((A * color + (1 - A) * bg + 0.5).astype(np.uint8))
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    log.info("wrote %s (%dx%d)", out, *img.size)


if __name__ == "__main__":
    main()
