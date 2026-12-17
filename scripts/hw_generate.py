#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "pyyaml>=6", "torch>=2.6", "pillow>=10"]
# ///
"""Generate text in a reference writer's style.

--mode online   -> results/<name>/trajectory.json and preview.png
--mode offline  -> results/<name>/offline.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from handwriting import generation
from handwriting.data import trajectory
from handwriting.rendering import conventional_renderer as cr
from handwriting.utils import config, logging
from handwriting.utils.paths import resolve


def main():
    p = config.base_parser(__doc__, force_help="overwrite an existing results/<name>")
    p.add_argument("--mode", choices=["online", "offline"], default="online")
    p.add_argument("--checkpoint", required=True)
    t = p.add_mutually_exclusive_group(required=True)
    t.add_argument("--text")
    t.add_argument("--text-file", help="UTF-8 file; newlines are kept")
    r = p.add_mutually_exclusive_group(required=True)
    r.add_argument("--reference", nargs="+", help="iPad export JSON file(s) of one writer")
    r.add_argument("--writer", help="brush:<id> from the prepared cache")
    r.add_argument("--reference-image", nargs="+", help="offline mode only: handwriting images")
    p.add_argument("--num-refs", type=int)
    p.add_argument("--bias", type=float, help="online: higher = neater, less varied")
    p.add_argument("--temperature", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--name", required=True, help="output folder under results/")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    cfg = config.load_config(args)
    log = logging.setup("generate", cfg["paths"]["logs"])
    if args.reference_image and args.mode == "online":
        raise SystemExit("The online model needs trajectories: use --reference or --writer")
    out = resolve(cfg["paths"]["results"]) / args.name
    target = out / ("trajectory.json" if args.mode == "online" else "offline.png")
    if target.exists() and not args.force:
        raise SystemExit(f"{target} exists; choose another --name or pass --force")
    g = cfg["generate"]
    seed = cfg["seed"] if args.seed is None else args.seed
    text = resolve(args.text_file).read_text(encoding="utf-8") if args.text_file else args.text
    refs, crops = [], []
    if not args.reference_image:
        refs, crops = generation.load_references(cfg, args.reference, args.writer, args.num_refs or g["num_refs"],
                                                 seed, log)
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "online":
        traj = generation.online(cfg, args.checkpoint, text, refs, crops,
                                 g["bias"] if args.bias is None else args.bias,
                                 g["temperature"] if args.temperature is None else args.temperature,
                                 seed, args.device, log)
        trajectory.save(target, traj)
        cr.render(traj, cr.make_brush("pen")).save(out / "preview.png")
    else:
        generation.offline(cfg, args.checkpoint, text, refs, args.reference_image, seed, args.device, log).save(target)
    log.info("wrote %s", target)


if __name__ == "__main__":
    main()
