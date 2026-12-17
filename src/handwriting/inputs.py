"""Shared input/appearance options of hw_render and hw_animate."""
from .data import personal_json, store, trajectory
from .utils.paths import resolve


def add_input_args(p):
    g = p.add_argument_group("input (one of --input or --writer)")
    g.add_argument("--input", help="trajectory.json from hw_generate, or an iPad export JSON")
    g.add_argument("--writer", help="brush:<id> from the prepared cache (original reference ink)")
    g.add_argument("--sample", type=int, default=0, help="sample position for an iPad export or --writer")
    a = p.add_argument_group("appearance")
    a.add_argument("--tool", default="pen", help="pen|pencil|marker|brush (differentiable: rollerball|pencil|marker|brushpen)")
    a.add_argument("--px", type=float, default=80, help="pixels per cap height")
    a.add_argument("--width", type=float, help="stroke width as a fraction of cap height")
    a.add_argument("--opacity", type=float)
    a.add_argument("--pressure-size", type=float, help="0..1: pressure changes width")
    a.add_argument("--pressure-opacity", type=float, help="0..1: pressure changes opacity")
    a.add_argument("--color", default="#14141e")
    a.add_argument("--background", default="#ffffff")
    a.add_argument("--texture", type=float, default=0.0, help="0..1 paper texture")


def rgb(value):
    v = value.lstrip("#")
    if len(v) != 6:
        raise SystemExit(f"Colour must look like #rrggbb, got {value!r}")
    return tuple(int(v[i:i + 2], 16) for i in (0, 2, 4))


def load_trajectory(args, cfg):
    if bool(args.input) == bool(args.writer):
        raise SystemExit("Give exactly one of --input or --writer")
    if args.writer:
        if not args.writer.startswith("brush:"):
            raise SystemExit("--writer takes brush:<id>")
        records = store.load_records(resolve(cfg["paths"]["work"]) / "brush" / "writers" / f"{args.writer[6:]}.npz")
    else:
        path = resolve(args.input)
        if not path.is_file():
            raise SystemExit(f"Input not found: {path}")
        if '"format": "hw-trajectory-1"' in path.read_text(encoding="utf-8")[:200]:
            return trajectory.load(path)
        records, rejected, _ = personal_json.import_files([path], cfg["preprocess"])
        for r in rejected:
            print(f"rejected {r['file']}: {r['reason']}")
    if not 0 <= args.sample < len(records):
        raise SystemExit(f"--sample must be in 0..{len(records) - 1}")
    return trajectory.from_record(records[args.sample], cfg["generate"]["default_gap_ms"])
