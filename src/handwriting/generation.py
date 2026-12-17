"""Glue for hw_generate: references -> style, text -> wrapped lines -> trajectory or image."""
import json
import textwrap

import numpy as np
import torch

from .data import charset, datasets, personal_json, trajectory
from .data.preprocessing import stroke_slices
from .models.handwriting_model import OnlineModel
from .models.offline_decoder import OfflineModel
from .models.timing import GapModel
from .rendering import line_images
from .utils import checkpoints
from .utils.paths import resolve

LINE_HEIGHT = 2.6     # cap-height units


def load_references(cfg, paths, writer, num, seed, log):
    """Either personal-JSON files (parsed directly) or a writer id from the prepared caches."""
    rng = np.random.default_rng(seed)
    if paths:
        records, rejected, warns = personal_json.import_files([resolve(p) for p in paths], cfg["preprocess"])
        for w in warns + [f"rejected {r['file']}: {r['reason']}" for r in rejected]:
            log.warning(w)
        if len({r["writer"] for r in records}) > 1:
            raise SystemExit("References contain several writers; provide one writer only")
    elif writer:
        work = resolve(cfg["paths"]["work"])
        if writer.startswith("brush:"):
            f = work / "brush" / "writers" / f"{writer[6:]}.npz"
            from .data import store
            records = store.load_records(f)
        else:
            raise SystemExit("--writer takes brush:<id>; for yourself use --reference data/personal/<file>.json")
    else:
        raise SystemExit("Provide --reference FILE.json or --writer brush:<id>")
    if not records:
        raise SystemExit("No usable reference samples")
    picked = [records[i] for i in rng.permutation(len(records))[:num]]
    crops = [(r["points"], r["stroke_end"]) if r["meta"]["source"] == "personal"
             else datasets.random_reference(r, rng) for r in picked]
    return picked, crops


def wrap(text, width):
    for c, repl in charset.FOLD.items():
        text = text.replace(c, repl)
    lines = []
    for paragraph in text.replace("\t", " ").split("\n"):
        if not paragraph.strip():
            lines.append("")
            continue
        lines += textwrap.wrap(paragraph, width, break_long_words=True, break_on_hyphens=False,
                               drop_whitespace=True)
    bad = charset.unsupported("".join(lines))
    if bad:
        raise SystemExit(f"Unsupported characters in text: {bad}")
    return lines


def online(cfg, ck_path, text, refs, crops, bias, temperature, seed, device, log):
    dev = checkpoints.device_from(device)
    ck = checkpoints.load(resolve(ck_path), "online", dev)
    model = OnlineModel(ck["model_cfg"], ck["n_writers"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    batch = {k: v.to(dev) for k, v in datasets.reference_batch([crops]).items()}
    gen = cfg["generate"]
    rare = sorted({c for c in text if c != " " and ck["char_counts"].get(c, 0) < 20})
    if rare:
        log.warning("characters rare or absent in training, expect poor output: %s", rare)
    gap = GapModel(refs, gen["default_gap_ms"])
    step_ms = ck["step_ms"]
    rng = torch.Generator().manual_seed(seed)
    strokes, report, now = [], [], 0.0
    for li, line in enumerate(wrap(text, gen["line_chars"])):
        if not line.strip():
            continue
        for attempt in range(1, gen["attempts"] + 1):
            pts, pen, _, press, ok = model.generate(line, batch, ck["scale"], bias, temperature,
                                                    gen["max_points_per_char"], rng)
            if ok:
                break
        if not ok:
            log.warning("line %d did not cover every character after %d attempts: %r", li, attempt, line)
        report.append({"line": li, "text": line, "coverage_ok": bool(ok), "attempts": attempt})
        pts = pts - [pts[:, 0].min(), -li * LINE_HEIGHT]
        end = (np.array(pen) != 0).astype(np.uint8)
        end[-1] = 1
        for s in stroke_slices(end):
            if strokes:
                now += gap(None)
            t = now + np.arange(s.stop - s.start) * step_ms
            now = float(t[-1])
            strokes.append({"points": np.column_stack([pts[s], t]).round(5).tolist(), "line": li,
                            "pressure": np.clip(press[s], 0, 1).round(4).tolist() if ck["pressure_trained"] else None})
    if not strokes:
        raise SystemExit("Nothing to generate")
    return {"format": trajectory.FORMAT, "text": text, "strokes": strokes, "lines": report,
            "timing": {"within_stroke": f"predicted geometry on a {step_ms} ms grid", "pen_up": gap.provenance},
            "seed": seed, "bias": bias, "temperature": temperature}


def offline(cfg, ck_path, text, refs, image_paths, seed, device, log):
    from PIL import Image

    dev = checkpoints.device_from(device)
    ck = checkpoints.load(resolve(ck_path), "offline", dev)
    model = OfflineModel(**ck["model_cfg"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    rc = ck["render_cfg"]
    if image_paths:
        imgs = [line_images.load_reference_image(resolve(p), rc["height"]) for p in image_paths]
    else:
        imgs = [line_images.rasterize_record(r, rc) for r in refs]
        imgs = [i for i in imgs if i is not None]
    if not imgs:
        raise SystemExit("No usable reference images")
    # group single glyphs side by side so references resemble the training lines
    if not image_paths:
        imgs = [np.concatenate(imgs[i::4], 1) for i in range(min(4, len(imgs)))]
    ref = torch.zeros(1, len(imgs), 1, rc["height"], 256)
    for i, im in enumerate(imgs):
        ref[0, i, 0, :, :min(256, im.shape[1])] = torch.from_numpy(im[:, :256].copy()).float() / 255
    gen = torch.Generator().manual_seed(seed)
    pages = []
    for line in wrap(text, cfg["generate"]["line_chars"]):
        if not line.strip():
            continue
        ids = torch.tensor([charset.encode(line)], device=dev)
        out = model.sample(ids, torch.tensor([ids.shape[1]], device=dev), ref.to(dev),
                           cfg["offline"]["sample_steps"], rc["max_width"], gen)
        pages.append((255 - out[0, 0].cpu().numpy() * 255).round().astype(np.uint8))
    if not pages:
        raise SystemExit("Nothing to generate")
    width = max(p.shape[1] for p in pages)
    return Image.fromarray(np.concatenate([np.pad(p, ((0, 0), (0, width - p.shape[1])), constant_values=255)
                                           for p in pages]))


def dumps(obj):
    return json.dumps(obj, indent=2, ensure_ascii=False)
