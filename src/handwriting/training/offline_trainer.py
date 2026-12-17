"""Offline branch training. Paired images are rendered from prepared BRUSH trajectories and cached."""
import json
import os

import numpy as np
import torch
from torch.nn import functional as F

from ..data import charset, datasets
from ..models.offline_decoder import OfflineModel
from ..rendering.line_images import char_widths, rasterize_record
from ..utils import checkpoints
from ..utils.paths import resolve


def build_cache(cfg, force, log):
    work, oc = resolve(cfg["paths"]["work"]), cfg["offline"]
    path = work / "offline" / "images.npz"
    sources = sorted((work / "brush" / "writers").glob("*.npz"))
    key = {k: oc[k] for k in ("height", "unit_px", "baseline_row", "max_width", "tool")}
    fp = json.dumps([key, [(s.name, s.stat().st_size, s.stat().st_mtime_ns) for s in sources]])
    if path.is_file() and not force:
        with np.load(path, allow_pickle=False) as z:
            if str(z["fingerprint"]) == fp:
                log.info("reusing image cache %s", path)
                return path
    arrays, meta, skipped = {}, [], 0
    for r in datasets.load_brush(work):
        img = rasterize_record(r, oc)
        if img is None or charset.unsupported(r["text"]):
            skipped += 1
            continue
        i = len(meta)
        arrays[f"img{i}"], arrays[f"w{i}"] = img, char_widths(r, oc, img.shape[1])
        meta.append([r["writer"], r["text"]])
    if not meta:
        raise SystemExit("No usable images")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, fingerprint=fp, meta=json.dumps(meta), **arrays)
    os.replace(tmp, path)
    log.info("cached %d images (%d skipped: too wide or unsupported) to %s", len(meta), skipped, path)
    return path


def load_cache(path):
    with np.load(path, allow_pickle=False) as z:
        return [{"writer": w, "text": t, "img": z[f"img{i}"], "widths": z[f"w{i}"]}
                for i, (w, t) in enumerate(json.loads(str(z["meta"])))]


def pad_images(imgs, width):
    out = torch.zeros(len(imgs), 1, imgs[0].shape[0], width)
    for i, im in enumerate(imgs):
        out[i, 0, :, :min(width, im.shape[1])] = torch.from_numpy(im[:, :width]).float() / 255
    return out


def batch(groups, writers, rng, size, n_refs=4, ref_width=256):
    targets, refs = [], []
    for _ in range(size):
        items = groups[writers[rng.integers(len(writers))]]
        t = int(rng.integers(len(items)))
        others = rng.integers(len(items) - 1, size=n_refs)
        others = others + (others >= t)
        targets.append(items[t])
        refs.append(pad_images([items[j]["img"] for j in others], ref_width))
    width = (max(x["img"].shape[1] for x in targets) + 3) // 4 * 4
    L = max(len(x["text"]) for x in targets)
    text, widths = torch.zeros(size, L, dtype=torch.long), torch.zeros(size, L)
    lengths = torch.tensor([len(x["text"]) for x in targets])
    for i, x in enumerate(targets):
        text[i, :lengths[i]] = torch.tensor(charset.encode(x["text"]))
        widths[i, :lengths[i]] = torch.from_numpy(x["widths"])
    return {"img": pad_images([x["img"] for x in targets], width), "refs": torch.stack(refs),
            "text": text, "len": lengths, "widths": widths}


def losses(model, b):
    content, z = model.content(b["text"], b["len"]), model.style(b["refs"])
    visible = b["widths"] > 0
    width_loss = F.l1_loss(model.log_widths(content, z)[visible], b["widths"][visible].log())
    text_map, pos = model.layout(content, b["widths"], b["img"].shape[-1])
    x1 = b["img"] * 2 - 1
    x0, t = torch.randn_like(x1), torch.rand(len(x1), device=x1.device)
    xt = x0 + t[:, None, None, None] * (x1 - x0)
    flow = F.mse_loss(model.velocity(xt, t, text_map, pos, z), x1 - x0)
    return {"flow": flow, "width": width_loss, "total": flow + 0.1 * width_loss}


def run(cfg, run_name, resume, force, force_cache, prepare_only, init_content, device, log):
    torch.manual_seed(cfg["seed"])
    oc, tc = cfg["offline"], cfg["train"]
    cache = build_cache(cfg, force_cache, log)
    if prepare_only:
        return
    dev = checkpoints.device_from(device)
    out_dir = resolve(cfg["paths"]["checkpoints"]) / "offline" / run_name
    last = out_dir / "last.pt"
    if last.exists() and not (resume or force):
        raise SystemExit(f"{out_dir} already has a run. Use --resume, another --run-name, or --force.")
    ck = checkpoints.load(last, "offline", dev) if resume else None
    mc = ck["model_cfg"] if ck else {"text_dim": cfg["model"]["text_dim"], "style_dim": cfg["model"]["style_dim"],
                                     "channels": oc["channels"], "height": oc["height"]}
    render_cfg = ck["render_cfg"] if ck else {k: oc[k] for k in ("height", "unit_px", "baseline_row", "max_width", "tool")}
    model = OfflineModel(**mc).to(dev)
    if init_content and not ck:
        src = checkpoints.load(resolve(init_content), "online", dev)
        model.content.load_state_dict({k[8:]: v for k, v in src["model"].items() if k.startswith("content.")})
        log.info("content encoder initialised from %s", init_content)
    opt = torch.optim.Adam(model.parameters(), lr=oc["lr"])
    splits = datasets.brush_splits(resolve(cfg["paths"]["work"]))
    data = load_cache(cache)
    groups = {s: {w: v for w, v in datasets.by_writer([x for x in data if x["writer"] in set(splits[s])]).items()
                  if len(v) >= 2} for s in ("train", "val")}
    if not all(groups.values()):
        raise SystemExit("Train or validation split has no writer with two images")
    rng = np.random.default_rng(cfg["seed"])
    step, best = 0, float("inf")
    if ck:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step, best = ck["step"], ck["best_val"]
        torch.set_rng_state(ck["torch_rng"].cpu())
        rng.bit_generator.state = json.loads(ck["numpy_rng"])
    out_dir.mkdir(parents=True, exist_ok=True)
    if force and not resume:
        (out_dir / "best.pt").unlink(missing_ok=True)
        (out_dir / "metrics.jsonl").unlink(missing_ok=True)

    def payload():
        return {"kind": "offline", "model": model.state_dict(), "optimizer": opt.state_dict(), "model_cfg": mc,
                "render_cfg": render_cfg, "step": step, "best_val": best, "torch_rng": torch.get_rng_state(),
                "numpy_rng": json.dumps(rng.bit_generator.state)}

    def record(row):
        with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    move = lambda b: {k: v.to(dev) for k, v in b.items()}
    log.info("offline device=%s train_writers=%d", dev, len(groups["train"]))
    while step < oc["max_steps"]:
        step += 1
        parts = losses(model, move(batch(groups["train"], sorted(groups["train"]), rng, oc["batch_size"])))
        if not torch.isfinite(parts["total"]):
            raise SystemExit(f"Non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        parts["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
        opt.step()
        end = step == oc["max_steps"]
        if step % tc["log_every"] == 0 or end:
            row = {k: round(float(v), 5) for k, v in parts.items()}
            record({"step": step, **row})
            log.info("step %d %s", step, row)
        if step % tc["val_every"] == 0 or end:
            vrng = np.random.default_rng(cfg["seed"] + 1)
            with torch.no_grad(), torch.random.fork_rng():
                torch.manual_seed(cfg["seed"] + 1)
                v = float(np.mean([float(losses(model, move(batch(groups["val"], sorted(groups["val"]), vrng,
                                                                  oc["batch_size"])))["total"])
                                   for _ in range(tc["val_batches"])]))
            improved, best = v < best, min(best, v)
            record({"step": step, "val": v})
            log.info("step %d val %.5f", step, v)
            checkpoints.save(last, payload())
            if improved:
                checkpoints.save(out_dir / "best.pt", payload())
