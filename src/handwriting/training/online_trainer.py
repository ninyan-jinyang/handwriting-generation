"""Pretraining on BRUSH, and optional partial fine-tuning ('adapt') on personal characters."""
import json
import time

import numpy as np
import torch

from ..data import datasets, store
from ..models.handwriting_model import OnlineModel
from ..utils import checkpoints
from ..utils.paths import resolve
from .losses import online_losses, render_loss


def to(b, dev):
    return {k: v.to(dev) for k, v in b.items()}


def personal_split(records, seed):
    """One writer, so this is a held-out-SAMPLE split, not a test of writer generalisation."""
    order = np.random.default_rng(seed).permutation(len(records))
    n = max(2, len(records) // 10)
    return [records[i] for i in order[n:]], [records[i] for i in order[:n]]


def run(cfg, stage, run_name, init, resume, force, device, log):
    torch.manual_seed(cfg["seed"])
    dev = checkpoints.device_from(device)
    work, tc = resolve(cfg["paths"]["work"]), cfg["train"]
    out_dir = resolve(cfg["paths"]["checkpoints"]) / "online" / run_name
    last = out_dir / "last.pt"
    if last.exists() and not (resume or force):
        raise SystemExit(f"{out_dir} already has a run. Use --resume, another --run-name, or --force.")

    ck = checkpoints.load(last, "online", dev) if resume else None
    if ck and ck["stage"] != stage:
        raise SystemExit(f"Run {run_name!r} is a {ck['stage']!r} run; --stage must match")
    src = ck
    if stage == "adapt" and not ck:
        if not init:
            raise SystemExit("--stage adapt needs --init checkpoints/online/<run>/best.pt")
        src = checkpoints.load(resolve(init), "online", dev)

    if stage == "pretrain":
        records, splits = datasets.load_brush(work), datasets.brush_splits(work)
        train_r = [r for r in records if r["writer"] in set(splits["train"])]
        val_r = [r for r in records if r["writer"] in set(splits["val"])]
        steps, lr = tc["max_steps"], tc["lr"]
    else:
        records = store.load_records(work / "personal" / "records.npz")
        train_r, val_r = personal_split(records, cfg["seed"])
        steps, lr = cfg["adapt"]["max_steps"], cfg["adapt"]["lr"]

    if src:
        model_cfg, scale, n_writers = src["model_cfg"], src["scale"], src["n_writers"]
    else:
        model_cfg = cfg["model"]
        scale = float(np.concatenate([datasets.offsets(r["points"]) for r in train_r]).std())
        n_writers = len({r["writer"] for r in train_r})
    model = OnlineModel(model_cfg, n_writers).to(dev)
    if src:
        model.load_state_dict(src["model"])

    loss_cfg = dict(tc)
    if stage == "adapt":
        loss_cfg["writer_weight"] = 0.0
        names = tuple(cfg["adapt"]["trainable"])
        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith(names))
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise SystemExit("adapt.trainable matches no parameters")
    log.info("stage=%s device=%s train=%d val=%d trainable_params=%d", stage, dev, len(train_r), len(val_r),
             sum(p.numel() for p in params))
    opt = torch.optim.Adam(params, lr=lr)
    refs = tc["references"]
    train = datasets.Episodes(train_r, scale, refs, tc["max_points"], cfg["seed"], log)
    val = datasets.Episodes(val_r, scale, refs, tc["max_points"], cfg["seed"] + 1, log)

    start, best = 0, float("inf")
    charset_counts = src["char_counts"] if src else {}
    if not src:
        for r in train.groups.values():
            for s in r:
                for c in s["text"]:
                    charset_counts[c] = charset_counts.get(c, 0) + 1
    pressure_seen = bool(src and src["pressure_trained"])
    if ck:
        opt.load_state_dict(ck["optimizer"])
        start, best = ck["step"], ck["best_val"]
        torch.set_rng_state(ck["torch_rng"].cpu())
        train.rng.bit_generator.state = json.loads(ck["numpy_rng"])
        log.info("resumed at step %d", start)

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = out_dir / "metrics.jsonl"
    if force and not resume:
        for f in (metrics, out_dir / "best.pt"):
            f.unlink(missing_ok=True)

    def record(**kw):
        with metrics.open("a", encoding="utf-8") as f:
            f.write(json.dumps(kw) + "\n")

    def payload(step):
        return {"kind": "online", "stage": stage, "model": model.state_dict(), "optimizer": opt.state_dict(),
                "model_cfg": model_cfg, "scale": scale, "n_writers": n_writers, "step": step, "best_val": best,
                "torch_rng": torch.get_rng_state(), "numpy_rng": json.dumps(train.rng.bit_generator.state),
                "char_counts": charset_counts, "pressure_trained": pressure_seen,
                "step_ms": cfg["preprocess"]["step_ms"], "config": json.dumps(cfg)}

    def validate():
        model.eval()
        val.rng = np.random.default_rng(cfg["seed"] + 1)       # the same validation batches every time
        sums = []
        with torch.no_grad():
            for _ in range(tc["val_batches"]):
                b = to(val.batch(tc["batch_size"]), dev)
                b.pop("writer")                                  # unseen writers have no class id
                sums.append(float(online_losses(model(b), b, loss_cfg)["total"]))
        model.train()
        return float(np.mean(sums))

    model.train()
    clock = time.time()
    for step in range(start + 1, steps + 1):
        b = to(train.batch(tc["batch_size"]), dev)
        out = model(b)
        parts = online_losses(out, b, loss_cfg)
        if tc["render_loss_weight"] > 0:
            parts["render"] = render_loss(out, b, scale, tc["render_loss_size"])
            parts["total"] = parts["total"] + tc["render_loss_weight"] * parts["render"]
        pressure_seen |= bool(b["pressure_mask"].any())
        if not torch.isfinite(parts["total"]):
            raise SystemExit(f"Non-finite loss at step {step}; last checkpoint left untouched")
        opt.zero_grad(set_to_none=True)
        parts["total"].backward()
        torch.nn.utils.clip_grad_norm_(params, tc["grad_clip"])
        opt.step()
        if step % tc["log_every"] == 0 or step == steps:
            row = {k: round(float(v), 5) for k, v in parts.items()}
            mem = torch.cuda.max_memory_allocated() // 2**20 if dev.type == "cuda" else None
            record(step=step, lr=lr, elapsed_s=round(time.time() - clock, 2), peak_mem_mb=mem, **row)
            log.info("step %d %s", step, row)
        if step % tc["val_every"] == 0 or step == steps:
            v = validate()
            improved = v < best
            best = min(best, v)
            record(step=step, val=v)
            log.info("step %d val %.5f%s", step, v, " (best)" if improved else "")
            checkpoints.save(last, payload(step))
            if improved:
                checkpoints.save(out_dir / "best.pt", payload(step))
    log.info("done: %s", out_dir)
