import os

import torch


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)   # an interrupted save never corrupts an existing checkpoint


def load(path, kind, device="cpu"):
    if not path.is_file():
        raise SystemExit(f"Checkpoint not found: {path}")
    ck = torch.load(path, map_location=device, weights_only=True)
    if ck.get("kind") != kind:
        raise SystemExit(f"{path} is a {ck.get('kind')!r} checkpoint, expected {kind!r}")
    return ck


def device_from(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)
