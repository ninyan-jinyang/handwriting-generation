"""End to end through the real scripts on synthetic data, with tiny models and a few steps."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import synthetic

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args, ok=True):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], capture_output=True, text=True,
                       cwd="/")               # must not depend on the working directory
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    return r.stdout + r.stderr


def test_help():
    for script in (ROOT / "scripts").glob("hw_*.py"):
        assert "--config" in run(script.name, "--help")


def test_pipeline(tmp_path):
    synthetic.write_brush(tmp_path / "BRUSH", writers=6)
    synthetic.write_personal(tmp_path / "personal" / "me.json")
    sets = {"paths.brush_dir": tmp_path / "BRUSH", "paths.personal_glob": tmp_path / "personal/*.json",
            "paths.work": tmp_path / "work", "paths.checkpoints": tmp_path / "ck",
            "paths.results": tmp_path / "res", "paths.logs": tmp_path / "logs",
            "model.text_dim": 16, "model.style_dim": 8, "model.style_hidden": 16, "model.hidden": 24,
            "model.mixtures": 3, "train.batch_size": 2, "train.max_steps": 2, "train.val_every": 2,
            "train.val_batches": 1, "train.references": "[2, 3]", "adapt.max_steps": 2,
            "offline.channels": 8, "offline.batch_size": 2, "offline.max_steps": 1, "offline.sample_steps": 2,
            "generate.max_points_per_char": 8, "generate.attempts": 1}
    s = [x for k, v in sets.items() for x in ("--set", f"{k}={v}")]
    run("hw_inspect_data.py", *s, "--strict")
    assert "built=6" in run("hw_prepare_brush.py", *s)
    assert "reused=6" in run("hw_prepare_brush.py", *s)
    assert "built=6" in run("hw_prepare_brush.py", *s, "--force")
    run("hw_prepare_personal.py", *s)
    assert "up to date" in run("hw_prepare_personal.py", *s)

    run("hw_train_online.py", *s, "--device", "cpu")
    assert "already has a run" in run("hw_train_online.py", *s, ok=False)
    out = run("hw_train_online.py", *s, "--resume", "--set", "train.max_steps=4", "--device", "cpu")
    assert "resumed at step 2" in out
    pre = tmp_path / "ck/online/pretrain/best.pt"
    before = pre.read_bytes()
    run("hw_train_online.py", *s, "--stage", "adapt", "--init", str(pre), "--device", "cpu")
    assert pre.read_bytes() == before

    import torch

    a = torch.load(pre, weights_only=True)["model"]
    b = torch.load(tmp_path / "ck/online/adapt/best.pt", weights_only=True)["model"]
    changed = {k for k in a if not torch.equal(a[k], b[k])}
    assert changed and all(k.startswith(("decoder.out", "decoder.pressure", "style.proj")) for k in changed)

    ref = str(tmp_path / "personal/me.json")
    run("hw_generate.py", *s, "--checkpoint", str(tmp_path / "ck/online/adapt/best.pt"), "--text", "ab cd",
        "--reference", ref, "--name", "g", "--device", "cpu")
    traj = tmp_path / "res/g/trajectory.json"
    data = json.loads(traj.read_text())
    assert data["text"] == "ab cd" and data["strokes"] and (tmp_path / "res/g/preview.png").is_file()
    run("hw_render.py", *s, "--input", str(traj), "--output", str(tmp_path / "res/g/r.png"))
    run("hw_render.py", *s, "--input", str(traj), "--renderer", "differentiable", "--px", "30",
        "--output", str(tmp_path / "res/g/d.png"))
    run("hw_render.py", *s, "--input", str(traj), "--renderer", "differentiable", "--px", "30",
        "--fit-target", str(tmp_path / "res/g/d.png"), "--output", str(tmp_path / "res/g/fit.png"))
    run("hw_render.py", *s, "--input", ref, "--sample", "1", "--output", str(tmp_path / "res/g/me.png"))
    run("hw_render.py", *s, "--writer", "brush:0", "--output", str(tmp_path / "res/g/b.png"))
    for ext in ("gif", "mp4"):
        run("hw_animate.py", *s, "--writer", "brush:0", "--px", "30", "--output", str(tmp_path / f"res/a.{ext}"),
            "--force")
        assert (tmp_path / f"res/a.{ext}").stat().st_size > 0

    run("hw_train_offline.py", *s, "--prepare-only")
    run("hw_train_offline.py", *s, "--device", "cpu")
    run("hw_train_offline.py", *s, "--resume", "--set", "offline.max_steps=2", "--device", "cpu")
    run("hw_generate.py", *s, "--mode", "offline", "--checkpoint", str(tmp_path / "ck/offline/default/best.pt"),
        "--text", "ab", "--reference", ref, "--name", "o", "--device", "cpu")
    assert (tmp_path / "res/o/offline.png").is_file()


def test_missing_data_message(tmp_path):
    out = run("hw_prepare_brush.py", "--brush-dir", str(tmp_path / "nope"), "--set", f"paths.logs={tmp_path}", ok=False)
    assert "Getting BRUSH" in out or "Getting the data" in out
