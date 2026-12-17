import numpy as np
import pytest
import synthetic
import torch

from handwriting.animation import trajectory_animation as anim
from handwriting.data import brush, datasets, trajectory
from handwriting.models.handwriting_model import OnlineModel
from handwriting.models.offline_decoder import OfflineModel
from handwriting.models.online_decoder import OnlineDecoder
from handwriting.rendering import conventional_renderer as cr
from handwriting.rendering import differentiable_renderer as dr
from handwriting.rendering import line_images
from handwriting.training import losses
from handwriting.utils import checkpoints

CFG = {"step_ms": 10.0, "brush_allow_unlabelled": False}
MODEL = {"text_dim": 16, "style_dim": 8, "style_hidden": 16, "hidden": 24, "layers": 2, "mixtures": 3}
TRAIN = {"pointer_weight": 1.0, "pressure_weight": 1.0, "writer_weight": 0.1}


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    root = tmp_path_factory.mktemp("b")
    synthetic.write_brush(root, writers=3, per_writer=4)
    return [r for w in brush.writer_dirs(root) for r in brush.import_writer(brush.drawing_files(w), w.name, CFG, [])]


def test_forward_loss_backward_and_checkpoint(records, tmp_path):
    torch.manual_seed(0)
    model = OnlineModel(MODEL, 3)
    b = datasets.Episodes(records, 0.3, (2, 3), 500, 0).batch(3)
    out = model(b)
    assert out["mu"].shape == (*b["pen"].shape, 3, 2)
    parts = losses.online_losses(out, b, TRAIN)
    assert torch.isfinite(parts["total"]) and "pressure" not in parts   # BRUSH has no pressure
    loss = parts["total"] + losses.render_loss(out, b, 0.3, 32)
    loss.backward()
    for name in ("content.embed", "style.proj", "decoder.history", "decoder.query", "decoder.out"):
        g = sum(p.grad.abs().sum() for n, p in model.named_parameters() if n.startswith(name))
        assert g > 0, name
    path = tmp_path / "m.pt"
    checkpoints.save(path, {"kind": "online", "model": model.state_dict()})
    other = OnlineModel(MODEL, 3)
    other.load_state_dict(checkpoints.load(path, "online")["model"])
    model.eval(), other.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(b)["mu"], other(b)["mu"])


def test_style_is_reference_order_invariant(records):
    model = OnlineModel(MODEL, 3).eval()
    a = (records[0]["points"], records[0]["stroke_end"])
    c = (records[1]["points"], records[1]["stroke_end"])
    with torch.no_grad():
        x = model.style_vector(datasets.reference_batch([[a, c]]), 1)
        y = model.style_vector(datasets.reference_batch([[c, a]]), 1)
    torch.testing.assert_close(x, y)


def test_pointer_cannot_skip():
    front = torch.tensor([[0, 1]])
    nonspace = torch.tensor([[True, True, False, True, True]])      # "ab cd"
    allowed = OnlineDecoder.allowed_mask(front, torch.ones_like(nonspace), nonspace)
    assert allowed[0, 0].tolist() == [True, True, False, False, False]
    assert allowed[0, 1].tolist() == [True, True, True, True, False]


def test_generation_never_stops_early(records):
    torch.manual_seed(0)
    model = OnlineModel(MODEL, 3).eval()
    refs = datasets.reference_batch([[(records[0]["points"], records[0]["stroke_end"])]])
    pts, pen, chars, _, ok = model.generate("ab c", refs, 0.3, max_points_per_char=15,
                                            generator=torch.Generator().manual_seed(0))
    assert len(pts) == len(pen) == len(chars) <= 45 and pen[-1] == 2 and pen.count(2) == 1
    if ok:
        assert {0, 1, 3} <= set(chars)


def test_offline_forward_and_sample(records):
    torch.manual_seed(0)
    oc = {"height": 32, "unit_px": 12, "baseline_row": 22, "max_width": 256, "tool": "pen"}
    img = line_images.rasterize_record(records[0], oc)
    widths = line_images.char_widths(records[0], oc, img.shape[1])
    assert img.shape[0] == 32 and img.max() > 200 and widths.sum() == pytest.approx(img.shape[1], abs=1)
    model = OfflineModel(16, 8, 8, 32)
    from handwriting.data import charset
    from handwriting.training.offline_trainer import losses as offline_losses

    ids = torch.tensor([charset.encode(records[0]["text"])])
    refs = torch.rand(1, 2, 1, 32, 64)
    b = {"img": torch.from_numpy(img)[None, None].float() / 255, "refs": refs, "text": ids,
         "len": torch.tensor([ids.shape[1]]), "widths": torch.from_numpy(widths)[None]}
    parts = offline_losses(model, b)
    parts["total"].backward()
    assert torch.isfinite(parts["total"])
    out = model.eval().sample(ids, b["len"], refs, steps=2, max_width=256)
    assert out.shape[:3] == (1, 1, 32) and out.shape[3] % 4 == 0


def test_conventional_renderer(records):
    traj = trajectory.from_record(records[0])
    for tool in cr.BRUSHES:
        a = np.asarray(cr.render(traj, cr.make_brush(tool), px=30).convert("L"))
        assert a.min() < 180 and a.max() == 255, tool
    thin = np.asarray(cr.render(traj, cr.make_brush("pen", width=0.03), px=30).convert("L"))
    thick = np.asarray(cr.render(traj, cr.make_brush("pen", width=0.2), px=30).convert("L"))
    assert (thick < 128).sum() > 2 * (thin < 128).sum()


def test_differentiable_renderer_equations_and_gradients():
    pts = torch.tensor([[5.0, 10.0], [15.0, 10.0], [25.0, 10.0], [25.0, 30.0]], requires_grad=True)
    pen = torch.tensor([0, 0, 1, 1])                       # pen lifts after the third point
    theta = dr.from_physical(dr.TOOLS["rollerball"]).requires_grad_()
    A = dr.render(pts, pen, theta, (40, 40))
    assert A.shape == (40, 40) and 0 <= float(A.detach().min()) and float(A.detach().max()) <= 1
    assert A[10, 15] > 0.5 and A[20, 25] == 0              # no ink across the pen lift
    # one straight stroke at constant speed: normalised speed 1 -> p = p_min everywhere
    th = dr.to_physical(theta)
    p = dr.pressure_proxy(pts[:3], torch.tensor([True, True]), th, 0.3)
    torch.testing.assert_close(p, th["p_min"].expand(2), atol=1e-5, rtol=1e-5)
    # Eq. 6-8 at one pixel centre
    d, w = 0.5, th["w_base"] + th["k_spread"] * th["p_min"]
    gamma = 2 + 8 * (1 - th["sigma_sharp"])
    want = (1 - torch.exp(-th["rho_ink"] * th["p_min"])) * (1 - (d / (w / 2)) ** gamma)
    torch.testing.assert_close(A[10, 10], want.clamp(min=0), atol=1e-4, rtol=1e-4)
    (A - 0.3).pow(2).mean().backward()
    assert pts.grad.abs().sum() > 0 and torch.isfinite(pts.grad).all()
    assert theta.grad.abs().sum() > 0 and torch.isfinite(theta.grad).all()
    assert dr.composite(A).shape == (40, 40, 3)


def test_animation_replays_in_order(records, tmp_path):
    traj = trajectory.from_record(records[0])
    brush_ = cr.make_brush("pen")
    ink = [int((np.asarray(f.convert("L")) < 128).sum()) for f in anim.frames(traj, brush_, px=30, fps=50, hold_ms=0)]
    assert ink == sorted(ink) and ink[0] < ink[len(ink) // 2] < ink[-1]
    first = np.asarray(list(anim.frames(traj, brush_, px=30, fps=50, hold_ms=0))[len(ink) // 4].convert("L"))
    assert (first[:, first.shape[1] // 2 + 10:] > 128).all()      # the right half is not drawn yet
    out = tmp_path / "a.gif"
    anim.save(out, anim.frames(traj, brush_, px=30), 30)
    assert out.stat().st_size > 0
