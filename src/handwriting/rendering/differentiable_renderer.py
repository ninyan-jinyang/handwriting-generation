"""Differentiable brush renderer of Park et al., arXiv:2608.03198, Sec. 3 (Eqs. 1-11).

theta = {w_base, k_spread, rho_ink, sigma_sharp, p_min, p_max}                        (1)
  v_t = ||u_{t+1} - u_t||                                                             (2)
  p_proxy = p_min + (p_max - p_min)(1 - v~_t),  v~ = stroke-wise normalised speed     (3)
  p_t = (1-beta) p_{t-1} + beta p_proxy                                               (4)
  w_t = w_base + k_spread p_t                                                         (5)
  d^ = dist(q, segment_t) / (w_t/2)                                                   (6)
  K = max(0, 1 - d^gamma),  gamma = gamma_min + lambda (1 - sigma_sharp)              (7)
  O = 1 - exp(-rho_ink p_t),  alpha = s_t K O,  s_t = pen-down                        (8)
  A(q) = max_t alpha_t(q);  I = 1 - A;  I_syn = A C_ink + (1-A) B                     (9-11)

Choices the retrieved paper text does not fix (see docs/papers.md): v~ = v / max v within the stroke;
smoothing restarts per stroke with p_1 = p_proxy_1; beta = 0.3; physical ranges for theta in [0,1]^6;
tool presets; widths in output pixels. gamma_min = 2 and lambda = 8 give the stated range gamma 2..10.
width_scale: theta widths are specified for a 24 px cap height; scale by px/24 for other sizes.
Input points must be uniformly spaced in TIME, otherwise (2) is not a speed.
"""
import torch

NAMES = ("w_base", "k_spread", "rho_ink", "sigma_sharp", "p_min", "p_max")
RANGES = {"w_base": (0.8, 8.0), "k_spread": (0.0, 6.0), "rho_ink": (0.3, 8.0),
          "sigma_sharp": (0.0, 1.0), "p_min": (0.05, 0.6), "p_max": (0.4, 1.0)}
GAMMA_MIN, LAMBDA = 2.0, 8.0
TOOLS = {"pencil": dict(w_base=2.0, k_spread=1.5, rho_ink=1.5, sigma_sharp=0.7, p_min=0.25, p_max=0.8),
         "rollerball": dict(w_base=1.8, k_spread=1.0, rho_ink=5.0, sigma_sharp=0.2, p_min=0.4, p_max=0.9),
         "marker": dict(w_base=5.5, k_spread=1.5, rho_ink=6.0, sigma_sharp=0.3, p_min=0.6, p_max=0.95),
         "brushpen": dict(w_base=1.0, k_spread=5.5, rho_ink=5.0, sigma_sharp=0.4, p_min=0.1, p_max=1.0)}


def from_physical(d, device=None):
    return torch.tensor([(d[n] - RANGES[n][0]) / (RANGES[n][1] - RANGES[n][0]) for n in NAMES],
                        dtype=torch.float32, device=device)


def to_physical(theta):
    out = {n: RANGES[n][0] + theta[i].clamp(0, 1) * (RANGES[n][1] - RANGES[n][0]) for i, n in enumerate(NAMES)}
    out["p_max"] = torch.maximum(out["p_max"], out["p_min"])
    return out


def pressure_proxy(points, down, th, beta):
    """Per segment (N-1,). Segments with down=False are pen lifts and separate strokes."""
    seg = points[1:] - points[:-1]
    v = torch.sqrt((seg ** 2).sum(-1) + 1e-12)
    v = torch.where(down, v, 0.0)          # lifts must not produce huge (NaN-gradient) ratios
    stroke = torch.cumsum((~down).long(), 0)
    n = int(stroke[-1]) + 1
    vmax = v.new_zeros(n).scatter_reduce(0, stroke, v, "amax")
    proxy = th["p_min"] + (th["p_max"] - th["p_min"]) * (1 - v / vmax[stroke].clamp(min=1e-8))
    out, prev = [], None
    for i, is_down in enumerate(down.tolist()):
        cur = proxy[i] if prev is None or not is_down else (1 - beta) * prev + beta * proxy[i]
        out.append(cur)
        prev = cur if is_down else None
    return torch.stack(out)


def render(points, pen, theta, size, beta=0.3, down=None, width_scale=1.0):
    """points (N,2) in pixels; pen (N,) non-zero = stroke ends at that point; size=(H,W) -> A (H,W).

    Differentiable in points and theta. Each segment only touches its own bounding box.
    """
    H, W = size
    if down is None:
        down = pen[:-1] == 0
    if len(points) < 2 or not bool(down.any()):
        return points.new_zeros(H, W) + 0 * points.sum()
    th = to_physical(theta)
    p = pressure_proxy(points, down, th, beta)
    a, b = points[:-1][down], points[1:][down]
    w = (width_scale * (th["w_base"] + th["k_spread"] * p))[down].clamp(min=0.5)
    ink = (1 - torch.exp(-th["rho_ink"] * p))[down]
    gamma = GAMMA_MIN + LAMBDA * (1 - th["sigma_sharp"])
    with torch.no_grad():
        half = w[:, None] / 2 + 1
        lo = torch.floor(torch.minimum(a, b) - half).long()
        hi = torch.ceil(torch.maximum(a, b) + half).long()
        lo_x, lo_y = lo[:, 0].clamp(0, W), lo[:, 1].clamp(0, H)
        bw, bh = (hi[:, 0].clamp(0, W) - lo_x).clamp(min=0), (hi[:, 1].clamp(0, H) - lo_y).clamp(min=0)
        count = bw * bh
        seg = torch.repeat_interleave(torch.arange(len(a), device=a.device), count)
        local = torch.arange(len(seg), device=a.device) - (torch.cumsum(count, 0) - count)[seg]
        x, y = lo_x[seg] + local % bw[seg].clamp(min=1), lo_y[seg] + local // bw[seg].clamp(min=1)
    q = torch.stack([x + 0.5, y + 0.5], -1).to(points.dtype)
    ab = (b - a)[seg]
    u = (((q - a[seg]) * ab).sum(-1) / ((ab ** 2).sum(-1) + 1e-12)).clamp(0, 1)
    d = torch.sqrt(((q - a[seg] - u[:, None] * ab) ** 2).sum(-1) + 1e-12)
    alpha = ink[seg] * torch.relu(1 - (d / (w[seg] / 2)) ** gamma)
    A = points.new_zeros(H * W).scatter_reduce(0, y * W + x, alpha, "amax")
    return A.view(H, W)


def composite(A, ink=(0.0, 0.0, 0.0), background=None):
    bg = torch.ones(*A.shape, 3, device=A.device) if background is None else background
    return A[..., None] * torch.tensor(ink, device=A.device) + (1 - A[..., None]) * bg


def flatten(strokes, device="cpu"):
    """strokes: list of arrays [x_px, y_px, ...] -> (points, pen)."""
    pts = torch.cat([torch.as_tensor(s[:, :2], dtype=torch.float32) for s in strokes]).to(device)
    pen = torch.zeros(len(pts), dtype=torch.long, device=device)
    pen[torch.cumsum(torch.tensor([len(s) for s in strokes]), 0) - 1] = 1
    return pts, pen


def fit_theta(points, pen, target, steps=200, lr=0.05, log=None, width_scale=1.0):
    """Recover brush parameters from a target coverage image by gradient descent.
    A stand-in for the paper's learned observer network, which is not implemented."""
    theta = torch.full((6,), 0.5, device=points.device, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=lr)
    for i in range(steps):
        loss = torch.mean((render(points, pen, theta, target.shape, width_scale=width_scale) - target) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            theta.clamp_(0, 1)
        if log and (i % 25 == 0 or i == steps - 1):
            log.info("fit step %d mse %.6f", i, float(loss))
    return theta.detach()
