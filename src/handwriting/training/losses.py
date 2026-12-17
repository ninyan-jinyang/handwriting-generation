import math

import torch
from torch.nn import functional as F


def mdn_nll(out, target):
    d = (target[..., None, :] - out["mu"]) * torch.exp(-out["log_sigma"])
    rho = out["rho"]
    one = 1 - rho ** 2
    z = (d[..., 0] ** 2 + d[..., 1] ** 2 - 2 * rho * d[..., 0] * d[..., 1]) / one
    log_n = -0.5 * z - out["log_sigma"].sum(-1) - 0.5 * torch.log(one) - math.log(2 * math.pi)
    return -torch.logsumexp(F.log_softmax(out["logit"], -1) + log_n, -1)


def online_losses(out, b, cfg):
    m = b["mask"]
    parts = {"nll": mdn_nll(out, b["off"])[m].mean(),
             "pen": F.cross_entropy(out["pen"][m], b["pen"][m]),
             "pointer": F.cross_entropy(out["pointer"][m], b["char"][m])}
    total = parts["nll"] + parts["pen"] + cfg["pointer_weight"] * parts["pointer"]
    if b["pressure_mask"].any():
        pm = b["pressure_mask"]
        parts["pressure"] = F.mse_loss(out["pressure"][pm], b["pressure"][pm])
        total = total + cfg["pressure_weight"] * parts["pressure"]
    if cfg["writer_weight"] > 0 and "writer" in b:
        parts["writer"] = F.cross_entropy(out["writer_logits"], b["writer"])
        total = total + cfg["writer_weight"] * parts["writer"]
    parts["total"] = total
    return parts


def render_loss(out, b, scale, size, max_points=600):
    """Optional: compare differentiable renders of (true previous point + expected offset) vs truth.
    One-step positions avoid drift. An extension of ours; paper B uses R this way only for its observer."""
    from ..rendering import differentiable_renderer as dr
    i = 0
    n = min(int(b["mask"][i].sum()), max_points)
    true = torch.cumsum(b["off"][i, :n] * scale, 0)
    exp = (torch.softmax(out["logit"][i, :n], -1)[..., None] * out["mu"][i, :n]).sum(1) * scale
    pred = torch.cat([true.new_zeros(1, 2), true[:-1]]) + exp
    down = b["pen"][i, :n - 1] == 0
    lo, span = true.amin(0), (true.amax(0) - true.amin(0)).max().clamp(min=1e-3)
    fit = lambda p: (p - lo) / span * (size - 8) + 4
    theta = dr.from_physical(dr.TOOLS["rollerball"], device=true.device)
    render = lambda p: dr.render(fit(p), b["pen"][i, :n], theta, (size, size), down=down)
    return F.mse_loss(render(pred), render(true).detach())
