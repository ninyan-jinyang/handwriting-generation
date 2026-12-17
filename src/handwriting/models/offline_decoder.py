"""Offline branch: (style images, text) -> raster line, generated directly in pixel space.

A width predictor lays characters out (targets come from BRUSH's alignment); a small conditional
rectified-flow U-Net paints the image. It never calls the online decoder.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .content_encoder import ContentEncoder


class ImageStyleEncoder(nn.Module):
    def __init__(self, ch, out):
        super().__init__()
        layers, c = [], 1
        for n in (ch, ch * 2, ch * 3, ch * 4):
            layers += [nn.Conv2d(c, n, 3, 2, 1), nn.GroupNorm(8, n), nn.SiLU()]
            c = n
        self.net = nn.Sequential(*layers)
        self.score, self.proj = nn.Linear(c, 1), nn.Linear(c, out)

    def forward(self, refs):
        """refs (B,K,1,H,W) -> (B,out); attention over the K images."""
        B, K = refs.shape[:2]
        h = self.net(refs.flatten(0, 1)).mean((2, 3)).view(B, K, -1)
        return self.proj((torch.softmax(self.score(h), 1) * h).sum(1))


class Block(nn.Module):
    def __init__(self, cin, cout, cond):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, 1, 1)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, 1, 1)
        self.film = nn.Linear(cond, 2 * cout)
        self.skip = nn.Conv2d(cin, cout, 1)

    def forward(self, x, cond):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.film(cond)[..., None, None].chunk(2, 1)
        return self.skip(x) + self.c2(F.silu(self.n2(h) * (1 + scale) + shift))


class OfflineModel(nn.Module):
    def __init__(self, text_dim, style_dim, channels, height):
        super().__init__()
        assert channels % 8 == 0 and height % 4 == 0
        self.height, c = height, channels
        self.content = ContentEncoder(text_dim)
        self.style = ImageStyleEncoder(32, style_dim)
        self.width = nn.Sequential(nn.Linear(text_dim + style_dim, 128), nn.SiLU(), nn.Linear(128, 1))
        self.text_proj = nn.Conv1d(text_dim, c, 5, padding=2)
        cond = style_dim + 64
        self.inp = nn.Conv2d(1 + c + 2, c, 3, 1, 1)
        self.d1, self.d2, self.mid = Block(c, c, cond), Block(c, 2 * c, cond), Block(2 * c, 2 * c, cond)
        self.u2, self.u1 = Block(4 * c, c, cond), Block(2 * c, c, cond)
        self.out = nn.Conv2d(c, 1, 3, 1, 1)

    def log_widths(self, content, z):
        return self.width(torch.cat([content, z[:, None].expand(-1, content.shape[1], -1)], -1)).squeeze(-1)

    def layout(self, content, widths, total):
        """Length regulator: repeat each character vector over its pixel span, plus position inside it."""
        rows = []
        for e, w in zip(content, widths):
            w = w.clamp(min=0).round().long()
            idx = torch.repeat_interleave(torch.arange(len(w), device=e.device), w)[:total]
            start = torch.cumsum(w, 0) - w
            pos = (torch.arange(len(idx), device=e.device) - start[idx]) / w[idx].clamp(min=1)
            feat = torch.cat([e[idx], pos[:, None]], 1)
            rows.append(F.pad(feat, (0, 0, 0, total - len(idx))))
        m = torch.stack(rows).transpose(1, 2)
        return m[:, :-1], m[:, -1:]

    def velocity(self, x, t, text_map, pos, z):
        B, _, H, W = x.shape
        freq = torch.exp(torch.arange(32, device=x.device) * (-math.log(1000) / 31))
        a = t[:, None] * 1000 * freq[None]
        cond = torch.cat([z, a.sin(), a.cos()], 1)
        tm = self.text_proj(text_map)[:, :, None].expand(-1, -1, H, -1)
        ys = torch.linspace(-1, 1, H, device=x.device)[None, None, :, None].expand(B, 1, H, W)
        h0 = self.inp(torch.cat([x, tm, pos[:, :, None].expand(-1, -1, H, -1), ys], 1))
        h1 = self.d1(h0, cond)
        h2 = self.d2(F.avg_pool2d(h1, 2), cond)
        m = self.mid(F.avg_pool2d(h2, 2), cond)
        u = self.u2(torch.cat([F.interpolate(m, size=h2.shape[2:]), h2], 1), cond)
        u = self.u1(torch.cat([F.interpolate(u, size=h1.shape[2:]), h1], 1), cond)
        return self.out(F.silu(u))

    @torch.no_grad()
    def sample(self, text, lengths, refs, steps=40, max_width=768, generator=None):
        content, z = self.content(text, lengths), self.style(refs)
        widths = self.log_widths(content, z).exp()
        widths[torch.arange(text.shape[1], device=text.device)[None] >= lengths[:, None]] = 0
        total = int(widths.round().sum(1).max())
        total = min(max_width, (total + 16 + 3) // 4 * 4)
        text_map, pos = self.layout(content, widths, total)
        x = torch.randn(len(text), 1, self.height, total, generator=generator).to(text.device)
        for i in range(steps):
            t = torch.full((len(text),), i / steps, device=x.device)
            x = x + self.velocity(x, t, text_map, pos, z) / steps
        return ((x + 1) / 2).clamp(0, 1)          # ink amount: 1 = ink
