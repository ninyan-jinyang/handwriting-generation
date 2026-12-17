"""Shared model interface for the online branch, including constrained autoregressive sampling."""
import torch
from torch import nn

from ..data.charset import STOI, encode
from .content_encoder import ContentEncoder
from .online_decoder import FEAT, OnlineDecoder
from .style_encoder import StyleEncoder


class OnlineModel(nn.Module):
    def __init__(self, cfg, n_writers):
        super().__init__()
        self.content = ContentEncoder(cfg["text_dim"])
        self.style = StyleEncoder(cfg["style_hidden"], cfg["style_dim"])
        self.decoder = OnlineDecoder(cfg["text_dim"], cfg["style_dim"], cfg["hidden"], cfg["layers"], cfg["mixtures"])
        self.writer_head = nn.Linear(cfg["style_dim"], max(n_writers, 1))

    def style_vector(self, batch, episodes):
        return self.style(batch["ref_feat"], batch["ref_stroke"], batch["ref_mask"], batch["ref_episode"], episodes)

    def forward(self, b):
        """Teacher-forced pass."""
        B, T = b["pen"].shape
        content = self.content(b["text"], b["text_len"])
        tmask = torch.arange(b["text"].shape[1], device=content.device)[None] < b["text_len"][:, None]
        z = self.style_vector(b, B)
        shift = lambda x: torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], 1)
        pen_in = torch.nn.functional.one_hot(shift(b["pen"]), 3).float()
        pen_in[:, 0] = 0
        start = torch.zeros(B, T, 1, device=content.device)
        start[:, 0] = 1
        feat = torch.cat([shift(b["off"]), shift(b["y"])[..., None], pen_in, start], -1)
        prev_char = shift(b["char"])
        prev_char[:, 0] = b["char"][:, 0]
        front = shift(torch.cummax(b["char"], 1).values)
        out = self.decoder(feat, content, tmask, z, b["char"], prev_char, front)
        out["writer_logits"] = self.writer_head(z)
        return out

    @torch.no_grad()
    def generate(self, text, refs, scale, bias=1.0, temperature=1.0, max_points_per_char=120, generator=None):
        """One line of text. refs: collated reference_batch for a single episode.
        Returns (points (n,2), pen (n,), char (n,), pressure (n,), complete)."""
        dev = next(self.parameters()).device
        dec = self.decoder
        ids = torch.tensor([encode(text)], device=dev)
        length = ids.shape[1]
        content = self.content(ids, torch.tensor([length]))
        tmask = torch.ones(1, length, dtype=torch.bool, device=dev)
        nonspace = ids != STOI[" "]
        want = [i for i, c in enumerate(text) if c != " "]
        if not want:
            raise ValueError("text has no visible characters")
        z = self.style_vector(refs, 1)
        feat = torch.zeros(1, 1, FEAT, device=dev)
        feat[..., -1] = 1
        xy = torch.zeros(2, device=dev)
        prev = torch.tensor([[want[0]]], device=dev)
        front = torch.zeros(1, 1, dtype=torch.long, device=dev)
        state, visited, on_last, complete = None, set(), 0, False
        points, pens, chars, press = [], [], [], []
        for _ in range(max_points_per_char * len(want)):
            out = dec(feat, content, tmask, z, None, prev, front, state, nonspace)
            state, c = out["state"], int(out["char"])
            pi = torch.softmax(out["logit"][0, 0] * (1 + bias), -1)
            k = int(torch.multinomial(pi.cpu(), 1, generator=generator))
            sig = torch.exp(out["log_sigma"][0, 0, k] - bias) * temperature
            rho = out["rho"][0, 0, k]
            eps = torch.randn(2, generator=generator).to(dev)
            step = out["mu"][0, 0, k] + sig * torch.stack([eps[0], rho * eps[0] + (1 - rho ** 2).sqrt() * eps[1]])
            visited.add(c)
            on_last += c == want[-1]
            pen_logits = out["pen"][0, 0].clone()
            may_end = visited.issuperset(want) and on_last >= 3
            if not may_end:
                pen_logits[2] = -1e9       # never stop before every character was attended
            pen = int(torch.multinomial(torch.softmax(pen_logits * (1 + bias), -1).cpu(), 1, generator=generator))
            xy = xy + step * scale
            points.append(xy.clone())
            pens.append(pen)
            chars.append(c)
            press.append(float(out["pressure"]))
            if pen == 2:
                complete = True
                break
            feat = torch.zeros(1, 1, FEAT, device=dev)
            feat[0, 0, :2], feat[0, 0, 2], feat[0, 0, 3 + pen] = step, xy[1], 1
            prev = torch.tensor([[c]], device=dev)
            front = torch.maximum(front, prev)
        pens[-1] = 2
        return (torch.stack(points).cpu().numpy(), pens, chars, press,
                complete and visited.issuperset(want))
