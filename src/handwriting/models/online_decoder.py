"""Autoregressive pen-trajectory decoder with a supervised text pointer and an MDN output.

At each 10 ms step:
  1. history LSTM  (previous point, previous character, style) -> h
  2. pointer       p(which character the NEXT point belongs to | h, frontier)
  3. output LSTM   (h, that character's encoding, style) -> offset mixture, pen state, pressure
Training uses BRUSH's alignment as the pointer target, so it may jump back (delayed i-dots, t-bars).
Generation forbids skipping past the next non-space character.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

FEAT = 7          # dx, dy, absolute y, previous pen state (3), start flag
REL = 24


class OnlineDecoder(nn.Module):
    def __init__(self, text_dim, style_dim, hidden, layers, mixtures):
        super().__init__()
        self.M = mixtures
        self.history = nn.LSTM(FEAT + text_dim + style_dim, hidden, batch_first=True)
        self.query, self.key = nn.Linear(hidden, 128), nn.Linear(text_dim, 128)
        self.rel_front = nn.Embedding(2 * REL + 1, 1)
        self.rel_prev = nn.Embedding(2 * REL + 1, 1)
        nn.init.zeros_(self.rel_front.weight)
        nn.init.zeros_(self.rel_prev.weight)
        self.rnn = nn.LSTM(hidden + text_dim + style_dim + FEAT, hidden, layers, batch_first=True)
        self.out = nn.Linear(hidden, 6 * mixtures + 3)
        self.pressure = nn.Linear(hidden, 1)

    def pointer(self, h, keys, front, prev, text_mask):
        score = self.query(h) @ keys.transpose(1, 2) / math.sqrt(keys.shape[-1])   # (B,T,L)
        pos = torch.arange(keys.shape[1], device=h.device)[None, None]
        for table, ref in ((self.rel_front, front), (self.rel_prev, prev)):
            score = score + table((pos - ref[..., None]).clamp(-REL, REL) + REL).squeeze(-1)
        return score.masked_fill(~text_mask[:, None], -1e9)

    def split(self, y):
        M = self.M
        logit, mu, log_sig, rho = torch.split(y[..., :6 * M], [M, 2 * M, 2 * M, M], -1)
        return {"logit": logit, "mu": mu.unflatten(-1, (M, 2)),
                "log_sigma": log_sig.unflatten(-1, (M, 2)).clamp(-7, 4),
                "rho": 0.95 * torch.tanh(rho), "pen": y[..., 6 * M:]}

    def forward(self, feat, content, text_mask, z, char, prev_char, front, state=None, nonspace=None):
        """feat (B,T,FEAT); char/prev_char/front are (B,T) indices. char=None -> generation."""
        s1, s2 = state or (None, None)
        zt = z[:, None].expand(-1, feat.shape[1], -1)
        gather = lambda i: torch.gather(content, 1, i[..., None].expand(-1, -1, content.shape[-1]))
        h, s1 = self.history(torch.cat([feat, gather(prev_char), zt], -1), s1)
        logits = self.pointer(h, self.key(content), front, prev_char, text_mask)
        if char is None:
            allowed = self.allowed_mask(front, text_mask, nonspace)
            char = logits.masked_fill(~allowed, -1e9).argmax(-1)
        y, s2 = self.rnn(torch.cat([h, gather(char), zt, feat], -1), s2)
        return {**self.split(self.out(y)), "pointer": logits, "char": char,
                "pressure": self.pressure(y).squeeze(-1), "state": (s1, s2)}

    @staticmethod
    def allowed_mask(front, text_mask, nonspace):
        """Positions up to and including the first non-space character after the frontier."""
        L = nonspace.shape[1]
        pos = torch.arange(L, device=front.device)[None, None]
        nxt = torch.where(nonspace[:, None] & (pos > front[..., None]), pos, L - 1).amin(-1)
        return (pos <= nxt[..., None]) & text_mask[:, None]
