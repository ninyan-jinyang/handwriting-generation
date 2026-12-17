"""Hierarchical set encoder: points -> strokes -> reference crops -> writer.

Output is one fixed-size vector. That bottleneck, plus references always being *different* samples
from the target, is what keeps reference content from leaking into the text pathway.
Pressure and absolute timing are not inputs: BRUSH has neither, so pretraining could not learn them.
"""
import torch
from torch import nn


def group_softmax(score, group, n):
    top = score.new_full((n,), -1e30).scatter_reduce(0, group, score, "amax")
    e = torch.exp(score - top[group])
    return e / score.new_zeros(n).index_add_(0, group, e)[group]


class Pool(nn.Module):
    """Attention pooling of a variable number of items per group (order invariant)."""

    def __init__(self, dim):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, 1))

    def forward(self, x, group, n):
        w = group_softmax(self.score(x).squeeze(-1), group, n)
        return x.new_zeros(n, x.shape[1]).index_add_(0, group, w[:, None] * x)


class StyleEncoder(nn.Module):
    def __init__(self, hidden, out):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(4, hidden, 5, padding=2), nn.GELU(),
                                  nn.Conv1d(hidden, hidden, 5, padding=2), nn.GELU(),
                                  nn.Conv1d(hidden, hidden, 5, padding=4, dilation=2), nn.GELU())
        self.stroke_pool, self.crop_pool, self.writer_pool = Pool(hidden), Pool(hidden), Pool(hidden)
        self.stroke_rnn = nn.GRU(hidden, hidden // 2, batch_first=True, bidirectional=True)  # stroke order
        self.proj = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, out))

    def forward(self, ref_feat, ref_stroke, ref_mask, ref_episode, episodes):
        n_crops, length, _ = ref_feat.shape
        h = self.conv((ref_feat * ref_mask[..., None]).transpose(1, 2)).transpose(1, 2)
        per_crop = int(ref_stroke.max()) + 1
        crop_of = torch.arange(n_crops, device=ref_feat.device)[:, None].expand(-1, length)
        key = (crop_of * per_crop + ref_stroke)[ref_mask]
        used, group = torch.unique(key, return_inverse=True)
        strokes = self.stroke_pool(h[ref_mask], group, len(used))
        crop_id, stroke_id = used // per_crop, used % per_crop
        seq = strokes.new_zeros(n_crops, per_crop, strokes.shape[1])
        seq[crop_id, stroke_id] = strokes
        seq = self.stroke_rnn(seq)[0]
        crops = self.crop_pool(seq[crop_id, stroke_id], crop_id, n_crops)
        return self.proj(self.writer_pool(crops, ref_episode, episodes))
