"""Dense edges on a bounded number of sequence landmarks. No PyG extensions."""

import torch
from torch import nn

from .common import CHANNELS, distances, mlp

D = 24


class Graph(nn.Module):
    def __init__(self, layer, depth=3):
        super().__init__()
        self.init = nn.Linear(CHANNELS, D)
        self.layers = nn.ModuleList(layer() for _ in range(depth))
        self.norms = nn.ModuleList(nn.LayerNorm(D) for _ in self.layers)
        self.head = mlp(D)
        self.register_buffer("centers", torch.linspace(0, 20, 12))

    def forward(self, x):
        p = x[..., -3:]
        h = self.init(x[..., :CHANNELS])
        v = h.new_zeros(*h.shape, 3)
        n = h.size(1)
        idx = torch.arange(n, device=p.device)
        sep = (idx[None, :] - idx[:, None]).abs()
        previous = None
        for layer, norm in zip(self.layers, self.norms):
            if previous is not p:
                previous = p
                d = distances(p)
                a = (((d < 12) | (sep == 1)) & (sep > 0)).float()
                radial = torch.exp(-((d[:, :, :, None] - self.centers) / 2).square())
                direction = (p[:, None, :] - p[:, :, None]) / d[
                    :, :, :, None
                ].clamp_min(0.01)
            dh, v, p = layer(h, v, p, a, radial, direction)
            h = norm(h + dh)
        return self.head(h.mean(1))


def average(a):
    return a / a.sum(-1, keepdim=True).clamp_min(1)


def pair(h):
    return h[:, :, None].expand(-1, -1, h.size(1), -1), h[:, None, :].expand(
        -1, h.size(1), -1, -1
    )


def magnitude(v):
    return (v.square().sum(-1) + 1e-7).sqrt()
