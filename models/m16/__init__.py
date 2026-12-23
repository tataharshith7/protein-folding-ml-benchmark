"""TabNet variant with sparsemax selectors and shared gated transform."""

import torch
from torch import nn

from ..common import DIM


def sparsemax(z):
    ordered = z.sort(descending=True).values
    sums = ordered.cumsum(1) - 1
    k = torch.arange(1, DIM + 1, device=z.device, dtype=z.dtype)
    n = (ordered * k > sums).sum(1, keepdim=True).clamp_min(1)
    return (z - sums.gather(1, n - 1) / n).relu()


class TabNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(DIM, 128), nn.LayerNorm(128), nn.GLU())
        self.attn = nn.ModuleList(nn.Linear(32, DIM) for _ in range(3))
        self.steps = nn.ModuleList(
            nn.Sequential(nn.Linear(64, 128), nn.GLU()) for _ in self.attn
        )
        self.head = nn.Linear(32, 5)

    def forward(self, x):
        prior = torch.ones_like(x)
        h = self.shared(x)[:, 32:]
        out = 0
        for attn, step in zip(self.attn, self.steps):
            mask = sparsemax(attn(h) * prior)
            prior = prior * (1.4 - mask)
            decision, h = step(self.shared(mask * x)).chunk(2, 1)
            out = out + decision.relu()
        return self.head(out)


def build():
    return TabNet()
