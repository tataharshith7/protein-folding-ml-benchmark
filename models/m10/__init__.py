"""Compact NODE variant with soft feature choice and dense tree connections."""

import torch
from torch import nn

from ..common import DIM


class Trees(nn.Module):
    def __init__(self, d, n=16, depth=4):
        super().__init__()
        self.choice = nn.Parameter(torch.randn(d, n * depth))
        self.threshold = nn.Parameter(torch.randn(n, depth) * 0.25)
        self.leaves = nn.Parameter(torch.randn(n, 2**depth) * 0.1)

    def forward(self, x):
        p = (x @ (self.choice * 3).softmax(0)).reshape(len(x), *self.threshold.shape)
        path = torch.ones_like(p[:, :, :1])
        for prob in ((p - self.threshold) * 3).sigmoid().split(1, -1):
            path = torch.cat([path * (1 - prob), path * prob], -1)
        return (path * self.leaves).sum(-1)


class NODE(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = Trees(DIM)
        self.second = Trees(DIM + 16)
        self.head = nn.Linear(32, 5)

    def forward(self, x):
        h = self.first(x)
        return self.head(torch.cat([h, self.second(torch.cat([x, h], 1))], 1))


def build():
    return NODE()
