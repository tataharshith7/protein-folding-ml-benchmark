"""TabM style BatchEnsemble. Supervise members individually during training."""

import torch
from torch import nn

from ..common import DIM


class EnsembleLayer(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.r = nn.Parameter(torch.sign(torch.randn(8, d)))
        self.s = nn.Parameter(torch.ones(8, h))
        self.b = nn.Parameter(torch.zeros(8, h))
        self.shared = nn.Linear(d, h, bias=False)

    def forward(self, x):
        return self.shared(x * self.r) * self.s + self.b


class TabM(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            EnsembleLayer(DIM, 96),
            nn.ReLU(),
            EnsembleLayer(96, 96),
            nn.ReLU(),
            EnsembleLayer(96, 5),
        )

    def forward(self, x):
        y = self.net(x[:, None])
        return y if self.training else y.mean(1)


def build():
    return TabM()
