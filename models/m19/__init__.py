"""Compact RealMLP variant with learnable scaling and parametric Mish."""

import torch
from torch import nn

from ..common import DIM


class Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(DIM))

    def forward(self, x):
        return self.scale * x / (1 + (x / 3).square()).sqrt()


class ParametricMish(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.ones(128))

    def forward(self, x):
        return x + self.a * (nn.functional.mish(x) - x)


def build():
    return nn.Sequential(
        Scale(),
        nn.Linear(DIM, 128),
        ParametricMish(),
        nn.Dropout(0.1),
        nn.Linear(128, 128),
        ParametricMish(),
        nn.Linear(128, 5),
    )
