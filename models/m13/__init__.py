import math

import torch
from torch import nn

from ..common import DIM


class Sine(nn.Linear):
    def __init__(self, d, omega, first=False):
        super().__init__(d, 96)
        self.omega = omega
        limit = 1 / d if first else math.sqrt(6 / d) / omega
        nn.init.uniform_(self.weight, -limit, limit)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        return torch.sin(self.omega * super().forward(x))


def build():
    return nn.Sequential(
        Sine(DIM, 12, True), Sine(96, 6), Sine(96, 6), nn.Linear(96, 5)
    )
