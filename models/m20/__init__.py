"""KAN with learned edge functions in a Gaussian RBF basis."""

import torch
from torch import nn

from ..common import DIM


class KANLayer(nn.Module):
    def __init__(self, d, out):
        super().__init__()
        self.base = nn.Linear(d, out)
        self.edge = nn.Linear(d * 9, out, bias=False)
        self.register_buffer("grid", torch.linspace(-3, 3, 9))

    def forward(self, x):
        basis = torch.exp(-((x[:, :, None] - self.grid) / 0.75).square())
        return self.base(nn.functional.silu(x)) + self.edge(basis.flatten(1))


def build():
    return nn.Sequential(KANLayer(DIM, 48), nn.LayerNorm(48), KANLayer(48, 5))
