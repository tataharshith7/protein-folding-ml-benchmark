import torch
from torch import nn

from ..graph import D, Graph, mlp


class GIN(nn.Module):
    def __init__(self):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.net = mlp(D, 48, D)

    def forward(self, h, v, p, a, r, u):
        return self.net((1 + self.eps) * h + a @ h), v, p


def build():
    return Graph(GIN)
