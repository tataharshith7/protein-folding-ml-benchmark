import torch
from torch import nn

from ..graph import D, Graph, average


class SAGE(nn.Module):
    def __init__(self):
        super().__init__()
        self.W = nn.Linear(2 * D, D)

    def forward(self, h, v, p, a, r, u):
        return self.W(torch.cat([h, average(a) @ h], -1)).relu(), v, p


def build():
    return Graph(SAGE)
