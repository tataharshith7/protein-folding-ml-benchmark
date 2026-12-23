import torch
from torch import nn

from ..graph import D, Graph, average, mlp, pair


class EGNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge = mlp(2 * D + 12, D, D)
        self.shift = nn.Linear(D, 1)
        self.update = mlp(2 * D, D, D)

    def forward(self, h, v, p, a, r, u):
        w = average(a)[..., None]
        m = self.edge(torch.cat([*pair(h), r], -1))
        delta = (w * self.shift(m).tanh() * u).sum(2)
        return self.update(torch.cat([h, (w * m).sum(2)], -1)), v, p + delta


def build():
    return Graph(EGNN, 2)
