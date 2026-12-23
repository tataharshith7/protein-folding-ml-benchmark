import torch
from torch import nn

from ..graph import D, Graph, average, mlp, pair


class MPNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.message = mlp(2 * D + 12, D, D)
        self.update = nn.GRUCell(D, D)

    def forward(self, h, v, p, a, r, u):
        m = self.message(torch.cat([*pair(h), r], -1))
        agg = (m * average(a)[..., None]).sum(2)
        return self.update(agg.flatten(0, 1), h.flatten(0, 1)).view_as(h) - h, v, p


def build():
    return Graph(MPNN, 2)
