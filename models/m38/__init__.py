import torch
from torch import nn

from ..graph import D, Graph, average, magnitude, mlp


class GVP(nn.Module):
    def __init__(self):
        super().__init__()
        self.vec = nn.Linear(D + 1, D, bias=False)
        self.proj = nn.Linear(D, D, bias=False)
        self.scalar = mlp(3 * D, D, D)
        self.gate = nn.Linear(D, D)

    def forward(self, h, v, p, a, r, u):
        w = average(a)
        mean = (w @ v.flatten(2)).view_as(v)
        direct = (w[..., None] * u).sum(2, keepdim=True)
        vectors = self.vec(torch.cat([mean, direct], 2).transpose(2, 3))
        z = self.scalar(torch.cat([h, w @ h, magnitude(vectors.transpose(2, 3))], -1))
        update = self.proj(vectors).transpose(2, 3) * self.gate(z).sigmoid()[..., None]
        return z, v + update, p


def build():
    return Graph(GVP)
