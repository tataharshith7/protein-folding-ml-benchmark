import torch
from torch import nn

from ..graph import D, Graph, average, magnitude, mlp


class PaiNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.filter = nn.Linear(12, D * 3)
        self.context = mlp(D, D, D * 3)
        self.uv = nn.Linear(D, 2 * D, bias=False)
        self.mix = mlp(D * 2, D, D * 3)

    def forward(self, h, v, p, a, r, u):
        s, rad, vec = (
            self.context(h)[:, None] * self.filter(r) * average(a)[..., None]
        ).chunk(3, -1)
        v = v + (rad[..., None] * u.unsqueeze(-2) + vec[..., None] * v[:, None]).sum(2)
        ds = s.sum(2)
        left, right = self.uv(v.transpose(2, 3)).transpose(2, 3).chunk(2, 2)
        b, c, g = self.mix(torch.cat([h + ds, magnitude(right)], -1)).chunk(3, -1)
        return ds + b + c * (left * right).sum(-1), v + g[..., None] * left, p


def build():
    return Graph(PaiNN, 2)
