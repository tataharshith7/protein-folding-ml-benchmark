import torch
from torch import nn

from ..graph import D, Graph


class GCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.W = nn.Linear(D, D)

    def forward(self, h, v, p, a, r, u):
        a = a + torch.eye(h.size(1), device=h.device)
        inv = a.sum(-1, keepdim=True).rsqrt()
        return (inv * (a @ (self.W(h) * inv))).relu(), v, p


def build():
    return Graph(GCN)
