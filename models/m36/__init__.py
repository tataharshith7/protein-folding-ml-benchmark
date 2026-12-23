from torch import nn

from ..graph import D, Graph, mlp


class SchNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernel = mlp(12, D, D)
        self.atom = nn.Linear(D, D)
        self.mix = mlp(D, D, D)

    def forward(self, h, v, p, a, r, u):
        m = self.kernel(r) * self.atom(h)[:, None] * a[..., None]
        return self.mix(m.sum(2)), v, p


def build():
    return Graph(SchNet)
