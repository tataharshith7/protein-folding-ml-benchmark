from torch import nn

from ..graph import D, Graph


class GAT(nn.Module):
    def __init__(self):
        super().__init__()
        self.W = nn.Linear(D, D)
        self.score = nn.Linear(D, 2)

    def forward(self, h, v, p, a, r, u):
        z = self.W(h)
        l, b = self.score(z).chunk(2, -1)
        logits = nn.functional.leaky_relu(l + b.transpose(1, 2), 0.2)
        weights = logits.masked_fill(a == 0, -1.0e4).softmax(-1)
        return nn.functional.elu(weights @ z), v, p


def build():
    return Graph(GAT)
