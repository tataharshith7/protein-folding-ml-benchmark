from torch import nn

from ..common import DIM


class Highway(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(DIM, DIM)
        self.transform = nn.Linear(DIM, DIM)
        nn.init.constant_(self.gate.bias, -1.0)

    def forward(self, x):
        g = self.gate(x).sigmoid()
        return g * self.transform(x).relu() + (1 - g) * x


def build():
    return nn.Sequential(*[Highway() for _ in range(4)], nn.Linear(DIM, 5))
