import torch
from torch import nn

from ..common import DIM, WIDTH, encoder


class FTTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(DIM, WIDTH) * 0.1)
        self.bias = nn.Parameter(torch.randn(DIM, WIDTH) * 0.1)
        self.cls = nn.Parameter(torch.randn(1, 1, WIDTH) * 0.1)
        self.net = nn.Sequential(encoder(), encoder(), nn.LayerNorm(WIDTH))
        self.head = nn.Linear(WIDTH, 5)

    def forward(self, x):
        tokens = x[:, :, None] * self.weight + self.bias
        return self.head(
            self.net(torch.cat([self.cls.expand(len(x), -1, -1), tokens], 1))[:, 0]
        )


def build():
    return FTTransformer()
