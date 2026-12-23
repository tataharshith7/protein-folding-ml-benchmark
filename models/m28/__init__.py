import torch
from torch import nn

from ..common import WIDTH, Tokens, encoder


class Perceiver(nn.Module):
    def __init__(self):
        super().__init__()
        self.latent = nn.Parameter(torch.randn(1, 12, WIDTH) * 0.1)
        self.read = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.process = nn.Sequential(encoder(), encoder())

    def forward(self, x):
        q = self.latent.expand(len(x), -1, -1)
        return self.process(q + self.read(q, x, x, need_weights=False)[0])


def build():
    return Tokens(Perceiver())
