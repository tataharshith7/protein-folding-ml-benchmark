import torch
from torch import nn

from ..common import WIDTH, Tokens, encoder


class Pool(nn.Module):
    def __init__(self):
        super().__init__()
        self.seed = nn.Parameter(torch.randn(1, 1, WIDTH))
        self.attn = nn.MultiheadAttention(WIDTH, 4, batch_first=True)

    def forward(self, x):
        return self.attn(self.seed.expand(len(x), -1, -1), x, x, need_weights=False)[0]


def build():
    return Tokens(nn.Sequential(encoder(), encoder(), Pool()), position=False)
