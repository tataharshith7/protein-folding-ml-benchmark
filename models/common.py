import math

import torch
from torch import nn

DIM, LENGTH, CHANNELS, WIDTH = 56, 64, 28, 48


class Residual(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        return x + self.block(x)


def mlp(d, hidden=96, out=5):
    return nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, out))


class Fourier(nn.Module):
    def __init__(self, k=128):
        super().__init__()
        self.register_buffer("freq", torch.randn(DIM, k) / math.sqrt(DIM))

    def forward(self, x):
        phase = x @ self.freq
        return torch.cat([phase.sin(), phase.cos()], -1) / math.sqrt(phase.shape[-1])


def encoder():
    return nn.TransformerEncoderLayer(
        WIDTH, 4, 96, dropout=0.05, batch_first=True, norm_first=True
    )


class Tokens(nn.Module):
    def __init__(self, block, position=True):
        super().__init__()
        self.embed = nn.Linear(CHANNELS, WIDTH)
        self.pos = (
            nn.Parameter(torch.randn(1, LENGTH, WIDTH) * 0.02) if position else None
        )
        self.block = block
        self.head = mlp(WIDTH)

    def forward(self, x):
        h = self.embed(x[..., :CHANNELS])
        if self.pos is not None:
            h = h + self.pos
        return self.head(self.block(h).mean(1))


class Maps(nn.Module):
    def __init__(self, block, contact):
        super().__init__()
        self.block = block
        self.contact = contact

    def forward(self, x):
        d = distances(x[..., -3:])
        m = (d < 8).float() if self.contact else d.clamp(max=32) / 32
        return self.block(m.unsqueeze(1))


def distances(p):
    delta = p[:, :, None] - p[:, None, :]
    return (delta.square().sum(-1) + 1.0e-8).sqrt()


class Sequence(nn.Sequential):
    def forward(self, x):
        return super().forward(x[..., :CHANNELS].transpose(1, 2))
