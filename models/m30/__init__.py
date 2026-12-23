import torch
from torch import nn

from ..common import WIDTH, Residual, Tokens, mlp


class PositiveAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.register_buffer(
            "projection",
            torch.cat(
                [torch.linalg.qr(torch.randn(WIDTH, WIDTH))[0] for _ in range(2)], 1
            )
            * WIDTH**0.5,
        )

    def features(self, x, query):
        x = x / WIDTH**0.25
        z = x @ self.projection - 0.5 * x.square().sum(-1, keepdim=True)
        return (z - z.amax(-1 if query else (1, 2), keepdim=True)).exp() + 1e-7

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, -1)
        q, k = self.features(q, True), self.features(k, False)
        return (q @ (k.transpose(1, 2) @ v)) / (q * k.sum(1, keepdim=True)).sum(
            -1, keepdim=True
        ).clamp_min(1e-7)


def build():
    return Tokens(
        nn.Sequential(
            Residual(PositiveAttention()),
            nn.LayerNorm(WIDTH),
            Residual(mlp(WIDTH, 96, WIDTH)),
        )
    )
