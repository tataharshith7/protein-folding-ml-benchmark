"""Residual local attention with radial biases and global block attention."""

import torch
from torch import nn

from ..graph import D, Graph, mlp


class BlockGeometry(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D, 3 * D)
        self.bias = mlp(12, 16, 1)
        self.global_attn = nn.MultiheadAttention(D, 4, batch_first=True)
        self.fusion = mlp(3 * D, D * 2, D)

    def forward(self, h, v, p, a, r, u):
        q, k, value = self.qkv(h).chunk(3, -1)
        score = q @ k.transpose(1, 2) / D**0.5 + self.bias(r).squeeze(-1)
        local = score.masked_fill(a == 0, -1e4).softmax(-1) @ value
        blocks = (h + local).reshape(len(h), 8, -1, D).mean(2)
        context = self.global_attn(blocks, blocks, blocks, need_weights=False)[0]
        return (
            self.fusion(torch.cat([h, local, context.repeat_interleave(8, 1)], -1)),
            v,
            p,
        )


def build():
    return Graph(BlockGeometry)
