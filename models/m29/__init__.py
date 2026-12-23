from torch import nn

from ..common import LENGTH, WIDTH, Residual, Tokens, mlp


class LowRankAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.k = nn.Linear(LENGTH, 16, bias=False)
        self.v = nn.Linear(LENGTH, 16, bias=False)
        self.attn = nn.MultiheadAttention(WIDTH, 4, batch_first=True)

    def forward(self, x):
        t = x.transpose(1, 2)
        return self.attn(
            x, self.k(t).transpose(1, 2), self.v(t).transpose(1, 2), need_weights=False
        )[0]


def build():
    return Tokens(
        nn.Sequential(
            Residual(LowRankAttention()),
            nn.LayerNorm(WIDTH),
            Residual(mlp(WIDTH, 96, WIDTH)),
        )
    )
