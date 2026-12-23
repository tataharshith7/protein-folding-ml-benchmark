from torch import nn

from ..common import DIM, Residual, mlp


def build():
    return nn.Sequential(
        nn.Linear(DIM, 96),
        *[
            Residual(nn.Sequential(nn.LayerNorm(96), mlp(96, 128, 96)))
            for _ in range(3)
        ],
        nn.Linear(96, 5),
    )
