from torch import nn

from ..common import Maps, Residual


def build():
    blocks = [
        Residual(
            nn.Sequential(
                nn.GroupNorm(4, 24),
                nn.SiLU(),
                nn.Conv2d(24, 24, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(24, 24, 3, padding=1),
            )
        )
        for _ in range(3)
    ]
    return Maps(
        nn.Sequential(
            nn.Conv2d(1, 24, 5, stride=2, padding=2),
            *blocks,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(24, 5),
        ),
        False,
    )
