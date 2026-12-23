from torch import nn

from ..common import CHANNELS, Residual, Sequence


def build():
    blocks = [
        Residual(
            nn.Sequential(
                nn.GroupNorm(4, 48),
                nn.SiLU(),
                nn.Conv1d(48, 48, 3, padding=1),
                nn.SiLU(),
                nn.Conv1d(48, 48, 3, padding=1),
            )
        )
        for _ in range(3)
    ]
    return Sequence(
        nn.Conv1d(CHANNELS, 48, 1),
        *blocks,
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(48, 5),
    )
