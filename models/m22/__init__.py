from torch import nn

from ..common import CHANNELS, Sequence


def build():
    blocks = [
        nn.Sequential(nn.Conv1d(48, 48, 3, dilation=d, padding=d), nn.SiLU())
        for d in (1, 2, 4, 8)
    ]
    return Sequence(
        nn.Conv1d(CHANNELS, 48, 1),
        *blocks,
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(48, 5),
    )
