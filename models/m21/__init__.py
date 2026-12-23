from torch import nn

from ..common import CHANNELS, Sequence


def build():
    return Sequence(
        nn.Conv1d(CHANNELS, 48, 5, padding=2),
        nn.ReLU(),
        nn.Conv1d(48, 64, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(64, 5),
    )
