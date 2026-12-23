from torch import nn

from ..common import Fourier, mlp


def build():
    return nn.Sequential(Fourier(), nn.Linear(256, 96), nn.SiLU(), mlp(96))
