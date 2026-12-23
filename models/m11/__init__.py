from torch import nn

from ..common import DIM, mlp


def build():
    return nn.Sequential(nn.Linear(DIM, 128), nn.ReLU(), mlp(128))
