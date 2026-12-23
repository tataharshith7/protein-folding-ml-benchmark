from torch import nn

from ..common import Tokens, encoder


def build():
    return Tokens(nn.Sequential(encoder(), encoder()))
