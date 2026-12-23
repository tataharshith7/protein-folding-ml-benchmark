"""Random Fourier ridge."""

from ..linear import Linear


def build():
    return Linear(mapping="fourier", l2=1.0e-4)
