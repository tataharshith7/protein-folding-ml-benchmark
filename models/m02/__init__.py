"""Ridge."""

from ..linear import Linear


def build():
    return Linear(l2=1.0e-3)
