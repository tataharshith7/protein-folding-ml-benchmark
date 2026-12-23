"""Elastic net."""

from ..linear import Linear


def build():
    return Linear(l1=1.0e-4, l2=1.0e-3)
