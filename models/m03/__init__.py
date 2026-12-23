"""Lasso."""

from ..linear import Linear


def build():
    return Linear(l1=1.0e-4)
