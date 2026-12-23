"""Nystrom kernel ridge."""

from ..linear import Linear


def build():
    return Linear(mapping="nystrom", l2=1.0e-4)
