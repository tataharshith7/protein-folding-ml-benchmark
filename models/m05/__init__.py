"""Huber."""

from ..linear import Linear


def build():
    return Linear(huber=True)
