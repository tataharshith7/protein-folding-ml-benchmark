"""Numbered registry. Every implementation exposes build()."""

from importlib import import_module

NAMES = [
    "Ordinary least squares",
    "Ridge",
    "Lasso",
    "Elastic net",
    "Huber",
    "Random Fourier ridge",
    "Nystrom kernel ridge",
    "Random forest",
    "Histogram gradient boosting",
    "NODE",
    "MLP",
    "Residual MLP",
    "SIREN",
    "Fourier network",
    "Highway network",
    "TabNet",
    "FT-Transformer",
    "TabM",
    "RealMLP",
    "KAN",
    "1D CNN",
    "Dilated 1D CNN",
    "1D ResNet",
    "Contact map CNN",
    "Distance map ResNet",
    "Transformer encoder",
    "Set Transformer",
    "Perceiver",
    "Linformer",
    "Performer",
    "GCN",
    "GAT",
    "GraphSAGE",
    "GIN",
    "MPNN",
    "SchNet",
    "EGNN",
    "GVP-GNN",
    "PaiNN",
    "Block attention residual geometric network",
]
GROUPS = [
    "Linear",
    "Kernel",
    "Tree",
    "Tabular neural",
    "Convolution",
    "Attention",
    "Graph",
    "Geometric",
]


def category(i):
    return next(
        name
        for name, limit in zip(GROUPS, [5, 7, 10, 20, 25, 30, 35, 40])
        if i <= limit
    )


def build(i):
    if not 1 <= i <= len(NAMES):
        raise ValueError(i)
    return import_module(f"models.m{i:02d}").build()
