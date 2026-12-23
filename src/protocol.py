"""Shared study design. A protein has exactly one role across all runs."""

SEEDS = (42, 123, 456, 789, 2026)
SIZES = ("1000", "5000", "10000", "20000", "30000", "full")
SPLIT_SOURCES = {
    "train": "3drobot",
    "validation": "3drobot",
    "internal": "3drobot",
    "external": "casp16",
}
