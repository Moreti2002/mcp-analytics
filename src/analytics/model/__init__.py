"""Módulos 3 & 4 — the model layer: hedge ratio, spread and z-score."""

from __future__ import annotations

from .hedge_ratio import estimate_hedge_ratio, rolling_hedge_ratio
from .spread import compute_spread, compute_zscore

__all__ = [
    "estimate_hedge_ratio",
    "rolling_hedge_ratio",
    "compute_spread",
    "compute_zscore",
]
