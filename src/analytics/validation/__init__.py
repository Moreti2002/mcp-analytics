"""Módulo 7 — validation: temporal split and walk-forward (the overfitting check)."""

from __future__ import annotations

from .walk_forward import (
    backtest_pair,
    build_pair_signals,
    evaluate_split,
    train_test_split_temporal,
    walk_forward,
)

__all__ = [
    "train_test_split_temporal",
    "walk_forward",
    "evaluate_split",
    "backtest_pair",
    "build_pair_signals",
]
