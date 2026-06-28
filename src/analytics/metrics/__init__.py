"""Módulo 9 — performance metrics (honest evaluation, with overfitting warnings)."""

from __future__ import annotations

from .performance import compute_return_metrics, max_drawdown, performance_report, sharpe_ratio

__all__ = [
    "performance_report",
    "compute_return_metrics",
    "sharpe_ratio",
    "max_drawdown",
]
