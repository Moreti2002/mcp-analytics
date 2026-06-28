"""Módulo 9 — performance metrics and overfitting warnings."""

from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.metrics.performance import (
    compute_return_metrics,
    max_drawdown,
    performance_report,
)


def test_constant_positive_returns_high_sharpe_zero_drawdown():
    # Small positive mean with tiny noise -> very high Sharpe and ~no drawdown.
    rng = np.random.default_rng(0)
    returns = pd.Series(0.001 + rng.normal(0, 0.0001, 252))
    metrics = compute_return_metrics(returns)
    assert metrics["sharpe"] is not None and metrics["sharpe"] > 3.0
    assert metrics["max_drawdown"] > -0.01  # essentially flat-to-up
    assert metrics["total_return"] > 0


def test_max_drawdown_matches_manual():
    equity = pd.Series([100.0, 120.0, 90.0, 150.0])
    # Peak 120 -> trough 90 = -25%.
    assert abs(max_drawdown(equity) - (-0.25)) < 1e-12


def test_performance_report_uses_equity_for_drawdown_and_flags_overfitting():
    equity = pd.Series([100.0, 120.0, 90.0, 150.0])
    returns = equity.pct_change().fillna(0.0)
    # 19 winners, 1 loser -> win_rate = 0.95 (> 90%, triggering the overfitting warning).
    trades = pd.DataFrame(
        {
            "pnl": [10.0] * 19 + [-1.0],
            "holding_days": [3] * 20,
        }
    )
    report = performance_report(returns, equity, trades)
    assert abs(report["max_drawdown"] - (-0.25)) < 1e-12
    assert report["n_trades"] == 20
    assert report["win_rate"] > 0.9
    # win_rate > 90% must raise an overfitting warning.
    assert any("Win rate" in w for w in report["warnings"])


def test_performance_report_benchmark_excess():
    returns = pd.Series([0.01, 0.02, -0.01, 0.03])
    equity = (1 + returns).cumprod() * 100
    bench = pd.Series([0.005, 0.005, 0.005, 0.005])
    report = performance_report(returns, equity, None, benchmark_returns=bench)
    assert report["vs_benchmark"] is not None
    assert "excess_return" in report["vs_benchmark"]
