"""Módulo 6 — backtest engine (the most critical: lag, costs, anti-lookahead, two-leg P&L)."""

from __future__ import annotations

import pandas as pd

from analytics.backtest.engine import run_backtest


def _idx(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2021-01-01", periods=n, freq="B")


def test_no_cost_pnl_matches_manual_calc():
    # Short A while A falls 10 -> 9 (B flat). One unit of capital on A, beta=1.
    idx = _idx(4)
    a = pd.Series([10.0, 10.0, 10.0, 9.0], index=idx)
    b = pd.Series([10.0, 10.0, 10.0, 10.0], index=idx)
    signals = pd.Series([0, -1, -1, -1], index=idx)  # decide short at idx1 -> executed idx2

    result = run_backtest(
        a, b, signals, hedge_ratio=1.0, capital=100_000,
        commission_bps=0, slippage_bps=0, borrow_rate_annual=0.0,
    )
    # Entry at idx2 (A=10): short 10_000 shares of A. A falls by 1 by idx3 -> +10_000 PnL.
    assert abs(result["equity_curve"].iloc[-1] - 110_000) < 1e-6
    assert abs(float(result["trades"]["pnl"].iloc[0]) - 10_000) < 1e-6


def test_enabling_costs_always_reduces_return():
    idx = _idx(4)
    a = pd.Series([10.0, 10.0, 10.0, 9.0], index=idx)
    b = pd.Series([10.0, 10.0, 10.0, 10.0], index=idx)
    signals = pd.Series([0, -1, -1, -1], index=idx)

    no_cost = run_backtest(
        a, b, signals, 1.0, capital=100_000,
        commission_bps=0, slippage_bps=0, borrow_rate_annual=0.0,
    )
    with_cost = run_backtest(
        a, b, signals, 1.0, capital=100_000,
        commission_bps=5, slippage_bps=5, borrow_rate_annual=0.02,
    )
    assert with_cost["equity_curve"].iloc[-1] < no_cost["equity_curve"].iloc[-1]


def test_execution_lag_positions_are_signals_shifted_by_one():
    idx = _idx(6)
    a = pd.Series([10, 11, 12, 11, 10, 9], index=idx, dtype=float)
    b = pd.Series([10, 10, 10, 10, 10, 10], index=idx, dtype=float)
    signals = pd.Series([0, -1, -1, 0, 1, 1], index=idx)

    result = run_backtest(a, b, signals, 1.0, commission_bps=0, slippage_bps=0,
                          borrow_rate_annual=0.0)
    expected = signals.shift(1).fillna(0).astype(int)
    assert list(result["positions"]["position"]) == list(expected)


def test_anti_lookahead_future_price_does_not_change_earlier_equity():
    idx = _idx(8)
    a = pd.Series([10, 11, 12, 11, 10, 11, 12, 13], index=idx, dtype=float)
    b = pd.Series([10, 10, 10, 10, 10, 10, 10, 10], index=idx, dtype=float)
    signals = pd.Series([0, -1, -1, 0, 0, -1, -1, -1], index=idx)

    base = run_backtest(a, b, signals, 1.0, commission_bps=5, slippage_bps=5)
    # Mutate a price strictly in the future (last bar).
    a2 = a.copy()
    a2.iloc[-1] += 25.0
    mutated = run_backtest(a2, b, signals, 1.0, commission_bps=5, slippage_bps=5)

    # Every equity value BEFORE the mutated bar must be identical.
    assert list(base["equity_curve"].iloc[:-1]) == list(mutated["equity_curve"].iloc[:-1])
