"""Módulo 4 — spread and z-score.

The spread is ``A - hedge_ratio * B``. The z-score normalizes it with a **rolling** mean and
standard deviation — never the whole-series mean/std, which would be lookahead bias (the z at
``t`` would depend on values from the future). The first ``window`` rows are NaN (no complete
trailing window) and must be dropped before backtesting, not filled.
"""

from __future__ import annotations

import pandas as pd


def compute_spread(
    series_a: pd.Series,
    series_b: pd.Series,
    hedge_ratio: float,
) -> pd.Series:
    """Spread = ``A - hedge_ratio * B`` (aligned on the common index)."""
    a = pd.Series(series_a).astype(float)
    b = pd.Series(series_b).astype(float)
    spread = a - hedge_ratio * b
    spread.name = "spread"
    return spread


def compute_zscore(spread: pd.Series, window: int = 60) -> pd.Series:
    """Rolling z-score: ``(spread - rolling_mean) / rolling_std``.

    Mean and std use a trailing window of ``window`` observations (``min_periods=window``), so
    the value at ``t`` depends only on ``spread[t-window+1 .. t]``. The first ``window`` rows
    are NaN by construction (the first complete window ends at index ``window-1``; the std there
    is over a single full window). Drop the NaNs before feeding signals/backtest.

    Anti-lookahead guarantee: because each point uses only its own trailing window, mutating any
    ``spread[t+k]`` cannot change ``z[t]`` for ``t < t+k``.
    """
    s = pd.Series(spread).astype(float)
    mean = s.rolling(window=window, min_periods=window).mean()
    std = s.rolling(window=window, min_periods=window).std(ddof=1)
    z = (s - mean) / std
    z.name = "zscore"
    return z
