"""Módulo 4 — spread and rolling z-score (with the anti-lookahead guarantee)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.model.spread import compute_spread, compute_zscore

from .conftest import ou_spread


def test_spread_definition():
    a = pd.Series([10.0, 12.0, 14.0])
    b = pd.Series([1.0, 2.0, 3.0])
    spread = compute_spread(a, b, hedge_ratio=2.0)
    assert list(spread) == [8.0, 8.0, 8.0]  # A - 2*B


def test_zscore_warmup_is_nan_then_standardized():
    spread = ou_spread(half_life=5.0, n=600, seed=1)
    window = 60
    z = compute_zscore(spread, window=window)

    assert z.iloc[: window - 1].isna().all()  # first window-1 rows have no full window
    assert not np.isnan(z.iloc[window - 1])

    valid = z.dropna()
    assert abs(valid.mean()) < 0.5  # roughly centered on 0
    assert 0.5 < valid.std() < 1.6  # roughly unit dispersion


def test_zscore_is_anti_lookahead():
    spread = ou_spread(half_life=8.0, n=400, seed=2)
    window = 60
    z = compute_zscore(spread, window=window)

    m = 200  # mutate the spread at t+k = m
    spread2 = spread.copy()
    spread2.iloc[m] += 100.0
    z2 = compute_zscore(spread2, window=window)

    # No z-score at index < m may change (each z[t] uses only spread[t-window+1 .. t]).
    before = z.iloc[:m].fillna(-999.0)
    before2 = z2.iloc[:m].fillna(-999.0)
    assert (before.to_numpy() == before2.to_numpy()).all()
    # The point at m itself does change — confirms the mutation actually mattered.
    assert z.iloc[m] != z2.iloc[m]
