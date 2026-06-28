"""Módulo 3 — hedge ratio (static OLS and causal rolling)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.model.hedge_ratio import estimate_hedge_ratio, rolling_hedge_ratio


def test_static_hedge_ratio_recovers_beta():
    rng = np.random.default_rng(0)
    n = 300
    b = pd.Series(100 + np.cumsum(rng.normal(0, 1, n)))
    a = 1.5 * b + rng.normal(0, 0.3, n)  # A = 1.5*B + noise
    beta = estimate_hedge_ratio(a, b)
    assert abs(beta - 1.5) < 0.05


def test_rolling_hedge_ratio_is_causal():
    rng = np.random.default_rng(1)
    n = 200
    b = pd.Series(100 + np.cumsum(rng.normal(0, 1, n)))
    a = 2.0 * b + rng.normal(0, 0.3, n)
    window = 60

    betas = rolling_hedge_ratio(a, b, window=window)
    assert betas.iloc[: window - 1].isna().all()  # warmup is NaN
    assert not np.isnan(betas.iloc[window - 1])

    # Mutate a FUTURE value and confirm an earlier beta is unchanged (no lookahead).
    t = 120
    a2 = a.copy()
    a2.iloc[t + 5] += 50.0
    betas2 = rolling_hedge_ratio(a2, b, window=window)
    assert betas.iloc[t] == betas2.iloc[t]
    # The window that actually contains the mutated point DOES change (sanity on the test).
    assert betas.iloc[t + 5] != betas2.iloc[t + 5]
