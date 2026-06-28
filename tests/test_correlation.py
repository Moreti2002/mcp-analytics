"""Módulo 2a — correlation pre-filter."""

from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.selection.correlation import candidate_pairs


def test_identical_assets_are_included():
    rng = np.random.default_rng(0)
    base = 100 + np.cumsum(rng.normal(0, 1, 200))
    idx = pd.date_range("2020-01-01", periods=200, freq="B")
    prices = pd.DataFrame({"X": base, "Y": base.copy()}, index=idx)  # identical → corr ≈ 1
    pairs = candidate_pairs(prices, min_corr=0.8, use_returns=True)
    assert ("X", "Y") in pairs


def test_independent_random_walks_are_excluded(rand_walks):
    pairs = candidate_pairs(rand_walks, min_corr=0.8, use_returns=True)
    assert ("A", "B") not in pairs  # uncorrelated returns → filtered out


def test_returns_used_not_price_levels():
    # Two series with a strong shared trend (high price-level corr) but uncorrelated returns.
    rng = np.random.default_rng(5)
    n = 300
    trend = np.linspace(0, 50, n)
    a = trend + np.cumsum(rng.normal(0, 1, n))
    b = trend + np.cumsum(rng.normal(0, 1, n))
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    prices = pd.DataFrame({"A": a, "B": b}, index=idx)

    on_returns = candidate_pairs(prices, min_corr=0.8, use_returns=True)
    on_levels = candidate_pairs(prices, min_corr=0.8, use_returns=False)
    # On price levels the shared trend passes the filter; on returns it should not.
    assert ("A", "B") in on_levels
    assert ("A", "B") not in on_returns
