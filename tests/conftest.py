"""Shared synthetic-data fixtures. Everything here is offline — no network, deterministic."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest


def _bdates(n: int, start: str = "2020-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="B")


def cointegrated_pair(
    n: int = 400, beta: float = 2.0, noise: float = 0.5, seed: int = 7
) -> pd.DataFrame:
    """A synthetic cointegrated pair: ``A = beta*B + stationary_noise`` (B is a random walk)."""
    rng = np.random.default_rng(seed)
    b = 100 + np.cumsum(rng.normal(0, 1, n))
    a = beta * b + rng.normal(0, noise, n)
    idx = _bdates(n)
    return pd.DataFrame({"A": a, "B": b}, index=idx)


def independent_random_walks(n: int = 400, seed: int = 3) -> pd.DataFrame:
    """Two INDEPENDENT random walks (not cointegrated, low return correlation)."""
    rng = np.random.default_rng(seed)
    a = 100 + np.cumsum(rng.normal(0, 1, n))
    b = 100 + np.cumsum(rng.normal(0, 1, n))
    idx = _bdates(n)
    return pd.DataFrame({"A": a, "B": b}, index=idx)


def ou_spread(half_life: float = 5.0, n: int = 600, sigma: float = 1.0, seed: int = 1) -> pd.Series:
    """An Ornstein-Uhlenbeck spread with a known half-life."""
    rng = np.random.default_rng(seed)
    lam = -math.log(2.0) / half_life
    phi = 1.0 + lam
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = phi * s[t - 1] + rng.normal(0, sigma)
    return pd.Series(s, index=_bdates(n), name="spread")


@pytest.fixture
def coint_pair() -> pd.DataFrame:
    return cointegrated_pair()


@pytest.fixture
def rand_walks() -> pd.DataFrame:
    return independent_random_walks()
