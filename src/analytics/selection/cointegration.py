"""Módulo 2b — cointegration test (the real statistical selection criterion).

Engle-Granger: regress A on B (OLS with intercept) to get the hedge ratio, then test the
residual (the spread) for stationarity. We use :func:`statsmodels.tsa.stattools.coint` for
the p-value and the OLS fit for the hedge ratio.

Non-negotiable discipline:
- Cointegration is tested **only on the training period**. Selecting pairs with any test-period
  data is direct leakage and invalidates everything downstream. (This module is pure; the
  caller is responsible for passing in-sample slices — see the walk-forward module.)
- With ``bonferroni=True``, the acceptance threshold is tightened to ``alpha / n_pairs`` to
  control the family-wise error rate across many simultaneous tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint


def test_cointegration(series_a: pd.Series, series_b: pd.Series) -> dict:
    """Engle-Granger cointegration test for two price series.

    Regresses ``A ~ const + B`` (OLS) for the hedge ratio, and runs the Engle-Granger test
    for the p-value.

    Returns
    -------
    dict with keys:
        ``pvalue`` (float)        — Engle-Granger p-value (lower → more cointegrated)
        ``hedge_ratio`` (float)   — beta of the A-on-B regression
        ``is_cointegrated`` (bool)— ``pvalue < 0.05`` (caller may re-threshold)
    """
    a = pd.Series(series_a).astype(float)
    b = pd.Series(series_b).astype(float)
    joined = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    if len(joined) < 20:
        raise ValueError("Need at least 20 aligned observations to test cointegration.")

    x = sm.add_constant(joined["b"].to_numpy())
    model = sm.OLS(joined["a"].to_numpy(), x).fit()
    hedge_ratio = float(model.params[1])

    _, pvalue, _ = coint(joined["a"].to_numpy(), joined["b"].to_numpy())
    pvalue = float(pvalue)

    return {
        "pvalue": pvalue,
        "hedge_ratio": hedge_ratio,
        "is_cointegrated": bool(pvalue < 0.05),
    }


def select_pairs(
    prices: pd.DataFrame,
    candidates: list[tuple[str, str]],
    alpha: float = 0.05,
    bonferroni: bool = True,
) -> pd.DataFrame:
    """Test every candidate pair, returning a DataFrame sorted by p-value (ascending).

    Columns: ``ticker_a, ticker_b, pvalue, hedge_ratio, is_cointegrated, threshold,
    n_tested``. With ``bonferroni=True``, ``threshold = alpha / n_tested`` and
    ``is_cointegrated`` is re-evaluated against that tighter bar (so fewer pairs pass).
    """
    n_tested = len(candidates)
    threshold = (alpha / n_tested) if (bonferroni and n_tested > 0) else alpha

    rows: list[dict] = []
    for a, b in candidates:
        if a not in prices.columns or b not in prices.columns:
            continue
        sub = prices[[a, b]].dropna()
        try:
            result = test_cointegration(sub[a], sub[b])
        except ValueError:
            continue
        rows.append(
            {
                "ticker_a": a,
                "ticker_b": b,
                "pvalue": result["pvalue"],
                "hedge_ratio": result["hedge_ratio"],
                "is_cointegrated": bool(result["pvalue"] < threshold),
                "threshold": threshold,
                "n_tested": n_tested,
            }
        )

    columns = [
        "ticker_a",
        "ticker_b",
        "pvalue",
        "hedge_ratio",
        "is_cointegrated",
        "threshold",
        "n_tested",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)

    frame = pd.DataFrame(rows, columns=columns)
    frame = frame.sort_values("pvalue", kind="mergesort").reset_index(drop=True)
    return frame


def make_stationary_pair(
    seed: int = 0, n: int = 300, beta: float = 2.0, noise: float = 0.5
) -> tuple[pd.Series, pd.Series]:
    """Build a synthetic cointegrated pair: ``A = beta * B + stationary_noise``.

    Helper used by tests (and demos) so the statistical guarantees can be checked offline
    without any network. ``B`` is a random walk; the spread ``A - beta*B`` is stationary.
    """
    rng = np.random.default_rng(seed)
    b = pd.Series(100 + np.cumsum(rng.normal(0, 1, n)))
    a = beta * b + rng.normal(0, noise, n)
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    series_a = pd.Series(a.to_numpy(), index=idx, name="A")
    series_b = pd.Series(b.to_numpy(), index=idx, name="B")
    return series_a, series_b
