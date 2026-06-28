"""Módulo 3 — hedge ratio (beta: units of B per unit of A).

Version 1 is a **static OLS estimated on the training period only**; that fixed beta is then
applied, unchanged, to the test period. Version 2 is an optional rolling beta that, at each
``t``, uses only data up to and including ``t`` — never the whole series (that would be
lookahead). The causality of the rolling version is an explicit test criterion.
"""

from __future__ import annotations

import pandas as pd
import statsmodels.api as sm


def estimate_hedge_ratio(series_a: pd.Series, series_b: pd.Series) -> float:
    """Static OLS hedge ratio: regress ``A ~ const + B`` and return the slope (beta)."""
    a = pd.Series(series_a).astype(float)
    b = pd.Series(series_b).astype(float)
    joined = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    if len(joined) < 2:
        raise ValueError("Need at least 2 aligned observations to estimate a hedge ratio.")
    x = sm.add_constant(joined["b"].to_numpy())
    model = sm.OLS(joined["a"].to_numpy(), x).fit()
    return float(model.params[1])


def rolling_hedge_ratio(
    series_a: pd.Series,
    series_b: pd.Series,
    window: int = 60,
) -> pd.Series:
    """Causal rolling hedge ratio: beta re-estimated over the trailing ``window``.

    At index ``t`` the regression uses exactly the observations in ``[t-window+1, t]`` — only
    past-and-present data. The first ``window-1`` entries are NaN (no full window yet). Because
    each estimate depends solely on its own trailing window, changing any FUTURE price cannot
    alter beta at ``t`` (the anti-lookahead / causality guarantee tested in the suite).
    """
    a = pd.Series(series_a).astype(float).reset_index(drop=True)
    b = pd.Series(series_b).astype(float).reset_index(drop=True)
    n = len(a)
    out = pd.Series(index=pd.Series(series_a).index, dtype=float)

    for i in range(window - 1, n):
        wa = a.iloc[i - window + 1 : i + 1].to_numpy()
        wb = b.iloc[i - window + 1 : i + 1].to_numpy()
        x = sm.add_constant(wb)
        beta = sm.OLS(wa, x).fit().params[1]
        out.iloc[i] = float(beta)

    return out
