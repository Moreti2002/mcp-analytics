"""Módulo 2a — correlation pre-filter.

A cheap sieve to shrink the candidate space before the (expensive) cointegration test.
Correlate **returns**, never price levels: price levels co-move spuriously through a shared
trend, so a high price-level correlation says little about a tradable, mean-reverting spread.

This is ONLY a pre-filter — it is never the final selection criterion (that's cointegration).
"""

from __future__ import annotations

from itertools import combinations

import pandas as pd


def candidate_pairs(
    prices: pd.DataFrame,
    min_corr: float = 0.8,
    use_returns: bool = True,
) -> list[tuple[str, str]]:
    """Return pairs ``(a, b)`` whose return correlation is ``>= min_corr``.

    Parameters
    ----------
    prices:
        Aligned price panel (columns = tickers).
    min_corr:
        Correlation floor (on returns by default).
    use_returns:
        If ``True`` (default and recommended), correlate ``pct_change`` returns rather than
        raw price levels.

    Pairs are returned in descending correlation order so the strongest candidates come first.
    """
    if prices.shape[1] < 2:
        return []

    frame = prices.pct_change().dropna(how="any") if use_returns else prices
    corr = frame.corr()

    scored: list[tuple[float, tuple[str, str]]] = []
    for a, b in combinations(prices.columns, 2):
        value = corr.loc[a, b]
        if pd.notna(value) and value >= min_corr:
            scored.append((float(value), (a, b)))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [pair for _, pair in scored]
