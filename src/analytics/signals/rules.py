"""Módulo 5 — signal generation.

Convert a z-score series into a **stateful** target position on the spread:

    +1  → long the spread  (Long A, Short B)   — opened when ``z <= -entry``
    -1  → short the spread (Short A, Long B)    — opened when ``z >= +entry``
     0  → flat                                   — after the z reverts to ``exit`` or hits ``stop``

The position is stateful: once open it is HELD until either the z-score reverts through ``exit``
(take the mean-reversion profit) or breaches ``stop`` (cut the loss — the stop is mandatory;
without it a pair that breaks cointegration bleeds without bound).

The signal at ``t`` is computed from the z-score at ``t`` (which uses only data up to ``t``),
but it is **executed at ``t+1``** by the backtest engine (the ``shift(1)`` lag lives there,
not here). This function only decides the desired target state per bar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_signals(
    zscore: pd.Series,
    entry: float = 2.0,
    exit: float = 0.0,
    stop: float = 3.5,
) -> pd.Series:
    """Return the stateful target-position series (values in {-1, 0, +1}).

    Transition rules, evaluated bar by bar (NaN z-scores keep the position flat/held):

    - **Flat (0):** open ``-1`` if ``z >= +entry``; open ``+1`` if ``z <= -entry``.
    - **Short spread (-1)** (opened high): close to ``0`` if ``z <= exit`` (reverted) or
      ``z >= stop`` (stopped out).
    - **Long spread (+1)** (opened low): close to ``0`` if ``z >= -exit`` (reverted) or
      ``z <= -stop`` (stopped out).

    Closing and re-opening never happen on the same bar (no flip-flop): when a position closes
    on a bar, the output for that bar is ``0`` and entry is not re-evaluated until the next bar.
    """
    z = pd.Series(zscore).astype(float)
    out = pd.Series(0, index=z.index, dtype=int)

    position = 0
    for i in range(len(z)):
        value = z.iloc[i]

        if not np.isnan(value):
            if position == 0:
                if value >= entry:
                    position = -1
                elif value <= -entry:
                    position = 1
            elif position == -1:
                # opened on a high z; close on reversion through exit, or on a stop breach
                if value <= exit or value >= stop:
                    position = 0
            elif position == 1:
                # opened on a low z; close on reversion through -exit, or on a stop breach
                if value >= -exit or value <= -stop:
                    position = 0

        out.iloc[i] = position

    out.name = "signal"
    return out
